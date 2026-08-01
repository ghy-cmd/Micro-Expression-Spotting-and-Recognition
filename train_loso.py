"""
LOSO (Leave-One-Subject-Out) 训练主脚本
支持单机多卡DDP训练
"""

import os
import sys
import argparse
import yaml
import random
import warnings
import numpy as np

# 关闭 PyTorch 常见噪声告警（不影响真正的异常）
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"You are using `torch\.load` with `weights_only=False`.*",
)

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import json
from datetime import datetime
from pathlib import Path

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datasets import LOSOMicroExpressionDataset, get_all_subjects, get_subject_dataset_mapping
from models import build_guided_cross_attention_net
from trainers.trainer import Trainer
from utils.metrics import MetricsCalculator, LOSOResultsAggregator


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_ddp(rank, world_size, backend='nccl'):
    """初始化DDP"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp():
    """清理DDP"""
    dist.destroy_process_group()


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr=1e-6):
    """
    线性预热 + 余弦退火学习率调度器
    
    Args:
        optimizer: 优化器
        num_warmup_steps: 预热步数
        num_training_steps: 总训练步数
        min_lr: 最小学习率
    """
    def lr_lambda(current_step):
        # 预热阶段
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # 余弦退火阶段
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        
        # 确保不低于min_lr
        initial_lr = optimizer.param_groups[0]['lr']
        return max(min_lr / initial_lr, cosine_decay)
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_subject(
    config,
    test_subject,
    dataset_group,
    rank=0,
    world_size=1,
    use_ddp=False
):
    """
    训练单个被试的LOSO fold
    
    Args:
        config: 配置字典
        test_subject: 测试被试ID
        dataset_group: 数据集组名 ('composite' 或 'casme3')
        rank: DDP rank
        world_size: DDP world size
        use_ddp: 是否使用DDP
    
    Returns:
        best_metrics: 最佳验证指标
    """
    device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
    
    # 创建数据集
    train_dataset = LOSOMicroExpressionDataset(
        dataset_group=dataset_group,
        test_subjects=[test_subject],
        processed_root=config['data']['base_dir'],
        mode='train',
        transform=None,
        verbose=(rank == 0),  # 只在主进程打印
        casme3_num_classes=int(config['model'].get('num_classes', 3)),
    )
    
    val_dataset = LOSOMicroExpressionDataset(
        dataset_group=dataset_group,
        test_subjects=[test_subject],
        processed_root=config['data']['base_dir'],
        mode='test',
        transform=None,
        verbose=(rank == 0),  # 只在主进程打印
        casme3_num_classes=int(config['model'].get('num_classes', 3)),
    )
    
    # 数据加载器
    if use_ddp:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
        shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory'],
        drop_last=True if use_ddp else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        sampler=val_sampler,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory']
    )
    
    if rank == 0:
        print(f"\n{'='*80}")
        print(f"Training fold: Test Subject = {test_subject}")
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        print(f"{'='*80}\n")
    
    # 安全检查：如果验证集为空，跳过该fold
    if len(val_dataset) == 0:
        if rank == 0:
            print(f"[WARNING] 被试 {test_subject} 验证集为空（可能所有样本都是others），跳过该fold")
        return None
    
    # 创建模型
    model = build_guided_cross_attention_net(**config['model'])
    model = model.to(device)
    
    # 优化器
    if config['training']['optimizer'].lower() == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay'],
            betas=config['training']['betas']
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )
    
    # 学习率调度器（线性预热 + 余弦退火）
    num_epochs = config['training']['epochs']
    warmup_epochs = config['training']['warmup_epochs']
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_epochs,
        num_training_steps=num_epochs,
        min_lr=config['training']['min_lr']
    )
    
    # 损失函数（使用类别加权，缓解类别不平衡）
    # 计算训练集的类别权重
    if rank == 0:
        train_labels = [sample['label'] for sample in train_dataset.samples]
        num_classes = int(config['model']['num_classes'])
        class_counts = torch.bincount(torch.tensor(train_labels), minlength=num_classes)
        total_samples = len(train_labels)
        
        # 计算权重（样本少的类别权重大）
        class_weights = total_samples / (num_classes * class_counts.float())
        class_weights = class_weights.to(device)
        
        print(f"\n类别分布:")
        print(f"\n类别分布:")
        for i in range(num_classes):
            print(f"  类别{i}: {class_counts[i]} 样本, 权重: {class_weights[i]:.4f}")
        print()
    else:
        # 非主进程也需要计算权重（保持一致）
        train_labels = [sample['label'] for sample in train_dataset.samples]
        num_classes = int(config['model']['num_classes'])
        class_counts = torch.bincount(torch.tensor(train_labels), minlength=num_classes)
        total_samples = len(train_labels)
        class_weights = (total_samples / (num_classes * class_counts.float())).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # TensorBoard（仅主进程）
    writer = None
    if rank == 0:
        log_dir = os.path.join(
            config['logging']['tensorboard_dir'],
            f"{dataset_group}_subject_{test_subject}"
        )
        writer = SummaryWriter(log_dir)
    
    # 保存目录
    save_dir = None
    if rank == 0 and config['loso']['save_per_subject']:
        save_dir = os.path.join(
            config['logging']['save_dir'],
            dataset_group,
            f'subject_{test_subject}'
        )
        os.makedirs(save_dir, exist_ok=True)
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        config=config,
        device=device,
        rank=rank,
        world_size=world_size,
        use_ddp=use_ddp,
        writer=writer
    )
    
    # 训练
    best_results = trainer.train(num_epochs, save_dir)
    
    # 清理
    if writer:
        writer.close()
    
    # 加载最佳模型并在验证集上评估 + 保存该subject最佳预测明细
    if rank == 0 and save_dir:
        best_model_path = os.path.join(save_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            final_metrics = checkpoint.get('metrics', {})

            print(f"\n{'='*80}")
            print(f"Best model for subject {test_subject}:")
            print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"F1: {final_metrics.get('f1', 0.0):.4f}")
            print(f"Accuracy: {final_metrics.get('accuracy', 0.0):.4f}")
            print(f"{'='*80}\n")

            # 可选：保存最佳预测（用于最终绘制混淆矩阵）
            if config.get('analysis', {}).get('save_best_predictions', True):
                # 重新加载best model权重
                model_to_eval = model
                if hasattr(model_to_eval, 'module'):
                    model_to_eval = model_to_eval.module
                model_to_eval.load_state_dict(checkpoint['model_state_dict'])
                model_to_eval.eval()

                y_true = []
                y_pred = []
                rows = []

                # val_dataset是该subject的测试集
                for i in range(len(val_dataset)):
                    features, label = val_dataset[i]
                    face_features = features['face_features'].unsqueeze(0).to(device)
                    optical_flow = features['optical_flow'].unsqueeze(0).to(device)

                    with torch.no_grad():
                        logits, _ = model_to_eval(face_features, optical_flow)
                        pred = int(logits.argmax(dim=1).item())

                    true = int(label)
                    info = val_dataset.get_sample_info(i)

                    y_true.append(true)
                    y_pred.append(pred)
                    rows.append({
                        'subject_id': str(test_subject),
                        'dataset': str(info.get('dataset', '')),
                        'sample_id': str(info.get('id', '')),
                        'video_name': str(info.get('video_name', '')),
                        'y_true': true,
                        'y_pred': pred,
                    })

                import pandas as pd
                pred_path = os.path.join(save_dir, 'best_predictions.csv')
                pd.DataFrame(rows).to_csv(pred_path, index=False, encoding='utf-8')

            return final_metrics
    
    return None


def main_worker(rank, world_size, config, dataset_group, use_ddp=False, return_stats=False):
    """
    主训练函数（每个进程调用）
    
    Args:
        rank: 进程rank
        world_size: 总进程数
        config: 配置字典
        dataset_group: 数据集组名
        use_ddp: 是否使用DDP
        return_stats: 是否返回统计结果（用于超参数搜索）
    
    Returns:
        stats: 如果return_stats=True，返回统计结果字典；否则返回None
    """
    # 设置随机种子
    set_seed(config['seed'] + rank)
    
    # 初始化DDP
    if use_ddp:
        setup_ddp(rank, world_size, config['ddp']['backend'])
    
    # 获取所有被试ID（使用专门的函数）
    casme3_num_classes = config.get('model', {}).get('num_classes', 3)
    all_subjects = get_all_subjects(
        dataset_group=dataset_group,
        processed_root=config['data']['base_dir'],
        casme3_num_classes=casme3_num_classes
    )
    
    # 获取被试到数据集的映射
    subject_dataset_map = get_subject_dataset_mapping(
        dataset_group=dataset_group,
        processed_root=config['data']['base_dir']
    )
    
    if rank == 0:
        print(f"\n{'='*80}")
        print(f"LOSO Cross-Validation")
        print(f"Dataset: {dataset_group}")
        print(f"Total subjects: {len(all_subjects)}")
        print(f"Subjects: {all_subjects}")
        print(f"{'='*80}\n")
    
    # LOSO训练
    results_aggregator = LOSOResultsAggregator(num_classes=config['model']['num_classes'])

    # 可选：收集每个subject的best_predictions.csv路径，训练结束后汇总画混淆矩阵
    best_pred_paths = []
    
    for subject_id in all_subjects:
        # 训练当前fold
        metrics = train_one_subject(
            config=config,
            test_subject=subject_id,
            dataset_group=dataset_group,
            rank=rank,
            world_size=world_size,
            use_ddp=use_ddp
        )
        
        # 主进程收集结果
        if rank == 0 and metrics is not None:
            dataset_name = subject_dataset_map.get(subject_id, 'Unknown')
            results_aggregator.add_subject_result(subject_id, metrics, dataset_name)

            # 收集该subject的best_predictions.csv（如果存在）
            if config.get('analysis', {}).get('save_best_predictions', True):
                pred_path = Path(config['logging']['save_dir']) / dataset_group / f"subject_{subject_id}" / 'best_predictions.csv'
                if pred_path.exists():
                    best_pred_paths.append(str(pred_path))
    
    # 主进程汇总结果
    if rank == 0:
        # 计算统计
        stats = results_aggregator.compute_statistics()
        
        # 打印结果
        print("\n" + results_aggregator.format_statistics(stats))

        # ===== 可选：汇总最佳预测并绘制混淆矩阵（整体 + 按子数据集） =====
        if config.get('analysis', {}).get('plot_confusion_matrix', True):
            try:
                from utils.confusion_matrix import aggregate_best_predictions_and_plot

                out_dir = Path(config['loso']['results_dir'])
                out_dir.mkdir(parents=True, exist_ok=True)

                aggregate_best_predictions_and_plot(
                    best_pred_paths=best_pred_paths,
                    num_classes=int(config['model']['num_classes']),
                    out_dir=str(out_dir),
                    dataset_group=dataset_group,
                )
            except Exception as e:
                print(f"[ConfusionMatrix] skipped due to error: {e}")
        
        # 保存结果
        if config['loso']['save_final_results']:
            results_dir = config['loso']['results_dir']
            os.makedirs(results_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 保存JSON结果
            results_file = os.path.join(
                results_dir,
                f"{dataset_group}_loso_results_{timestamp}.json"
            )
            
            # 转换为可JSON序列化的格式
            json_stats = {
                'dataset': dataset_group,
                'num_subjects': len(all_subjects),
                'overall_metrics': {
                    'accuracy': {
                        'mean': float(stats['accuracy']['mean']),
                        'std': float(stats['accuracy']['std'])
                    },
                    'precision': {
                        'mean': float(stats['precision']['mean']),
                        'std': float(stats['precision']['std'])
                    },
                    'recall': {
                        'mean': float(stats['recall']['mean']),
                        'std': float(stats['recall']['std'])
                    },
                    'f1': {
                        'mean': float(stats['f1']['mean']),
                        'std': float(stats['f1']['std'])
                    }
                },
                'per_dataset_f1': {
                    dataset_name: {
                        'mean': float(dataset_stats['mean']),
                        'std': float(dataset_stats['std']),
                        'count': dataset_stats['count']
                    }
                    for dataset_name, dataset_stats in stats.get('dataset_f1', {}).items()
                },
                'dataset_f1_mean_of_means': float(stats.get('dataset_f1_mean_of_means', 0.0)),
                'per_dataset_recall': {
                    dataset_name: {
                        'mean': float(dataset_stats['mean']),
                        'std': float(dataset_stats['std']),
                        'count': dataset_stats['count']
                    }
                    for dataset_name, dataset_stats in stats.get('dataset_recall', {}).items()
                },
                'dataset_recall_mean_of_means': float(stats.get('dataset_recall_mean_of_means', 0.0)),
                'per_subject_results': [
                    {
                        'subject_id': str(result['subject_id']),
                        'dataset': result.get('dataset', 'Unknown'),
                        'accuracy': float(result['metrics']['accuracy']),
                        'precision': float(result['metrics']['precision']),
                        'recall': float(result['metrics']['recall']),
                        'f1': float(result['metrics']['f1'])
                    }
                    for result in results_aggregator.subject_results
                ]
            }
            
            # MEGC 2019 标准指标
            if 'megc' in stats:
                megc = stats['megc']
                megc_json = {
                    'uf1': float(megc['macro_f1']),
                    'uar': float(megc['macro_recall']),
                    'accuracy': float(megc['accuracy']),
                    'per_class': {
                        name: {
                            'precision': float(megc['precision_per_class'][i]),
                            'recall': float(megc['recall_per_class'][i]),
                            'f1': float(megc['f1_per_class'][i]),
                        }
                        for i, name in enumerate(results_aggregator.class_names)
                    },
                }
                if 'per_dataset' in megc:
                    megc_json['per_dataset'] = {
                        ds_name: {
                            'uf1': float(ds_stats['uf1']),
                            'uar': float(ds_stats['uar']),
                            'accuracy': float(ds_stats['accuracy']),
                            'n_samples': ds_stats['n_samples'],
                        }
                        for ds_name, ds_stats in megc['per_dataset'].items()
                    }
                json_stats['megc'] = megc_json
            
            with open(results_file, 'w') as f:
                json.dump(json_stats, f, indent=2)
            
            print(f"\n✅ JSON results saved to {results_file}")
            
            # 保存CSV结果
            csv_file = os.path.join(
                results_dir,
                f"{dataset_group}_loso_results_{timestamp}.csv"
            )
            results_aggregator.save_to_csv(csv_file, stats)
            print(f"✅ CSV results saved to {csv_file}")
            
            # 如果需要返回stats（用于超参数搜索）
            if return_stats:
                return stats
    
    # 清理DDP
    if use_ddp:
        cleanup_ddp()
    
    # 返回None（非超参数搜索模式）
    return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='LOSO Training with DDP')
    parser.add_argument('--config', type=str, default='configs/train_loso.yaml',
                        help='Path to config file')
    parser.add_argument('--dataset', type=str, choices=['composite', 'casme3'],
                        help='Dataset group (overrides config)')
    parser.add_argument('--gpus', type=int, default=None,
                        help='Number of GPUs to use (None = all available)')
    parser.add_argument('--no-ddp', action='store_true',
                        help='Disable DDP (single GPU training)')
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 确定数据集组
    dataset_group = args.dataset if args.dataset else config['data']['dataset_group']
    
    # 确定使用的GPU数量
    if torch.cuda.is_available():
        # 注意：torch.cuda.device_count()返回CUDA_VISIBLE_DEVICES中的GPU数量
        available_gpus = torch.cuda.device_count()
        
        if args.gpus:
            # 用户指定了GPU数量，但不能超过可见的GPU数量
            world_size = min(args.gpus, available_gpus)
            if args.gpus > available_gpus:
                print(f"Warning: 请求{args.gpus}个GPU，但只有{available_gpus}个可见。使用{world_size}个GPU。")
        else:
            # 未指定，使用所有可见的GPU
            world_size = available_gpus
        
        use_ddp = (world_size > 1) and (not args.no_ddp)
    else:
        world_size = 1
        use_ddp = False
    
    print(f"\n{'='*80}")
    print(f"Configuration:")
    print(f"  Config file: {args.config}")
    print(f"  Dataset: {dataset_group}")
    print(f"  GPUs: {world_size}")
    print(f"  DDP: {'Enabled' if use_ddp else 'Disabled'}")
    print(f"{'='*80}\n")
    
    # 启动训练
    if use_ddp:
        # DDP多进程
        torch.multiprocessing.spawn(
            main_worker,
            args=(world_size, config, dataset_group, use_ddp),
            nprocs=world_size,
            join=True
        )
    else:
        # 单GPU或CPU
        main_worker(0, 1, config, dataset_group, use_ddp=False)


if __name__ == '__main__':
    main()
