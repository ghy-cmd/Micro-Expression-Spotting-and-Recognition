"""
超参数搜索脚本
使用Optuna进行超参数搜索，目标是最大化三个数据集的平均F1分数
"""

import os
import sys
import yaml
import argparse
import optuna
from optuna.trial import Trial
import torch
import copy
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_loso import main_worker
from datasets import get_all_subjects


def objective(trial: Trial, base_config: dict, dataset_group: str):
    """
    Optuna优化目标函数
    
    Args:
        trial: Optuna trial对象
        base_config: 基础配置
        dataset_group: 数据集组
    
    Returns:
        float: 三个数据集的平均F1分数
    """
    # 创建配置副本
    config = copy.deepcopy(base_config)
    
    # ===== 定义超参数搜索空间 =====
    
    # 学习率相关
    config['training']['lr'] = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    config['training']['min_lr'] = config['training']['lr'] * 0.1
    config['training']['weight_decay'] = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
    config['training']['warmup_epochs'] = trial.suggest_int('warmup_epochs', 2, 8)
    
    # 模型结构
    # Stage channels - 使用固定的几个选项
    stage_channels_choice = trial.suggest_categorical('stage_channels', [
        '[64, 128, 256, 512]',
        '[128, 128, 256, 256]',
        '[64, 128, 128, 256]',
        '[128, 256, 256, 512]',
        '[64, 96, 192, 384]',
        '[96, 192, 384, 768]'
    ])
    config['model']['stage_channels'] = eval(stage_channels_choice)
    
    # Stage blocks - 以[2,2,2,2]为中心的适中选择
    stage_blocks_choice = trial.suggest_categorical('stage_blocks', [
        '[2, 2, 2, 2]',     # 基础配置（适中）
        '[1, 2, 2, 1]',     # 更轻量
        '[2, 2, 3, 2]',     # 稍微加深中间层
        '[2, 3, 3, 2]',     # 中间两层加深
        '[3, 3, 3, 3]',     # 均匀加深
        '[2, 2, 4, 2]'      # 后期加深
    ])
    config['model']['stage_blocks'] = eval(stage_blocks_choice)
    
    # SR ratios - 以[4,2,2,1]为中心的适中选择
    sr_ratios_choice = trial.suggest_categorical('sr_ratios', [
        '[4, 2, 2, 1]',     # 基础配置（适中）
        '[8, 4, 2, 1]',     # 标准PVT配置
        '[4, 4, 2, 1]',     # 前两层保持相同
        '[4, 2, 1, 1]',     # 降采样更保守
        '[2, 2, 1, 1]',     # 轻量降采样
        '[6, 3, 2, 1]'      # 介于中间
    ])
    config['model']['sr_ratios'] = eval(sr_ratios_choice)
    
    # Guidance layers
    guidance_layers_choice = trial.suggest_categorical('guidance_layers', [
        '[1, 1, 0, 0]',
        '[1, 1, 1, 0]',
        '[2, 1, 0, 0]',
        '[1, 1, 1, 1]',
        '[2, 2, 1, 0]'
    ])
    config['model']['guidance_layers'] = eval(guidance_layers_choice)
    
    # Transformer相关
    config['model']['num_heads'] = trial.suggest_categorical('num_heads', [4, 8, 16])
    config['model']['transformer_dropout'] = trial.suggest_float('transformer_dropout', 0.0, 0.3)
    
    # Dropout
    config['model']['cnn_dropout'] = trial.suggest_float('cnn_dropout', 0.1, 0.3)
    config['model']['classifier_dropout'] = trial.suggest_float('classifier_dropout', 0.3, 0.7)
    
    # 训练参数
    config['training']['batch_size'] = trial.suggest_categorical('batch_size', [8, 16, 32])
    config['training']['grad_clip'] = trial.suggest_float('grad_clip', 0.5, 2.0)
    
    # 早停参数
    config['training']['early_stopping_patience'] = trial.suggest_int('early_stopping_patience', 5, 15)
    
    # ===== 运行训练 =====
    print(f"\n{'='*80}")
    print(f"Trial {trial.number}: Testing hyperparameters...")
    print(f"  lr: {config['training']['lr']:.6f}")
    print(f"  weight_decay: {config['training']['weight_decay']:.6f}")
    print(f"  batch_size: {config['training']['batch_size']}")
    print(f"  stage_channels: {config['model']['stage_channels']}")
    print(f"  stage_blocks: {config['model']['stage_blocks']}")
    print(f"  sr_ratios: {config['model']['sr_ratios']}")
    print(f"  guidance_layers: {config['model']['guidance_layers']}")
    print(f"  num_heads: {config['model']['num_heads']}")
    print(f"  transformer_dropout: {config['model']['transformer_dropout']:.3f}")
    print(f"  cnn_dropout: {config['model']['cnn_dropout']:.3f}")
    print(f"  classifier_dropout: {config['model']['classifier_dropout']:.3f}")
    print(f"{'='*80}\n")
    
    try:
        # 单GPU训练（超参数搜索时不使用DDP）
        stats = main_worker(0, 1, config, dataset_group, use_ddp=False, return_stats=True)
        
        # 计算三个数据集的平均F1
        if stats and 'dataset_f1' in stats:
            dataset_f1_list = []
            dataset_f1_dict = {}
            
            for dataset_name, dataset_stats in stats['dataset_f1'].items():
                f1_score = dataset_stats['mean']
                dataset_f1_list.append(f1_score)
                dataset_f1_dict[dataset_name] = f1_score
                print(f"  {dataset_name}: F1 = {f1_score:.4f}")
            
            if len(dataset_f1_list) > 0:
                avg_f1 = sum(dataset_f1_list) / len(dataset_f1_list)
                print(f"\n  Average F1 across datasets: {avg_f1:.4f}")
                
                # 保存各数据集的F1分数到trial的user_attrs
                trial.set_user_attr('dataset_f1', dataset_f1_dict)
                trial.set_user_attr('avg_f1', avg_f1)
                
                # 报告中间结果给Optuna
                trial.report(avg_f1, step=0)
                
                return avg_f1
            else:
                print("  Warning: No dataset F1 scores found")
                return 0.0
        else:
            print("  Warning: Stats or dataset_f1 not found")
            return 0.0
            
    except Exception as e:
        print(f"  Trial failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 0.0


def main():
    parser = argparse.ArgumentParser(description='Hyperparameter search for micro-expression recognition')
    parser.add_argument('--config', type=str, default='configs/train_loso.yaml',
                        help='Path to config file')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['composite', 'casme3'],
                        help='Dataset group to use (overrides config)')
    parser.add_argument('--n-trials', type=int, default=50,
                        help='Number of trials for hyperparameter search')
    
    args = parser.parse_args()
    
    # 加载基础配置
    with open(args.config, 'r') as f:
        base_config = yaml.safe_load(f)
    
    # 确定数据集组
    dataset_group = args.dataset if args.dataset else base_config['data']['dataset_group']
    
    # 生成study名称
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    study_name = f'hyperparam_search_{dataset_group}_{timestamp}'
    
    print(f"\n{'='*80}")
    print(f"Hyperparameter Search Configuration:")
    print(f"  Config file: {args.config}")
    print(f"  Dataset: {dataset_group}")
    print(f"  Number of trials: {args.n_trials}")
    print(f"  Study name: {study_name}")
    print(f"{'='*80}\n")
    
    # 创建study（内存存储）
    study = optuna.create_study(
        study_name=study_name,
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    )
    
    # 运行优化
    study.optimize(
        lambda trial: objective(trial, base_config, dataset_group),
        n_trials=args.n_trials,
        show_progress_bar=True
    )
    
    # 输出最佳结果
    print(f"\n{'='*80}")
    print(f"Hyperparameter Search Results:")
    print(f"{'='*80}")
    print(f"\nBest trial:")
    print(f"  Value (Average F1): {study.best_trial.value:.4f}")
    print(f"\nBest hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")
    
    # 保存最佳配置
    results_dir = base_config['loso']['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    
    best_config = copy.deepcopy(base_config)
    
    # 更新最佳超参数
    best_config['training']['lr'] = study.best_trial.params['lr']
    best_config['training']['min_lr'] = study.best_trial.params['lr'] * 0.1
    best_config['training']['weight_decay'] = study.best_trial.params['weight_decay']
    best_config['training']['warmup_epochs'] = study.best_trial.params['warmup_epochs']
    best_config['model']['stage_channels'] = eval(study.best_trial.params['stage_channels'])
    best_config['model']['stage_blocks'] = eval(study.best_trial.params['stage_blocks'])
    best_config['model']['sr_ratios'] = eval(study.best_trial.params['sr_ratios'])
    best_config['model']['guidance_layers'] = eval(study.best_trial.params['guidance_layers'])
    best_config['model']['num_heads'] = study.best_trial.params['num_heads']
    best_config['model']['transformer_dropout'] = study.best_trial.params['transformer_dropout']
    best_config['model']['cnn_dropout'] = study.best_trial.params['cnn_dropout']
    best_config['model']['classifier_dropout'] = study.best_trial.params['classifier_dropout']
    best_config['training']['batch_size'] = study.best_trial.params['batch_size']
    best_config['training']['grad_clip'] = study.best_trial.params['grad_clip']
    best_config['training']['early_stopping_patience'] = study.best_trial.params['early_stopping_patience']
    
    best_config_path = os.path.join(results_dir, f'best_config_{study_name}.yaml')
    with open(best_config_path, 'w') as f:
        yaml.dump(best_config, f, default_flow_style=False)
    
    print(f"\nBest configuration saved to: {best_config_path}")
    
    # 保存study结果
    study_results = {
        'study_name': study_name,
        'n_trials': len(study.trials),
        'best_value': study.best_trial.value,
        'best_params': study.best_trial.params,
        'all_trials': [
            {
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
                'state': trial.state.name
            }
            for trial in study.trials
        ]
    }
    
    import json
    study_results_path = os.path.join(results_dir, f'study_results_{study_name}.json')
    with open(study_results_path, 'w') as f:
        json.dump(study_results, f, indent=2)
    
    print(f"Study results saved to: {study_results_path}")
    
    # ===== 绘制结果图表 =====
    print(f"\n{'='*80}")
    print("Generating visualization plots...")
    print(f"{'='*80}\n")
    
    # 创建图表保存目录
    plots_dir = os.path.join(results_dir, 'hyperparameter_search_plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. F1分数优化历史图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    trial_numbers = [trial.number for trial in study.trials if trial.value is not None]
    trial_values = [trial.value for trial in study.trials if trial.value is not None]
    
    # 绘制所有trial的F1分数
    ax.scatter(trial_numbers, trial_values, alpha=0.5, s=50, label='Trial F1')
    
    # 绘制最佳F1分数的演进（累积最大值）
    best_so_far = []
    current_best = 0
    for val in trial_values:
        current_best = max(current_best, val)
        best_so_far.append(current_best)
    
    ax.plot(trial_numbers, best_so_far, 'r-', linewidth=2, label='Best F1 So Far')
    
    # 标注最佳点
    best_idx = trial_values.index(max(trial_values))
    ax.scatter([trial_numbers[best_idx]], [trial_values[best_idx]], 
              color='red', s=200, marker='*', zorder=5, 
              label=f'Best (Trial {trial_numbers[best_idx]})')
    
    ax.set_xlabel('Trial Number', fontsize=12)
    ax.set_ylabel('Average F1 Score', fontsize=12)
    ax.set_title('Hyperparameter Search: F1 Score Optimization History', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plot_path = os.path.join(plots_dir, f'f1_optimization_history_{study_name}.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"F1 optimization history plot saved to: {plot_path}")
    
    # 2. 最佳结果和各数据集F1分数对比图
    # 从最佳trial的user_attrs中获取各数据集的F1分数
    if 'dataset_f1' in study.best_trial.user_attrs:
        dataset_f1_dict = study.best_trial.user_attrs['dataset_f1']
        
        # 绘制各数据集F1分数柱状图
        fig, ax = plt.subplots(figsize=(10, 6))
        
        dataset_names = list(dataset_f1_dict.keys())
        f1_scores = [dataset_f1_dict[name] for name in dataset_names]
        
        # 添加平均F1
        dataset_names.append('Average')
        avg_f1 = study.best_trial.value
        f1_scores.append(avg_f1)
        
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        bars = ax.bar(range(len(dataset_names)), f1_scores, color=colors[:len(dataset_names)])
        
        # 在柱子上标注数值
        for i, (bar, score) in enumerate(zip(bars, f1_scores)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{score:.4f}',
                   ha='center', va='bottom', fontweight='bold')
        
        ax.set_xticks(range(len(dataset_names)))
        ax.set_xticklabels(dataset_names, rotation=0)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('Best Configuration: F1 Scores by Dataset', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.grid(True, axis='y', alpha=0.3)
        
        plot_path = os.path.join(plots_dir, f'best_f1_by_dataset_{study_name}.png')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Best F1 by dataset plot saved to: {plot_path}")
        
        # 保存详细结果到文本文件
        results_text_path = os.path.join(plots_dir, f'best_results_{study_name}.txt')
        with open(results_text_path, 'w') as f:
            f.write(f"{'='*80}\n")
            f.write(f"Best Hyperparameter Search Results\n")
            f.write(f"Study: {study_name}\n")
            f.write(f"{'='*80}\n\n")
            
            f.write(f"Best Average F1 Score: {study.best_trial.value:.4f}\n\n")
            
            f.write(f"Dataset-specific F1 Scores:\n")
            for name in list(dataset_f1_dict.keys()):
                f1 = dataset_f1_dict[name]
                f.write(f"  {name}: {f1:.4f}\n")
            f.write(f"  Average: {avg_f1:.4f}\n\n")
            
            f.write(f"Best Hyperparameters:\n")
            for key, value in study.best_trial.params.items():
                f.write(f"  {key}: {value}\n")
        
        print(f"Best results summary saved to: {results_text_path}")
    else:
        print("Warning: Dataset F1 information not found in best trial user attributes")
    
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    main()
