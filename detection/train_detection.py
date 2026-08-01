"""
微表情检测训练脚本（LOSO交叉验证）

设计原则：
- 通用：通过 config.data.dataset_group 支持任意数据集（sammlv, casme3lv 等）
- 解耦：Spotting eval 通过注册机制插入，不影响核心训练流程
- 正确：分类指标使用 UF1/UAR（macro 平均）与论文一致
- Best model：以 spotting mAP@0.5 为标准（首次 spotting eval 前 fallback 用 test_acc）

分类标签（与 ME-TST 对齐）：
  0=positive, 1=negative, 2=surprise, 3=others
  neutral 样本的 label_3class=-1（is_neutral=True），由 neutral_in_classification 控制是否参与分类

两种分类损失模式（neutral_in_classification）：
  - False: 只对微表情样本计算分类损失（4-class：positive/negative/surprise/others）
  - True : neutral 样本作为额外第 5 类参与分类（5-class）
"""

from __future__ import annotations

import os
import sys
import shutil
import argparse
import yaml
import random
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 添加项目根目录到 Python 搜索路径
_SCRIPT_DIR = Path(__file__).resolve().parent  # detection/
_PROJECT_ROOT = _SCRIPT_DIR.parent  # micro-expression/
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score

# TensorBoard 可选
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None  # type: ignore

# 添加项目根路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.loaders import create_sammlv_dataloaders, get_all_subjects
from detection.multiscale_detector import MultiScaleTemporalDetector


# ---------------------------------------------------------------------------
# Spotting eval 注册表（解耦：每个数据集注册自己的 spotting eval 函数）
# ---------------------------------------------------------------------------
_SPOTTING_EVAL_REGISTRY: Dict[str, callable] = {}


def register_spotting_eval(dataset_group: str):
    """装饰器：将 spotting eval 函数注册到指定数据集。"""
    def decorator(fn):
        _SPOTTING_EVAL_REGISTRY[dataset_group] = fn
        return fn
    return decorator


@register_spotting_eval('sammlv')
def _spotting_eval_sammlv(
    test_subject: str,
    ckpt_path: str,
    config: dict,
    device: str,
    k_p: Optional[int] = None,
    verbose: bool = False,
) -> Optional[Dict[str, float]]:
    """SAMM-LV 的长视频 spotting eval（有重叠即TP）。"""
    from detection.sammlv_spotting_pipeline import run_spotting_eval_for_subject
    spotting_cfg = config.get('spotting_eval', {})
    return run_spotting_eval_for_subject(
        test_subject=test_subject,
        ckpt_path=ckpt_path,
        processed_root=config['data'].get('processed_root', 'data/processed'),
        data_root=config['data'].get('data_root', 'datasets'),
        fps=int(config['data'].get('fps', 200)),
        window_sec=float(spotting_cfg.get('window_sec', 0.4)),
        stride_sec=float(spotting_cfg.get('stride_sec', 0.2)),
        p=float(spotting_cfg.get('p', 0.55)),
        device=device,
        limit_videos=spotting_cfg.get('limit_videos', None),
        k_p=k_p,
        verbose=verbose,
    )


@register_spotting_eval('casme3lv')
def _spotting_eval_casme3lv(
    test_subject: str,
    ckpt_path: str,
    config: dict,
    device: str,
    k_p: Optional[int] = None,
    verbose: bool = False,
) -> Optional[Dict[str, float]]:
    """CASME3-LV 的长视频 spotting eval（有重叠即TP）。"""
    from detection.casme3lv_spotting_pipeline import run_spotting_eval_for_subject as casme3lv_eval
    spotting_cfg = config.get('spotting_eval', {})
    return casme3lv_eval(
        test_subject=test_subject,
        ckpt_path=ckpt_path,
        processed_root=config['data'].get('processed_root', 'data/processed'),
        data_root=config['data'].get('data_root', 'datasets'),
        fps=int(config['data'].get('fps', 30)),
        window_sec=float(spotting_cfg.get('window_sec', 1.0)),
        stride_sec=float(spotting_cfg.get('stride_sec', 0.5)),
        p=float(spotting_cfg.get('p', 0.55)),
        device=device,
        limit_videos=spotting_cfg.get('limit_videos', None),
        k_p=k_p,
        verbose=verbose,
    )


def run_spotting_eval(
    dataset_group: str,
    test_subject: str,
    ckpt_path: str,
    config: dict,
    device: str,
    k_p: Optional[int] = None,
    verbose: bool = False,
) -> Optional[Dict[str, float]]:
    """统一入口：根据 dataset_group 分发到对应的 spotting eval 实现。

    Args:
        k_p: 全局 k_p（ME-TST 对齐：LOSO 循环外预计算，所有 fold 共用）。
             为 None 时退回到 per-subject 计算（旧行为）。
        verbose: 是否打印详细的预测区间和GT区间对比（仅第1个epoch使用）
    """
    fn = _SPOTTING_EVAL_REGISTRY.get(dataset_group)
    if fn is None:
        return None  # 该数据集尚未注册 spotting eval，跳过
    return fn(test_subject=test_subject, ckpt_path=ckpt_path, config=config, device=device, k_p=k_p, verbose=verbose)


# ---------------------------------------------------------------------------
# DataLoader 工厂（解耦：按 dataset_group 创建对应的 DataLoader）
# ---------------------------------------------------------------------------
def create_dataloaders(
    dataset_group: str,
    test_subjects: List[str],
    config: dict,
    verbose: bool = True,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """根据数据集类型创建训练/测试 DataLoader。

    - scales_sec       来自 config.model.scales（训练子集）
    - precomputed_scales 来自 config.model.precomputed_scales（预处理超集，可选）
    如果 precomputed_scales 存在，列表加载时会校验 scales_sec ⊆ precomputed_scales。
    """
    processed_root = config['data']['processed_root']
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']
    scales_sec: List[float] = config['model']['scales']
    precomputed_scales: List[float] = config['model'].get('precomputed_scales', None)

    if dataset_group == 'sammlv':
        return create_sammlv_dataloaders(
            test_subjects=test_subjects,
            processed_root=processed_root,
            batch_size=batch_size,
            num_workers=num_workers,
            scales_sec=scales_sec,
            precomputed_scales=precomputed_scales,
            verbose=verbose,
        )
    elif dataset_group == 'casme3lv':
        from detection.loaders.casme3lv_dataset import create_casme3lv_dataloaders
        return create_casme3lv_dataloaders(
            test_subjects=test_subjects,
            processed_root=processed_root,
            batch_size=batch_size,
            num_workers=num_workers,
            scales_sec=scales_sec,
            precomputed_scales=precomputed_scales,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unsupported dataset_group: {dataset_group!r}. "
                         f"Supported: {list(_SPOTTING_EVAL_REGISTRY.keys())}")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """线性预热 + 余弦退火 LR 调度器。"""
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        initial_lr = optimizer.param_groups[0]['lr']
        return max(min_lr / initial_lr, cosine_decay)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_class_weights_from_df(
    df,  # pd.DataFrame — 训练集标注
    num_classes: int,
    neutral_in_classification: bool,
    device: torch.device,
) -> torch.Tensor:
    """直接从标注 DataFrame 统计类别权重，避免重复 IO。"""
    from collections import Counter
    counts: Counter = Counter()
    for _, row in df.iterrows():
        is_neutral = bool(row['is_neutral'])
        label = int(row['label_3class'])
        if neutral_in_classification:
            counts[num_classes - 1 if is_neutral else label] += 1
        else:
            if not is_neutral:
                counts[label] += 1

    total = max(sum(counts.values()), 1)
    weights = torch.ones(num_classes, dtype=torch.float32, device=device)
    for cls_id in range(num_classes):
        if counts[cls_id] > 0:
            weights[cls_id] = total / (num_classes * counts[cls_id])
    return weights / weights.mean()


def prepare_multiscale_inputs(
    face_features: torch.Tensor,
    optical_flows: torch.Tensor,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """把 batch 张量拆成多尺度列表格式。

    face_features: (B, num_scales+1, C, H, W)
      [:, 0]    = reference_frame
      [:, 1:]   = past frames at each scale
    optical_flows: (B, num_scales, 3, H, W)

    num_scales 从 face_features.shape[1]-1 自动推断，无需手动传入。

    Returns:
        multiscale_face: List[(B, 2, C, H, W)] — [past, reference] × num_scales
        multiscale_flow: List[(B, 3, H, W)]    × num_scales
    """
    num_scales = face_features.shape[1] - 1  # 自动推断
    reference = face_features[:, 0:1]        # (B, 1, C, H, W)
    past_frames = face_features[:, 1:]       # (B, num_scales, C, H, W)
    multiscale_face = [
        torch.cat([past_frames[:, i:i+1], reference], dim=1)
        for i in range(num_scales)
    ]
    multiscale_flow = [optical_flows[:, i] for i in range(num_scales)]
    return multiscale_face, multiscale_flow


def build_cls_labels(
    labels: torch.Tensor,
    is_neutral: torch.Tensor,
    neutral_in_classification: bool,
    num_classes: int,
) -> torch.Tensor:
    """构造分类 loss 用的 label tensor。

    neutral_in_classification=True : 中性样本 label 设为 num_classes-1
    neutral_in_classification=False: 不修改（只有微表情样本会参与 loss）
    """
    cls_labels = labels.clone()
    if neutral_in_classification:
        cls_labels[is_neutral] = num_classes - 1
    return cls_labels


def compute_cls_loss(
    classification_criterion: nn.Module,
    classification_logits: Optional[torch.Tensor],
    labels: torch.Tensor,
    is_neutral: torch.Tensor,
    neutral_in_classification: bool,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """统一计算分类 loss，避免重复 if-else。"""
    if classification_logits is None:
        return torch.tensor(0.0, device=device)

    if neutral_in_classification:
        cls_labels = build_cls_labels(labels, is_neutral, neutral_in_classification, num_classes)
        return classification_criterion(classification_logits, cls_labels)
    else:
        micro_mask = ~is_neutral
        if micro_mask.sum() == 0:
            return torch.tensor(0.0, device=device)
        return classification_criterion(classification_logits[micro_mask], labels[micro_mask])


def collect_cls_preds(
    classification_logits: Optional[torch.Tensor],
    labels: torch.Tensor,
    is_neutral: torch.Tensor,
    neutral_in_classification: bool,
    num_classes: int,
) -> Tuple[List[int], List[int]]:
    """收集分类预测值和 GT，用于 epoch 结束后计算 UF1/UAR。"""
    if classification_logits is None:
        return [], []
    if neutral_in_classification:
        cls_labels = build_cls_labels(labels, is_neutral, neutral_in_classification, num_classes)
        _, predicted = classification_logits.max(1)
        return predicted.cpu().tolist(), cls_labels.cpu().tolist()
    else:
        micro_mask = ~is_neutral
        if micro_mask.sum() == 0:
            return [], []
        _, predicted = classification_logits[micro_mask].max(1)
        return predicted.cpu().tolist(), labels[micro_mask].cpu().tolist()


def compute_cls_metrics(preds: List[int], gts: List[int]) -> Dict[str, float]:
    """计算 UF1/UAR/Precision（macro），列表为空时返回 0。"""
    if not preds:
        return {'uf1': 0.0, 'uar': 0.0, 'precision': 0.0}
    return {
        'uf1': float(f1_score(gts, preds, average='macro', zero_division=0)),
        'uar': float(recall_score(gts, preds, average='macro', zero_division=0)),
        'precision': float(precision_score(gts, preds, average='macro', zero_division=0)),
    }


# ---------------------------------------------------------------------------
# 核心训练函数
# ---------------------------------------------------------------------------
def train_one_subject(
    config: dict,
    test_subject: str,
    dataset_group: str,
    timestamp: str,
    device: str = 'cuda',
    global_k_p: Optional[int] = None,
) -> Dict:
    """训练单个 LOSO fold，返回 best_metrics。

    Args:
        global_k_p: 全局 k_p（严格对齐 ME-TST）。应在 LOSO 循环外预计算，所有 fold 共用。
                    为 None 时退回 per-subject 计算（不推荐）。
    """
    print(f"\n{'='*80}")
    print(f"LOSO Fold: dataset={dataset_group}, test_subject={test_subject}")
    print(f"{'='*80}\n")

    # ── 保存目录 ──────────────────────────────────────────────────────────
    if config['loso']['save_per_subject']:
        # 如果设置了 use_timestamp_subdir=False，则不创建时间戳子目录（用于消融实验）
        use_timestamp = config.get('logging', {}).get('use_timestamp_subdir', True)
        if use_timestamp:
            save_dir = (
                Path(config['logging']['save_dir'])
                / f'{dataset_group}_detection_{timestamp}'
                / f'subject_{test_subject}'
            )
        else:
            # 消融实验模式：不使用时间戳，确保路径固定
            save_dir = (
                Path(config['logging']['save_dir'])
                / f'subject_{test_subject}'
            )
        save_dir.mkdir(parents=True, exist_ok=True)
    else:
        save_dir = None

    # ── 数据 ──────────────────────────────────────────────────────────────
    train_loader, test_loader = create_dataloaders(
        dataset_group=dataset_group,
        test_subjects=[test_subject],
        config=config,
        verbose=True,
    )

    neutral_in_classification: bool = config['training'].get('neutral_in_classification', False)
    # 基础类别数由 config 决定（LV 数据集为 4：positive/negative/surprise/others），含中性则 +1
    base_classes: int = config['model'].get('num_classes', 4)
    num_classes: int = base_classes + 1 if neutral_in_classification else base_classes
    scales_sec: List[float] = config['model']['scales']

    print(f"分类模式: {'含中性 (' + str(num_classes) + '-class)' if neutral_in_classification else str(num_classes) + '-class (仅微表情)'}")
    print(f"多尺度: {scales_sec} s  ({len(scales_sec)} 尺度)\n")

    # ── 模型 ──────────────────────────────────────────────────────────────
    model = MultiScaleTemporalDetector(
        num_classes=num_classes,
        guided_net_config={
            'num_classes': num_classes,
            'stage_channels': config['model']['stage_channels'],
            'stage_blocks': config['model']['stage_blocks'],
            'guidance_layers': config['model']['guidance_layers'],
            'num_heads': config['model']['num_heads'],
            'transformer_dropout': config['model']['transformer_dropout'],
            'sr_ratios': config['model']['sr_ratios'],
            'cnn_dropout': config['model']['cnn_dropout'],
            'classifier_dropout': config['model']['classifier_dropout'],
            'ablation': config['model'].get('ablation', {}),
        },
        scales=config['model']['scales'],
        share_weights=config['model'].get('share_weights', True),
        fusion_type=config['model'].get('fusion_type', 'attention'),
        use_dual_task=config['model'].get('use_dual_task', True),
    ).to(device)

    # ── 优化器 ────────────────────────────────────────────────────────────
    lr = config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']
    betas = tuple(config['training'].get('betas', [0.9, 0.999]))
    optimizer_type = config['training'].get('optimizer', 'adamw').lower()
    OptimizerCls = {'adamw': optim.AdamW, 'adam': optim.Adam}.get(optimizer_type)
    if OptimizerCls is None:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    optimizer = OptimizerCls(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    print(f"Optimizer={optimizer_type}, lr={lr}, wd={weight_decay}, betas={betas}")

    # ── LR 调度器 ─────────────────────────────────────────────────────────
    num_epochs = config['training']['epochs']
    warmup_epochs = config['training'].get('warmup_epochs', 5)
    min_lr = config['training'].get('min_lr', lr * 0.1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_epochs,
        num_training_steps=num_epochs, min_lr=min_lr,
    )

    # ── 损失函数 ──────────────────────────────────────────────────────────
    detection_criterion = nn.SmoothL1Loss()
    # 类别权重直接从 DataFrame 统计，避免遍历 __getitem__
    class_weights = compute_class_weights_from_df(
        df=train_loader.dataset.df[
            train_loader.dataset.df['subject'].astype(str) != str(test_subject)
        ],
        num_classes=num_classes,
        neutral_in_classification=neutral_in_classification,
        device=device,
    )
    classification_criterion = nn.CrossEntropyLoss(weight=class_weights)

    lambda_det = config['training'].get('detection_loss_weight', 1.0)
    lambda_cls = config['training'].get('classification_loss_weight', 1.0)
    grad_clip = config['training'].get('grad_clip', None)

    print(f"Class weights: {class_weights.cpu().numpy().round(4)}")
    print(f"Loss weights: det={lambda_det}, cls={lambda_cls}\n")

    # ── TensorBoard ───────────────────────────────────────────────────────
    writer = None
    if save_dir and TENSORBOARD_AVAILABLE:
        log_dir = (
            Path(config['logging']['tensorboard_dir'])
            / f'{dataset_group}_detection_{timestamp}'
            / f'subject_{test_subject}'
        )
        writer = SummaryWriter(str(log_dir))

    # ── Spotting eval 配置 ─────────────────────────────────────────────────
    spotting_cfg = config.get('spotting_eval', {})
    spotting_enabled: bool = spotting_cfg.get('enabled', True)
    spotting_eval_interval: int = spotting_cfg.get('eval_interval', 5)

    # ── 训练状态 ──────────────────────────────────────────────────────────
    best_spotting_f1: float = -1.0   # 主标准：spotting F1（有重叠即TP）
    best_acc: float = 0.0             # fallback 标准（首次 spotting eval 前）
    best_epoch: int = 0
    best_metrics: Dict = {}
    
    # Early stopping: 当F1连续2次不增长时停止训练
    prev_spotting_f1: float = -1.0
    no_improve_count: int = 0
    early_stop_patience: int = 2

    # ── Epoch 循环 ────────────────────────────────────────────────────────
    for epoch in range(num_epochs):
        # ---- 动态损失权重：前3个epoch线性降为0.1 --------------------
        if epoch < 3:
            # Epoch 0: 1.0, Epoch 1: 0.7, Epoch 2: 0.4
            lambda_det = 1.0 - 0.9 * (epoch / 3)
        else:
            # Epoch 3+: 0.1
            lambda_det = 0.1
        
        # ---- 训练阶段 ------------------------------------------------
        model.train()
        train_loss = train_det_loss = train_cls_loss = 0.0
        train_correct = train_total = 0
        train_cls_correct = train_cls_total = 0  # 分类准确率统计
        train_preds_list: List[int] = []
        train_gts_list: List[int] = []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for features, targets in pbar:
            face_features = features['face_features'].to(device)
            optical_flows = features['optical_flows'].to(device)
            labels = targets['label'].to(device)
            is_neutral = targets['is_neutral'].to(device)
            detection_target = targets['micro_probability'].to(device)

            mf, mo = prepare_multiscale_inputs(face_features, optical_flows)

            optimizer.zero_grad()
            det_scores, cls_logits, _ = model(mf, mo)

            det_loss = detection_criterion(det_scores, detection_target)
            cls_loss = compute_cls_loss(
                classification_criterion, cls_logits,
                labels, is_neutral, neutral_in_classification, num_classes, device,
            )
            loss = lambda_det * det_loss + lambda_cls * cls_loss
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            # 统计
            train_loss += loss.item()
            train_det_loss += det_loss.item()
            train_cls_loss += cls_loss.item()

            det_pred = (det_scores > 0.5).float()
            det_gt   = (detection_target > 0.39).float()
            train_total += labels.size(0)
            train_correct += det_pred.eq(det_gt).sum().item()

            p_list, g_list = collect_cls_preds(
                cls_logits, labels, is_neutral, neutral_in_classification, num_classes,
            )
            train_preds_list.extend(p_list)
            train_gts_list.extend(g_list)
            
            # 统计分类准确率
            # neutral_in_classification=False: 只统计微表情样本的情绪分类
            # neutral_in_classification=True:  统计所有样本（微表情4类+中性第5类）
            if len(p_list) > 0:
                train_cls_total += len(p_list)
                train_cls_correct += sum([1 for p, g in zip(p_list, g_list) if p == g])

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'det': f'{det_loss.item():.4f}',
                'cls': f'{cls_loss.item():.4f}',
                'det_acc': f'{100.*train_correct/train_total:.1f}%',
            })

        n_train = len(train_loader)
        train_acc = 100. * train_correct / train_total
        train_cls_acc = 100. * train_cls_correct / train_cls_total if train_cls_total > 0 else 0.0
        train_loss /= n_train
        train_det_loss /= n_train
        train_cls_loss /= n_train
        train_metrics = compute_cls_metrics(train_preds_list, train_gts_list)

        # ---- 验证阶段 ------------------------------------------------
        model.eval()
        test_loss = test_det_loss = test_cls_loss = 0.0
        test_correct = test_total = 0
        test_cls_correct = test_cls_total = 0  # 分类准确率统计
        test_preds_list: List[int] = []
        test_gts_list: List[int] = []

        with torch.no_grad():
            pbar = tqdm(test_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for features, targets in pbar:
                face_features = features['face_features'].to(device)
                optical_flows = features['optical_flows'].to(device)
                labels = targets['label'].to(device)
                is_neutral = targets['is_neutral'].to(device)
                detection_target = targets['micro_probability'].to(device)

                mf, mo = prepare_multiscale_inputs(face_features, optical_flows)
                det_scores, cls_logits, _ = model(mf, mo)

                det_loss = detection_criterion(det_scores, detection_target)
                cls_loss = compute_cls_loss(
                    classification_criterion, cls_logits,
                    labels, is_neutral, neutral_in_classification, num_classes, device,
                )
                loss = lambda_det * det_loss + lambda_cls * cls_loss

                test_loss += loss.item()
                test_det_loss += det_loss.item()
                test_cls_loss += cls_loss.item()

                det_pred = (det_scores > 0.5).float()
                det_gt   = (detection_target > 0.39).float()
                test_total += labels.size(0)
                test_correct += det_pred.eq(det_gt).sum().item()

                p_list, g_list = collect_cls_preds(
                    cls_logits, labels, is_neutral, neutral_in_classification, num_classes,
                )
                test_preds_list.extend(p_list)
                test_gts_list.extend(g_list)
                
                # 统计分类准确率
                # neutral_in_classification=False: 只统计微表情样本的情绪分类
                # neutral_in_classification=True:  统计所有样本（微表情4类+中性第5类）
                if len(p_list) > 0:
                    test_cls_total += len(p_list)
                    test_cls_correct += sum([1 for p, g in zip(p_list, g_list) if p == g])

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'det': f'{det_loss.item():.4f}',
                    'cls': f'{cls_loss.item():.4f}',
                    'det_acc': f'{100.*test_correct/test_total:.1f}%',
                })

        n_test = len(test_loader)
        test_acc = 100. * test_correct / test_total
        test_cls_acc = 100. * test_cls_correct / test_cls_total if test_cls_total > 0 else 0.0
        test_loss /= n_test
        test_det_loss /= n_test
        test_cls_loss /= n_test
        test_metrics = compute_cls_metrics(test_preds_list, test_gts_list)

        scheduler.step()

        # ---- 日志 -------------------------------------------------------
        print(
            f"\nEpoch {epoch+1}/{num_epochs} | "
            f"[{neutral_in_classification and str(num_classes)+'-class' or str(num_classes)+'-class (no neutral)'}] | "
            f"λ_det={lambda_det:.2f}, λ_cls={lambda_cls:.1f}"
        )
        print(
            f"  [Train] Loss={train_loss:.4f} (det={train_det_loss:.4f}, cls={train_cls_loss:.4f}) "
            f"DetAcc={train_acc:.2f}%  ClsAcc={train_cls_acc:.2f}%  "
            f"UF1={train_metrics['uf1']:.4f}  UAR={train_metrics['uar']:.4f}"
        )
        print(
            f"  [Val]   Loss={test_loss:.4f} (det={test_det_loss:.4f}, cls={test_cls_loss:.4f}) "
            f"DetAcc={test_acc:.2f}%  ClsAcc={test_cls_acc:.2f}%  "
            f"UF1={test_metrics['uf1']:.4f}  UAR={test_metrics['uar']:.4f}"
        )
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")

        if writer:
            for split, m, det_acc, cls_acc, loss_total, d_loss, c_loss in [
                ('train', train_metrics, train_acc, train_cls_acc, train_loss, train_det_loss, train_cls_loss),
                ('val',   test_metrics,  test_acc,  test_cls_acc,  test_loss,  test_det_loss,  test_cls_loss),
            ]:
                writer.add_scalar(f'Loss/{split}_total', loss_total, epoch)
                writer.add_scalar(f'Loss/{split}_det', d_loss, epoch)
                writer.add_scalar(f'Loss/{split}_cls', c_loss, epoch)
                writer.add_scalar(f'Acc/{split}_det', det_acc, epoch)
                writer.add_scalar(f'Acc/{split}_cls', cls_acc, epoch)
                writer.add_scalar(f'UF1/{split}', m['uf1'], epoch)
                writer.add_scalar(f'UAR/{split}', m['uar'], epoch)
            writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        # ---- 每 epoch 保存 checkpoint --------------------------------
        if save_dir:
            ckpt = save_dir / f'epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'val_acc': test_acc,
                'val_uf1': test_metrics['uf1'],
                'val_uar': test_metrics['uar'],
            }, ckpt)
            print(f"  ✓ 保存周期 checkpoint → {ckpt}")

        # ---- Spotting eval（eval_interval>0 时：第1个epoch + 每隔N epoch）-----------
        # eval_interval=0 表示禁用 spotting eval
        should_eval_spotting = spotting_enabled and save_dir and spotting_eval_interval > 0 and (
            (epoch + 1) == 1 or (epoch + 1) % spotting_eval_interval == 0
        )
        
        if should_eval_spotting:
            tmp_ckpt = save_dir / f'_tmp_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
            }, tmp_ckpt)
            try:
                # 每次eval都显示详细区间对比
                sp_metrics = run_spotting_eval(
                    dataset_group=dataset_group,
                    test_subject=test_subject,
                    ckpt_path=str(tmp_ckpt),
                    config=config,
                    device=device,
                    k_p=global_k_p,
                    verbose=True,  # 每次都打印详细区间
                )
                if sp_metrics is not None:
                    sp_f1 = sp_metrics.get('f1', 0.0)
                    print(
                        f"  [Spotting] Epoch {epoch+1}: "
                        f"F1={sp_f1:.4f}  "
                        f"P={sp_metrics.get('precision',0):.4f}  R={sp_metrics.get('recall',0):.4f}  "
                        f"TP={sp_metrics.get('tp',0)}  FP={sp_metrics.get('fp',0)}  FN={sp_metrics.get('fn',0)}"
                    )
                    if writer:
                        writer.add_scalar('Spotting/F1', sp_f1, epoch)
                        writer.add_scalar('Spotting/P', sp_metrics.get('precision', 0), epoch)
                        writer.add_scalar('Spotting/R', sp_metrics.get('recall', 0), epoch)

                    if sp_f1 > best_spotting_f1:
                        best_spotting_f1 = sp_f1
                        best_epoch = epoch + 1
                        best_metrics = {
                            'epoch': best_epoch,
                            'best_criterion': 'spotting_f1',
                            'spotting_f1': sp_f1,
                            'spotting_precision': sp_metrics.get('precision', 0.0),
                            'spotting_recall': sp_metrics.get('recall', 0.0),
                            'spotting_tp': sp_metrics.get('tp', 0),
                            'spotting_fp': sp_metrics.get('fp', 0),
                            'spotting_fn': sp_metrics.get('fn', 0),
                            'val_acc': test_acc,
                            'val_uf1': test_metrics['uf1'],
                            'val_uar': test_metrics['uar'],
                            'neutral_in_classification': neutral_in_classification,
                        }
                        best_model_path = save_dir / 'best_model.pth'
                        shutil.copy2(str(tmp_ckpt), str(best_model_path))
                        print(f"  ✓ Best model updated: Epoch {best_epoch}, F1={best_spotting_f1:.4f}")
                    
                    # Early stopping: 检查F1是否连续不增长
                    if sp_f1 > prev_spotting_f1:
                        # F1有提升，重置计数
                        no_improve_count = 0
                        prev_spotting_f1 = sp_f1
                    else:
                        # F1未提升，计数+1
                        no_improve_count += 1
                        prev_spotting_f1 = sp_f1
                        print(f"  ⚠ F1未提升 ({no_improve_count}/{early_stop_patience})")
                        
                        if no_improve_count >= early_stop_patience:
                            print(f"\n⏹ Early stopping: F1连续{early_stop_patience}次未提升，停止训练")
                            print(f"  最佳模型: Epoch {best_epoch}, F1={best_spotting_f1:.4f}")
                            break  # 跳出epoch循环

            except Exception as e:
                print(f"  [Spotting] Epoch {epoch+1} 跳过，原因: {e}")
            finally:
                tmp_ckpt.unlink(missing_ok=True)

        # ---- Fallback best model（spotting eval 首次运行前）----------------
        if best_spotting_f1 < 0 and test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            best_metrics = {
                'epoch': best_epoch,
                'best_criterion': 'val_acc_fallback',
                'val_acc': test_acc,
                'val_uf1': test_metrics['uf1'],
                'val_uar': test_metrics['uar'],
                'neutral_in_classification': neutral_in_classification,
            }
            if save_dir:
                best_model_path = save_dir / 'best_model.pth'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': config,
                }, best_model_path)
                print(f"  ✓ [Fallback] Best model: Epoch {best_epoch}, Val Acc={test_acc:.2f}%")
        elif test_acc > best_acc:
            best_acc = test_acc

    if writer:
        writer.close()

    if best_spotting_f1 >= 0:
        print(f"\n最佳: Epoch {best_epoch}, Spotting F1={best_spotting_f1:.4f}")
    else:
        print(f"\n最佳 (Fallback): Epoch {best_epoch}, Val Acc={best_acc:.2f}%")

    return best_metrics


# ---------------------------------------------------------------------------
# LOSO 入口
# ---------------------------------------------------------------------------
def train_loso(config_path: str):
    """执行完整的 LOSO 交叉验证。"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    set_seed(config.get('seed', 42))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    dataset_group = config['data']['dataset_group']

    # ── run_tag 统一管理输出路径 ──────────────────────────────────────────
    # 优先用 logging.run_tag；若未设置则退回 dataset_group
    run_tag = config.get('logging', {}).get('run_tag', dataset_group)
    config['logging']['save_dir']      = f"checkpoints/{run_tag}"
    config['loso']['results_dir']      = f"results/loso/{run_tag}"
    config['logging']['tensorboard_dir'] = f"runs/{run_tag}"
    print(f"run_tag: {run_tag}")
    print(f"  save_dir:       checkpoints/{run_tag}")
    print(f"  tensorboard:    runs/{run_tag}")
    print(f"  results_dir:    results/loso/{run_tag}")

    subjects = get_all_subjects(
        annotation_file=str(
            Path(config['data']['processed_root']) / f'{dataset_group}_annotations.csv'
        )
    )

    print(f"\n{'='*80}")
    print(f"Timestamp: {timestamp}  Dataset: {dataset_group}  Subjects: {len(subjects)}")
    print(f"{'='*80}\n")

    results_dir = None
    if config['loso'].get('save_final_results', True):
        # 如果设置了 use_timestamp_subdir=False，则不创建时间戳子目录（用于消融实验）
        use_timestamp = config['loso'].get('use_timestamp_subdir', True)
        if use_timestamp:
            results_dir = Path(config['loso']['results_dir']) / f'{dataset_group}_detection_{timestamp}'
        else:
            results_dir = Path(config['loso']['results_dir'])
        results_dir.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict] = []
    spotting_cfg = config.get('spotting_eval', {})

    # ── 全局 k_p（严格对齐 ME-TST）─────────────────────────────────────────
    # ME-TST 在 LOSO 循环开始前用「所有 subject」的 GT 一次性算出全局 k_p，
    # 整个 LOSO 过程所有 fold 共用同一个值。
    global_k_p: Optional[int] = None
    if spotting_cfg.get('enabled', True) and dataset_group == 'sammlv':
        from detection.sammlv_spotting_pipeline import compute_global_k_p
        global_k_p = compute_global_k_p(
            data_root=config['data'].get('data_root', 'datasets'),
            processed_root=config['data'].get('processed_root', 'data/processed'),
        )
    elif spotting_cfg.get('enabled', True) and dataset_group == 'casme3lv':
        from detection.casme3lv_spotting_pipeline import compute_global_k_p as casme3lv_global_k_p
        global_k_p = casme3lv_global_k_p(
            data_root=config['data'].get('data_root', 'datasets'),
            processed_root=config['data'].get('processed_root', 'data/processed'),
        )

    for subject in subjects:
        print(f"\n{'#'*80}")
        print(f"# LOSO: dataset={dataset_group}, test_subject={subject}")
        print(f"{'#'*80}")

        fold_metrics = train_one_subject(
            config=config,
            test_subject=subject,
            dataset_group=dataset_group,
            timestamp=timestamp,
            device=device,
            global_k_p=global_k_p,
        )

        fold_results: Dict = {
            'test_subject': subject,
            'best_epoch': fold_metrics.get('epoch', -1),
            'best_criterion': fold_metrics.get('best_criterion', 'unknown'),
            'val_acc': fold_metrics.get('val_acc', 0.0),
            'val_uf1': fold_metrics.get('val_uf1', 0.0),
            'val_uar': fold_metrics.get('val_uar', 0.0),
        }

        # Spotting final 确认：直接使用训练循环中记录的指标，无需重复推理
        if fold_metrics.get('best_criterion') == 'spotting_f1':
            fold_results['spotting'] = {
                'f1':        fold_metrics.get('spotting_f1', 0.0),
                'precision': fold_metrics.get('spotting_precision', 0.0),
                'recall':    fold_metrics.get('spotting_recall', 0.0),
                'tp':        fold_metrics.get('spotting_tp', 0),
                'fp':        fold_metrics.get('spotting_fp', 0),
                'fn':        fold_metrics.get('spotting_fn', 0),
            }
            print(
                f"[Summary] subject={subject}  "
                f"F1={fold_results['spotting']['f1']:.4f}  "
                f"P={fold_results['spotting']['precision']:.4f}  "
                f"R={fold_results['spotting']['recall']:.4f}  "
                f"TP={fold_results['spotting']['tp']}  "
                f"FP={fold_results['spotting']['fp']}  "
                f"FN={fold_results['spotting']['fn']}"
            )

        all_results.append(fold_results)

        if results_dir:
            fold_result_file = results_dir / f'fold_{subject}_results.json'
            with open(fold_result_file, 'w') as f:
                json.dump(fold_results, f, indent=2)

    # ── 汇总统计 ─────────────────────────────────────────────────────────
    avg_acc = float(np.mean([r.get('val_acc', 0.0) for r in all_results]))
    std_acc = float(np.std([r.get('val_acc', 0.0) for r in all_results]))

    sp_results = [r['spotting'] for r in all_results if 'spotting' in r]
    
    # Macro Average（per-subject平均）
    avg_sp_f1   = float(np.mean([r['f1']   for r in sp_results])) if sp_results else None
    avg_sp_prec = float(np.mean([r['precision'] for r in sp_results])) if sp_results else None
    avg_sp_rec  = float(np.mean([r['recall'] for r in sp_results])) if sp_results else None
    
    # Micro Average（全局累积TP/FP/FN）
    total_tp = sum([r['tp'] for r in sp_results]) if sp_results else 0
    total_fp = sum([r['fp'] for r in sp_results]) if sp_results else 0
    total_fn = sum([r['fn'] for r in sp_results]) if sp_results else 0
    
    # 全局F1和Recall
    global_precision = float(total_tp / max(total_tp + total_fp, 1))
    global_recall = float(total_tp / max(total_tp + total_fn, 1))
    global_f1 = float(2 * global_precision * global_recall / max(global_precision + global_recall, 1e-12))

    summary = {
        'timestamp': timestamp,
        'dataset_group': dataset_group,
        'num_subjects': len(subjects),
        'avg_val_acc': avg_acc,
        'std_val_acc': std_acc,
        # Macro Average (per-subject平均)
        'macro_spotting_f1':  avg_sp_f1,
        'macro_spotting_precision': avg_sp_prec,
        'macro_spotting_recall': avg_sp_rec,
        # Micro Average (全局累积)
        'micro_spotting_tp': total_tp,
        'micro_spotting_fp': total_fp,
        'micro_spotting_fn': total_fn,
        'micro_spotting_precision': global_precision,
        'micro_spotting_recall': global_recall,
        'micro_spotting_f1': global_f1,
        'all_results': all_results,
    }

    if results_dir:
        with open(results_dir / 'loso_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"LOSO 完成  timestamp={timestamp}  dataset={dataset_group}")
    print(f"Val Acc: {avg_acc:.2f}% ± {std_acc:.2f}%")
    if avg_sp_f1 is not None:
        print(f"\n【Spotting - Macro Average (per-subject平均)】")
        print(f"  F1:        {avg_sp_f1:.4f}")
        print(f"  Precision: {avg_sp_prec:.4f}")
        print(f"  Recall:    {avg_sp_rec:.4f}")
        
        print(f"\n【Spotting - Micro Average (全局累积)】")
        print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")
        print(f"  F1:        {global_f1:.4f}")
        print(f"  Precision: {global_precision:.4f}")
        print(f"  Recall:    {global_recall:.4f}")
    if results_dir:
        print(f"\nResults → {results_dir}")
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description='微表情检测训练（LOSO）')
    parser.add_argument('--config', type=str, default='configs/sammlv_detection.yaml',
                        help='配置文件路径')
    args = parser.parse_args()
    train_loso(args.config)


if __name__ == '__main__':
    main()
