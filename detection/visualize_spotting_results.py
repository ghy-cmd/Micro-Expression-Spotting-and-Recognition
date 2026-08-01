"""detection/visualize_spotting_results.py

对 checkpoints/detection_ablation_sammlv_scales_02_04_08_12_best 下各被试的
best_model.pth 加载权重，按照训练时每5个epoch的评估方法，做 spotting 推理，
并可视化：
  - 帧级检测得分曲线（per-frame score）
  - 帧级识别分支 softmax 概率（cls_probs，可选副图）
  - 预测区间（pred intervals）
  - 微表情区间（micro GT，含 other/nolabel 的非 Macro 类型）
  - 宏表情区间（macro GT）

只处理「有微表情」的视频。

──────────────────────────────────────────────────────
缓存机制（避免重复推理）
──────────────────────────────────────────────────────
每条视频推理完成后，把 per_frame_det_score（shape=(N,)）和
per_frame_cls_probs（shape=(N, C)）存为 .npz 文件：

  {output_dir}/scores/subject_{XXX}/{video_name}.npz
    ├─ det_score   : float32 array, shape=(N,)
    ├─ cls_probs   : float32 array, shape=(N, C)
    └─ frame_offset: int scalar

下次运行时，若同一视频的 .npz 已存在且 --force_infer 未指定，
则直接加载缓存，跳过模型推理。

──────────────────────────────────────────────────────
输出目录结构
──────────────────────────────────────────────────────
results/visualize_spotting/
  ├─ scores/
  │    ├─ subject_006/
  │    │    ├─ 006_1.npz          ← 推理分数缓存
  │    │    └─ 006_2.npz
  │    └─ subject_007/
  │         └─ 007_1.npz
  ├─ subject_006/
  │    ├─ 006_1.png               ← 单视频可视化图
  │    └─ 006_2.png
  ├─ subject_007/
  │    └─ 007_1.png
  └─ loso_summary.png             ← 汇总 P/R/F1 柱状图
"""

from __future__ import annotations

import csv
import os
import sys
import argparse
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ────────────────────────────────────────────────
# 将项目根目录加入 sys.path
# ────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent   # detection/
_PROJECT_ROOT = _SCRIPT_DIR.parent              # micro-expression/
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use('Agg')  # 无 GUI 环境
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

from detection.multiscale_detector import MultiScaleTemporalDetector
from detection.sammlv_gt import load_sammlv_micro_gt_intervals
from detection.sammlv_gt_all import load_sammlv_all_gt_intervals
from detection.casme3lv_gt import load_casme3lv_micro_gt_intervals
from detection.casme3lv_spotting_pipeline import scan_video_frame_ranges_from_cropped_casme3lv
from detection.sammlv_longvideo_infer import (
    infer_video_sliding_window_scores,
    scan_video_frame_ranges_from_cropped,
)
from detection.spotting_eval import (
    Interval,
    compute_k_p_from_gt,
    eval_with_overlap,
    eval_iou05,
    spotting_postprocess_v2,
    spotting_postprocess_v3,
    smooth as _smooth,
    filter_neutral_intervals,
    filter_macro_only_intervals,
)


# ────────────────────────────────────────────────
# 全局配置（与训练评估保持一致）
# ────────────────────────────────────────────────
CKPT_ROOT      = "checkpoints/detection_ablation_sammlv_scales_02_04_08_12_best"
PROCESSED_ROOT = "data/processed"
DATA_ROOT      = "datasets"
FPS            = 200
WINDOW_SEC     = 0.4
STRIDE_SEC     = 0.2
P_THRESHOLD    = 0.45   # 与 configs/sammlv_detection.yaml 的 spotting_eval.p 一致
EXTEND_RATIO   = 0.5
MAX_DURATION_SEC = 1.0
OUTPUT_DIR     = "results/visualize_spotting"

# 后处理最优参数（v3 非对称扩展，任意重叠最优配置）
# 对应 search_postprocess_params.py --metric overlap 搜索结果
# ── SAMM-LV (fps=200) ──────────────────────────────────────────
POST_P             = 0.10   # Moilanen 阈值比例
POST_EXTEND_BEFORE = 0      # 峰值前向扩展帧数
POST_EXTEND_AFTER  = 50     # 峰值后向扩展帧数
POST_MAX_DUR_SEC   = 1.0    # 最大预测区间时长（秒）
POST_SMOOTH_MULT   = 0      # 0=不平滑（平顶区间锚点）
USE_CLS_FILTER     = False  # True=丢弃区间内中性概率最高的预测区间

# ── CASME3-LV (fps=30) ─────────────────────────────────────────
# casme3lv 微表情时长约 0.5~3s（15~90帧@30fps），参数需与 fps=30 匹配
# extend_before/after 按帧数，约等于 sammlv 的 1/6（fps 比值）
CASME3LV_POST_P             = 0.20
CASME3LV_POST_EXTEND_BEFORE = 1      # ~1帧 @ 30fps ≈ 0.033s
CASME3LV_POST_EXTEND_AFTER  = 8      # ~8帧 @ 30fps ≈ 0.267s
CASME3LV_POST_MAX_DUR_SEC   = 1.0    # casme3lv 微表情最大时长（秒）
CASME3LV_POST_SMOOTH_MULT   = 0


def _postprocess_v3(
    det_score: "np.ndarray",
    k_p: int,
    fps: int = FPS,
    extend_before: int = POST_EXTEND_BEFORE,
    extend_after: int = POST_EXTEND_AFTER,
    max_duration_sec: float = POST_MAX_DUR_SEC,
    p: float = POST_P,
    smooth_mult: int = POST_SMOOTH_MULT,
) -> "List[Interval]":
    """统一封装：v3 后处理（默认使用全局最优参数，支持按数据集覆盖）。"""
    raw = det_score.astype(np.float32)
    if smooth_mult > 0:
        score_in = _smooth(raw, k_p * 2 * smooth_mult)
        pre_sm   = True
    else:
        score_in = raw
        pre_sm   = False
    return spotting_postprocess_v3(
        score_in,
        k_p=k_p,
        p=p,
        extend_before=extend_before,
        extend_after=extend_after,
        max_duration_sec=max_duration_sec,
        fps=fps,
        pre_smoothed=pre_sm,
    )


def _get_exp_name_from_ckpt_root(ckpt_root: str) -> str:
    """从 checkpoint 目录路径提取实验配置名称，直接使用目录名本身。"""
    return Path(ckpt_root).name

# 分类标签名（与训练对齐：0=positive,1=negative,2=surprise,3=others,4=neutral(可选)）
CLS_LABEL_NAMES = ['positive', 'negative', 'surprise', 'others', 'neutral']

# 可视化颜色
COLOR_PRED  = "#2196F3"   # 蓝色：预测区间
COLOR_MICRO = "#4CAF50"   # 绿色：微表情 GT
COLOR_MACRO = "#F44336"   # 红色：宏表情 GT


# ────────────────────────────────────────────────
# 分数缓存：存 / 取
# ────────────────────────────────────────────────
def _score_cache_path(output_dir: Path, subject: str, video_name: str) -> Path:
    """返回该视频分数缓存文件的路径。"""
    return output_dir / "scores" / f"subject_{subject}" / f"{video_name}.npz"


def _save_score_cache(
    cache_path: Path,
    det_score: np.ndarray,
    cls_probs: np.ndarray,
    frame_offset: int,
) -> None:
    """把推理分数存为 .npz 文件。"""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(cache_path),
        det_score=det_score.astype(np.float32),
        cls_probs=cls_probs.astype(np.float32),
        frame_offset=np.array(frame_offset, dtype=np.int64),
    )


def _load_score_cache(
    cache_path: Path,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """从 .npz 文件读取推理分数，返回 (det_score, cls_probs, frame_offset)；
    文件不存在则返回 None。"""
    if not cache_path.exists():
        return None
    try:
        data = np.load(str(cache_path), allow_pickle=False)
    except ValueError:
        # 旧版缓存可能含 pickled 数据，删除后重新推理
        cache_path.unlink(missing_ok=True)
        return None
    return (
        data['det_score'],
        data['cls_probs'],
        int(data['frame_offset']),
    )


# ────────────────────────────────────────────────
# 工具：加载模型
# ────────────────────────────────────────────────
def _load_model(
    ckpt_path: str,
    device: str,
    dataset: str = 'sammlv',
) -> MultiScaleTemporalDetector:
    """从 checkpoint 加载模型，自动从 ckpt 内保存的 config 还原网络结构。"""
    ckpt_obj = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    saved_cfg = ckpt_obj.get('config', None)
    if saved_cfg is None:
        fallback_cfg = (
            'configs/casme3lv_detection.yaml' if dataset == 'casme3lv'
            else 'configs/sammlv_detection.yaml'
        )
        print(f"  [WARN] ckpt 中未找到 config，退回到 {fallback_cfg}")
        with open(fallback_cfg, 'r') as f:
            saved_cfg = yaml.safe_load(f)

    neutral_in_classification = saved_cfg.get('training', {}).get('neutral_in_classification', False)
    base_classes = saved_cfg.get('model', {}).get('num_classes', 4)
    num_classes = base_classes + 1 if neutral_in_classification else base_classes

    model = MultiScaleTemporalDetector(
        num_classes=num_classes,
        guided_net_config={
            'num_classes': num_classes,
            'stage_channels': saved_cfg['model']['stage_channels'],
            'stage_blocks': saved_cfg['model']['stage_blocks'],
            'guidance_layers': saved_cfg['model']['guidance_layers'],
            'num_heads': saved_cfg['model']['num_heads'],
            'transformer_dropout': saved_cfg['model']['transformer_dropout'],
            'sr_ratios': saved_cfg['model']['sr_ratios'],
            'cnn_dropout': saved_cfg['model']['cnn_dropout'],
            'classifier_dropout': saved_cfg['model']['classifier_dropout'],
            'ablation': saved_cfg['model'].get('ablation', {}),
        },
        scales=saved_cfg['model'].get('scales', [0.025, 0.1, 0.2, 0.4]),
        share_weights=saved_cfg['model'].get('share_weights', True),
        fusion_type=saved_cfg['model'].get('fusion_type', 'attention'),
        use_dual_task=saved_cfg['model'].get('use_dual_task', True),
    )

    state = ckpt_obj.get('model_state_dict', ckpt_obj)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _read_infer_cfg(
    ckpt_root_p: Path,
    ckpt_name: str = 'best_model.pth',
) -> dict:
    """从第一个可用的 {ckpt_name} 里读出 spotting_eval / data 配置。
    若读不到则退回硬编码默认值。"""
    for subj_dir in sorted(ckpt_root_p.iterdir()):
        if not subj_dir.is_dir() or not subj_dir.name.startswith('subject_'):
            continue
        ckpt_path = subj_dir / ckpt_name
        if not ckpt_path.exists():
            continue
        try:
            ckpt_obj = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
            cfg = ckpt_obj.get('config', {})
            sp  = cfg.get('spotting_eval', {})
            dat = cfg.get('data', {})
            return {
                'fps':              int(dat.get('fps',         FPS)),
                'window_sec':       float(sp.get('window_sec', WINDOW_SEC)),
                'stride_sec':       float(sp.get('stride_sec', STRIDE_SEC)),
                'p':                float(sp.get('p',           P_THRESHOLD)),
                'max_duration_sec': float(sp.get('max_duration_sec', MAX_DURATION_SEC)),
                'extend_ratio':     float(sp.get('extend_ratio',     EXTEND_RATIO)),
            }
        except Exception:
            break
    # 退回默认值
    return {
        'fps': FPS, 'window_sec': WINDOW_SEC, 'stride_sec': STRIDE_SEC,
        'p': P_THRESHOLD, 'max_duration_sec': MAX_DURATION_SEC, 'extend_ratio': EXTEND_RATIO,
    }


# ────────────────────────────────────────────────
# 推理单个视频（含缓存逻辑）
# ────────────────────────────────────────────────
def _infer_one_video(
    model,
    subject: str,
    video_name: str,
    frame_range,
    feature_extractor,
    k_p: int,
    device: str,
    output_dir: Path,
    force_infer: bool = False,
    fps: int = FPS,
    window_sec: float = WINDOW_SEC,
    stride_sec: float = STRIDE_SEC,
    p: float = P_THRESHOLD,
    max_duration_sec: float = MAX_DURATION_SEC,
    extend_ratio: float = EXTEND_RATIO,
    cropped_subdir: str = 'sammlv_cropped_faces',
    processed_root: str = PROCESSED_ROOT,   # 推理时特征帧根目录
    # ── 后处理专用参数（与数据集 fps 匹配） ──────────────────────────
    post_p: float = POST_P,
    post_extend_before: int = POST_EXTEND_BEFORE,
    post_extend_after: int = POST_EXTEND_AFTER,
    post_max_duration_sec: float = POST_MAX_DUR_SEC,
    post_smooth_mult: int = POST_SMOOTH_MULT,
) -> Tuple[np.ndarray, np.ndarray, List[Interval], int]:
    """对单个视频做滑窗推理 + 后处理，优先读取缓存。
    所有推理/后处理参数优先从调用方传入（来自 checkpoint config），
    默认值退回到脚本顶部的硬编码常量。

    Returns:
        per_frame_det  : shape=(N,)      帧级检测得分
        per_frame_cls  : shape=(N, C)    帧级识别 softmax 概率
        pred_intervals : List[Interval]  预测区间（全局 0-based 坐标）
        frame_offset   : int             0-based 全局起始帧
    """
    cache_path = _score_cache_path(output_dir, subject, video_name)

    # ── 优先读缓存 ────────────────────────────────────────────────────────
    if not force_infer:
        cached = _load_score_cache(cache_path)
        if cached is not None:
            per_frame_det, per_frame_cls, frame_offset = cached
            pred_local = _postprocess_v3(
                per_frame_det, k_p=k_p, fps=fps,
                p=post_p,
                extend_before=post_extend_before,
                extend_after=post_extend_after,
                max_duration_sec=post_max_duration_sec,
                smooth_mult=post_smooth_mult,
            )
            # cls 过滤：丢弃区间内中性概率均值最高的区间
            if USE_CLS_FILTER and per_frame_cls is not None and per_frame_cls.ndim == 2:
                pred_local = filter_neutral_intervals(
                    pred_local, per_frame_cls,
                    neutral_class_idx=per_frame_cls.shape[1] - 1,
                    frame_offset=0,
                )
            pred_global = [
                Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
                for itv in pred_local
            ]
            return per_frame_det, per_frame_cls, pred_global, frame_offset

    # ── 推理 ──────────────────────────────────────────────────────────────
    per_frame_det, per_frame_cls = infer_video_sliding_window_scores(
        model=model,
        subject=subject,
        video_name=video_name,
        frame_range=frame_range,
        processed_root=processed_root,
        fps=fps,
        window_sec=window_sec,
        stride_sec=stride_sec,
        batch_size=12,
        device=device,
        feature_extractor=feature_extractor,
        return_cls=True,
        cropped_subdir=cropped_subdir,
    )

    frame_offset = frame_range.first_frame - 1  # 0-based 全局起始帧

    # ── 保存缓存 ──────────────────────────────────────────────────────────
    _save_score_cache(cache_path, per_frame_det, per_frame_cls, frame_offset)

    # ── 后处理 ────────────────────────────────────────────────────────────
    pred_local = _postprocess_v3(
        per_frame_det, k_p=k_p, fps=fps,
        p=post_p,
        extend_before=post_extend_before,
        extend_after=post_extend_after,
        max_duration_sec=post_max_duration_sec,
        smooth_mult=post_smooth_mult,
    )
    # cls 过滤：丢弃区间内中性概率均值最高的区间
    if USE_CLS_FILTER and per_frame_cls is not None and per_frame_cls.ndim == 2:
        pred_local = filter_neutral_intervals(
            pred_local, per_frame_cls,
            neutral_class_idx=per_frame_cls.shape[1] - 1,
            frame_offset=0,
        )
    pred_global = [
        Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
        for itv in pred_local
    ]
    return per_frame_det, per_frame_cls, pred_global, frame_offset


# ────────────────────────────────────────────────
# 可视化单个视频
# ────────────────────────────────────────────────
def _visualize_video(
    video_name: str,
    per_frame_det: np.ndarray,
    per_frame_cls: np.ndarray,    # shape=(N, C)，可为全零
    frame_offset: int,
    pred_intervals: List[Interval],
    micro_intervals: List[Interval],
    macro_intervals: List[Interval],
    subject: str,
    output_path: Path,
    k_p: int = 20,                # 用于计算 Moilanen 阈值线
) -> None:
    """绘制单个视频的可视化图，保存到 output_path。

    上图：帧级检测得分曲线 + 三类区间高亮
    中图（若 cls_probs 非零）：各类别帧级 softmax 概率曲线
    下图：Gantt 时间轴图
    """
    n = len(per_frame_det)
    x = np.arange(n) + frame_offset   # 全局 0-based 帧号

    has_cls = per_frame_cls is not None and per_frame_cls.ndim == 2 and per_frame_cls.max() > 1e-6
    num_rows = 3 if has_cls else 2
    # 高度比：检测图 / 识别图 / Gantt 图，每行高度控制在 2~2.5 英寸
    height_ratios = [2, 2, 1] if has_cls else [2, 1]
    total_height  = sum(height_ratios) * 1.3   # ≈ 6.5 或 3.9 英寸

    fig, axes = plt.subplots(
        num_rows, 1,
        figsize=(20, total_height),
        gridspec_kw={'height_ratios': height_ratios},
    )
    fig.suptitle(
        f"Subject {subject}  |  Video {video_name}  "
        f"(frames {frame_offset}–{frame_offset + n - 1})\n"
        f"Pred={len(pred_intervals)}  Micro GT={len(micro_intervals)}  Macro GT={len(macro_intervals)}",
        fontsize=12, fontweight='bold',
    )

    # ── 上图：检测得分（raw + smooth）+ 阈值线 + 区间高亮 ──────────────────
    ax1 = axes[0]

    # smooth 分数（对齐 _postprocess_v3 的平滑逻辑）
    from detection.spotting_eval import moilanen_threshold
    _raw = per_frame_det.astype(np.float32)
    if POST_SMOOTH_MULT > 0:
        _score_sm = _smooth(_raw, k_p * 2 * POST_SMOOTH_MULT)
    else:
        _score_sm = _raw   # 不平滑，显示原始分数
    _thr = moilanen_threshold(_score_sm, p=POST_P)

    # raw 分数（细线、浅色）
    ax1.plot(x, per_frame_det, color='#AAAAAA', linewidth=0.6,
             label='Raw score', zorder=3, alpha=0.7)
    # smooth 分数（主线，深色）
    ax1.plot(x, _score_sm, color='#1565C0', linewidth=1.1,
             label='Smoothed score', zorder=4)

    ax1.set_xlim(x[0], x[-1])
    # y 轴范围：取 raw + smooth 两条曲线的真实 min/max，加 5% 留白
    _all_vals = np.concatenate([per_frame_det, _score_sm])
    _ymin = float(_all_vals.min())
    _ymax = float(_all_vals.max())
    _pad  = (_ymax - _ymin) * 0.08 + 1e-4
    _det_ymax = _ymax + _pad
    ax1.set_ylim(_ymin - _pad * 0.5, _det_ymax)
    ax1.set_ylabel('Det Score', fontsize=9)
    ax1.tick_params(labelsize=8)
    ax1.grid(True, linewidth=0.3, alpha=0.5)
    ax1.set_xticklabels([])   # 共享 x 轴，顶部不显示刻度

    # Moilanen 阈值线（基于 smooth 分数，与后处理一致）
    ax1.axhline(_thr, color='#FF5722', linewidth=1.1, linestyle='--',
                alpha=0.9, zorder=5, label=f'Threshold={_thr:.3f}')

    for itv in macro_intervals:
        ax1.axvspan(itv.onset, itv.offset, alpha=0.12, color=COLOR_MACRO, zorder=1)
    for itv in micro_intervals:
        ax1.axvspan(itv.onset, itv.offset, alpha=0.20, color=COLOR_MICRO, zorder=2)
    # 预测区间标注箭头：高度贴近 y 轴上限
    y_pred_line = _det_ymax * 0.88
    for itv in pred_intervals:
        ax1.axvspan(itv.onset, itv.offset, alpha=0.30, color=COLOR_PRED, zorder=3)
        ax1.annotate(
            '', xy=(itv.offset, y_pred_line), xytext=(itv.onset, y_pred_line),
            arrowprops=dict(arrowstyle='<->', color=COLOR_PRED, lw=1.5),
        )

    patch_micro = mpatches.Patch(color=COLOR_MICRO, alpha=0.6, label='Micro GT')
    patch_macro = mpatches.Patch(color=COLOR_MACRO, alpha=0.6, label='Macro GT')
    patch_pred  = mpatches.Patch(color=COLOR_PRED,  alpha=0.6, label='Pred interval')
    ax1.legend(handles=[patch_micro, patch_macro, patch_pred],
               loc='upper right', fontsize=8, framealpha=0.8)

    # ── 中图：识别分支 cls_probs（若有）─────────────────────────────────
    if has_cls:
        ax2 = axes[1]
        num_cls = per_frame_cls.shape[1]
        cmap = plt.get_cmap('tab10')
        for c in range(num_cls):
            label = CLS_LABEL_NAMES[c] if c < len(CLS_LABEL_NAMES) else f'cls{c}'
            ax2.plot(x, per_frame_cls[:, c], linewidth=0.7,
                     color=cmap(c), label=label, alpha=0.85)
        for itv in macro_intervals:
            ax2.axvspan(itv.onset, itv.offset, alpha=0.08, color=COLOR_MACRO, zorder=1)
        for itv in micro_intervals:
            ax2.axvspan(itv.onset, itv.offset, alpha=0.12, color=COLOR_MICRO, zorder=2)
        ax2.set_xlim(x[0], x[-1])
        # y 轴范围：所有类别曲线的真实 min/max，加 5% 留白
        _cls_ymin = float(per_frame_cls.min()) if per_frame_cls.size > 0 else 0.0
        _cls_ymax = float(per_frame_cls.max()) if per_frame_cls.size > 0 else 1.0
        _cls_pad  = (_cls_ymax - _cls_ymin) * 0.08 + 1e-4
        ax2.set_ylim(_cls_ymin - _cls_pad * 0.5, _cls_ymax + _cls_pad)
        ax2.set_ylabel('Cls Prob', fontsize=9)
        ax2.tick_params(labelsize=8)
        ax2.grid(True, linewidth=0.3, alpha=0.5)
        ax2.legend(loc='upper right', fontsize=7, framealpha=0.8, ncol=num_cls)
        ax2.set_xticklabels([])
        ax_gantt = axes[2]
    else:
        ax_gantt = axes[1]

    # ── 下图：Gantt 区间图 ────────────────────────────────────────────────
    ax_gantt.set_xlim(x[0], x[-1])
    ax_gantt.set_ylim(0, 4)
    ax_gantt.set_yticks([0.5, 1.5, 2.5])
    ax_gantt.set_yticklabels(['Pred', 'Micro GT', 'Macro GT'], fontsize=8)
    ax_gantt.set_xlabel('Frame (0-based global)', fontsize=9)
    ax_gantt.tick_params(axis='x', labelsize=8)
    ax_gantt.grid(axis='x', linewidth=0.3, alpha=0.5)

    for itv in pred_intervals:
        ax_gantt.barh(0.5, itv.offset - itv.onset + 1, left=itv.onset,
                      height=0.7, color=COLOR_PRED, alpha=0.7, align='center')
    for itv in micro_intervals:
        ax_gantt.barh(1.5, itv.offset - itv.onset + 1, left=itv.onset,
                      height=0.7, color=COLOR_MICRO, alpha=0.7, align='center')
    for itv in macro_intervals:
        ax_gantt.barh(2.5, itv.offset - itv.onset + 1, left=itv.onset,
                      height=0.7, color=COLOR_MACRO, alpha=0.7, align='center')

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    plt.close(fig)


# ────────────────────────────────────────────────
# CSV 汇总写入
# ────────────────────────────────────────────────
def _write_loso_csv_row(
    csv_path: Path,
    ckpt_root: str,
    dataset: str,
    ckpt_name: str,
    post_params: dict,
    gf1_ov: float, gp_ov: float, gr_ov: float,
    tp_ov: int,    fp_ov: int,    fn_ov: int,
    mf1_ov: float,
    ov_e_acc: float, ov_e_f1: float, ov_e_n: int,
    gf1_05: float, gp_05: float, gr_05: float,
    tp_05: int,    fp_05: int,    fn_05: int,
    mf1_05: float,
    i5_e_acc: float, i5_e_f1: float, i5_e_n: int,
    subject_metrics: dict,
) -> None:
    """将本次 LOSO 评估结果追加写入 CSV。

    一行 = 一次完整 run_all() 的调用结果，包含：
    - 实验基本信息：ckpt_root / dataset / ckpt_name / 后处理参数
    - 全局 overlap 指标：Micro-F1/P/R、TP/FP/FN、Macro-F1、情绪 Acc/F1
    - 全局 iou05 指标：同上
    - 每个 subject 的 overlap/iou05 F1（展平为列）
    """
    CLS_NAMES = ["positive", "negative", "surprise", "others", "neutral"]

    # 收集所有被试，以便建立固定的列名
    all_subjects = sorted(subject_metrics.keys())

    header = [
        # 实验信息
        "ckpt_root", "dataset", "ckpt_name",
        # 后处理参数
        "post_p", "post_extend_before", "post_extend_after",
        "post_max_dur_sec", "post_smooth_mult",
        # overlap 全局指标
        "ov_micro_f1", "ov_micro_p", "ov_micro_r",
        "ov_tp", "ov_fp", "ov_fn", "ov_macro_f1",
        "ov_emo_n", "ov_emo_acc", "ov_emo_macro_f1",
        # iou05 全局指标
        "iou_micro_f1", "iou_micro_p", "iou_micro_r",
        "iou_tp", "iou_fp", "iou_fn", "iou_macro_f1",
        "iou_emo_n", "iou_emo_acc", "iou_emo_macro_f1",
        # per-subject overlap F1
        *[f"sub{s}_ov_f1"  for s in all_subjects],
        # per-subject iou05 F1
        *[f"sub{s}_iou_f1" for s in all_subjects],
    ]

    row: dict = {
        "ckpt_root":            ckpt_root,
        "dataset":              dataset,
        "ckpt_name":            ckpt_name,
        # 后处理参数
        "post_p":               post_params.get("p",              ""),
        "post_extend_before":   post_params.get("extend_before",  ""),
        "post_extend_after":    post_params.get("extend_after",   ""),
        "post_max_dur_sec":     post_params.get("max_dur_sec",    ""),
        "post_smooth_mult":     post_params.get("smooth_mult",    ""),
        # overlap 全局指标
        "ov_micro_f1":          round(gf1_ov, 4),
        "ov_micro_p":           round(gp_ov,  4),
        "ov_micro_r":           round(gr_ov,  4),
        "ov_tp":                tp_ov,
        "ov_fp":                fp_ov,
        "ov_fn":                fn_ov,
        "ov_macro_f1":          round(mf1_ov, 4),
        "ov_emo_n":             ov_e_n,
        "ov_emo_acc":           round(ov_e_acc, 4) if ov_e_n > 0 else "",
        "ov_emo_macro_f1":      round(ov_e_f1,  4) if ov_e_n > 0 else "",
        # iou05 全局指标
        "iou_micro_f1":         round(gf1_05, 4),
        "iou_micro_p":          round(gp_05,  4),
        "iou_micro_r":          round(gr_05,  4),
        "iou_tp":               tp_05,
        "iou_fp":               fp_05,
        "iou_fn":               fn_05,
        "iou_macro_f1":         round(mf1_05, 4),
        "iou_emo_n":            i5_e_n,
        "iou_emo_acc":          round(i5_e_acc, 4) if i5_e_n > 0 else "",
        "iou_emo_macro_f1":     round(i5_e_f1,  4) if i5_e_n > 0 else "",
        # per-subject F1
        **{f"sub{s}_ov_f1":  round(subject_metrics[s]["overlap"].get("f1", 0), 4)
           for s in all_subjects},
        **{f"sub{s}_iou_f1": round(subject_metrics[s]["iou05"].get("f1", 0), 4)
           for s in all_subjects},
    }

    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ────────────────────────────────────────────────
# 汇总图（各被试 P/R/F1 柱状图）
# ────────────────────────────────────────────────
def _visualize_summary(
    subject_metrics: Dict[str, Dict],
    output_path: Path,
) -> None:
    subjects = sorted(subject_metrics.keys())
    f1s   = [subject_metrics[s].get('f1', 0.0)        for s in subjects]
    precs = [subject_metrics[s].get('precision', 0.0) for s in subjects]
    recs  = [subject_metrics[s].get('recall', 0.0)    for s in subjects]
    tps   = [int(subject_metrics[s].get('tp', 0))     for s in subjects]
    fps_  = [int(subject_metrics[s].get('fp', 0))     for s in subjects]
    fns   = [int(subject_metrics[s].get('fn', 0))     for s in subjects]

    total_tp = sum(tps)
    total_fp = sum(fps_)
    total_fn = sum(fns)
    global_p  = total_tp / max(total_tp + total_fp, 1)
    global_r  = total_tp / max(total_tp + total_fn, 1)
    global_f1 = 2 * global_p * global_r / max(global_p + global_r, 1e-12)
    macro_f1  = float(np.mean(f1s)) if f1s else 0.0

    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(subjects) * 0.7), 10))
    fig.suptitle(
        f"LOSO Spotting Evaluation  |  "
        f"Micro-F1 = {global_f1:.4f}  Macro-F1 = {macro_f1:.4f}\n"
        f"Global: TP={total_tp}  FP={total_fp}  FN={total_fn}  "
        f"P={global_p:.4f}  R={global_r:.4f}",
        fontsize=13, fontweight='bold',
    )

    x = np.arange(len(subjects))
    width = 0.27

    ax1 = axes[0]
    ax1.bar(x - width, precs, width, label='Precision', color='#2196F3', alpha=0.85)
    ax1.bar(x,         recs,  width, label='Recall',    color='#4CAF50', alpha=0.85)
    b3 = ax1.bar(x + width, f1s, width, label='F1',    color='#FF9800', alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"sub{s}" for s in subjects], rotation=45, ha='right', fontsize=8)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel('Score', fontsize=10)
    ax1.set_title('Per-Subject Precision / Recall / F1', fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', linewidth=0.4, alpha=0.5)
    ax1.axhline(global_f1, color='#FF5722', linewidth=1.5, linestyle='--',
                label=f'Micro-F1={global_f1:.4f}')
    for bar in b3:
        h = bar.get_height()
        if h > 0.01:
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                     f'{h:.3f}', ha='center', va='bottom', fontsize=7)

    ax2 = axes[1]
    ax2.bar(x - width, tps,  width, label='TP', color='#4CAF50', alpha=0.85)
    ax2.bar(x,         fps_, width, label='FP', color='#F44336', alpha=0.85)
    ax2.bar(x + width, fns,  width, label='FN', color='#9C27B0', alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"sub{s}" for s in subjects], rotation=45, ha='right', fontsize=8)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title('Per-Subject TP / FP / FN', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[Summary] 汇总图 → {output_path}")


# ────────────────────────────────────────────────
# 主流程
# ────────────────────────────────────────────────
def run_all(
    ckpt_root: str = CKPT_ROOT,
    processed_root: str = PROCESSED_ROOT,
    data_root: str = DATA_ROOT,
    output_dir: str = OUTPUT_DIR,
    device: str = 'cpu',
    limit_videos: Optional[int] = None,
    subjects_filter: Optional[List[str]] = None,
    force_infer: bool = False,
    score_dir: Optional[str] = None,   # 直接指定缓存目录，有缓存时跳过模型加载
    ckpt_name: str = 'best_model.pth', # 每个被试目录下的权重文件名
    dataset: str = 'sammlv',           # 'sammlv' 或 'casme3lv'
    csv_path: Optional[str] = None,    # CSV 保存路径；None 时自动写到 output_dir_p/loso_results.csv
) -> Optional[dict]:
    """遍历所有被试，加载 {ckpt_name}，推理 + 缓存 + 可视化。

    当 score_dir 指定（或 ckpt_root 下缓存已全部就绪）时，跳过模型加载，
    直接从缓存做后处理 + 可视化。
    Args:
        force_infer: 若为 True，即使缓存存在也重新推理并覆盖缓存。
        score_dir:   显式指定包含 scores/ 子目录的输出目录；
                     为 None 时自动从 ckpt_root 推导。
        dataset:     数据集名称，'sammlv' 或 'casme3lv'，影响 GT 加载、帧扫描及推理路径。
    """
    # ── 确定输出目录（缓存 & 可视化图保存位置）──────────────────────────────
    if score_dir is not None:
        # 用户直接给出缓存目录，输出 PNG 也放在同一目录
        output_dir_p = Path(score_dir)
    else:
        # 从 ckpt_root 推导实验名，隔离不同实验的缓存
        ckpt_root_p = Path(ckpt_root)
        exp_name = _get_exp_name_from_ckpt_root(ckpt_root)
        output_dir_p = Path(output_dir) / exp_name
    output_dir_p.mkdir(parents=True, exist_ok=True)

    # ── 判断是否需要从 ckpt_root 读推理配置 ────────────────────────────────
    scores_root = output_dir_p / "scores"
    _all_cached = (
        not force_infer
        and scores_root.exists()
        and any(True for _ in scores_root.rglob("*.npz"))
    )
    if _all_cached:
        # 有缓存：直接用固定推理参数，不读 ckpt
        _fps        = FPS if dataset != 'casme3lv' else 30
        _window_sec = WINDOW_SEC
        _stride_sec = STRIDE_SEC
        _p          = P_THRESHOLD
        _max_dur    = MAX_DURATION_SEC
        _extend_ratio = EXTEND_RATIO
        print(f"[INFO] 检测到 scores 缓存目录，跳过模型加载，直接从缓存可视化")
        print(f"       缓存目录: {scores_root}")
    else:
        # 没有缓存：需要推理，读 checkpoint 配置
        if score_dir is not None:
            raise FileNotFoundError(
                f"--score_dir 指定的目录中没有 .npz 缓存: {scores_root}\n"
                "请先运行一次完整推理，或去掉 --score_dir 参数。"
            )
        ckpt_root_p = Path(ckpt_root)
        infer_cfg   = _read_infer_cfg(ckpt_root_p, ckpt_name=ckpt_name)
        _fps        = infer_cfg['fps']
        _window_sec = infer_cfg['window_sec']
        _stride_sec = infer_cfg['stride_sec']
        _p          = infer_cfg['p']
        _max_dur    = infer_cfg['max_duration_sec']
        _extend_ratio = infer_cfg['extend_ratio']

    print(f"数据集: {dataset}")
    print(f"输出目录: {output_dir_p.resolve()}")
    print(f"  ├─ scores/           ← 推理分数缓存 (.npz)")
    print(f"  ├─ subject_XXX/      ← 单视频可视化图 (.png)")
    print(f"  └─ loso_summary.png  ← 汇总 P/R/F1 图")
    print(f"推理参数（来自 checkpoint config）:")
    print(f"  fps={_fps}  window={_window_sec}s  stride={_stride_sec}s  "
          f"p={_p}  max_dur={_max_dur}s  extend_ratio={_extend_ratio}")
    print()

    # ── 全量 GT ──────────────────────────────────────────────────────────
    print("[Step 1/4] 加载全量 GT 区间...")
    if dataset == 'casme3lv':
        # casme3lv: 只有 micro GT，无单独的 macro/other 分类结构
        gt_micro_by_video = load_casme3lv_micro_gt_intervals(
            data_root=data_root, processed_root=processed_root,
        )
        # casme3lv 标注中没有宏表情，构造空的 gt_all_by_video（结构与 sammlv 对齐）
        gt_all_by_video: Dict[str, Dict] = {
            v: {'micro': itvs, 'macro': [], 'other': [], 'nolabel': []}
            for v, itvs in gt_micro_by_video.items()
        }
        # casme3lv 推理时使用 casme3lv_cropped_faces 子目录
        _cropped_subdir = 'casme3lv_cropped_faces'
        # casme3lv 后处理参数（适配 fps=30，微表情时长更长）
        _post_p             = CASME3LV_POST_P
        _post_extend_before = CASME3LV_POST_EXTEND_BEFORE
        _post_extend_after  = CASME3LV_POST_EXTEND_AFTER
        _post_max_dur_sec   = CASME3LV_POST_MAX_DUR_SEC
        _post_smooth_mult   = CASME3LV_POST_SMOOTH_MULT
    else:
        gt_micro_by_video = load_sammlv_micro_gt_intervals(
            data_root=data_root, processed_root=processed_root,
        )
        gt_all_by_video = load_sammlv_all_gt_intervals(
            data_root=data_root, processed_root=processed_root,
        )
        _cropped_subdir = 'sammlv_cropped_faces'
        # sammlv 后处理参数（适配 fps=200）
        _post_p             = POST_P
        _post_extend_before = POST_EXTEND_BEFORE
        _post_extend_after  = POST_EXTEND_AFTER
        _post_max_dur_sec   = POST_MAX_DUR_SEC
        _post_smooth_mult   = POST_SMOOTH_MULT

    global_k_p = compute_k_p_from_gt(gt_micro_by_video)
    print(f"  Global k_p = {global_k_p}  "
          f"(from {sum(len(v) for v in gt_micro_by_video.values())} GT intervals)")

    # ── 视频帧范围 ────────────────────────────────────────────────────────
    print("[Step 2/4] 扫描视频帧范围...")
    if dataset == 'casme3lv':
        video_ranges = scan_video_frame_ranges_from_cropped_casme3lv(processed_root=processed_root)
        # fallback：若裁剪帧目录不存在，直接从 npz 缓存重建帧范围
        if not video_ranges:
            from detection.sammlv_longvideo_infer import VideoFrameRange
            for npz_file in scores_root.glob("subject_*/*.npz"):
                vid = npz_file.stem
                if vid not in video_ranges:
                    try:
                        d = np.load(str(npz_file))
                        offset = int(d["frame_offset"])
                        n      = int(d["det_score"].shape[0])
                        video_ranges[vid] = VideoFrameRange(
                            first_frame=offset,
                            last_frame=offset + n - 1,
                        )
                    except Exception:
                        pass
            if video_ranges:
                print(f"  [fallback] 从 npz 缓存重建了 {len(video_ranges)} 个视频帧范围")
    else:
        video_ranges = scan_video_frame_ranges_from_cropped(processed_root=processed_root)
    print(f"  发现 {len(video_ranges)} 个视频目录")

    # ── 枚举被试 ─────────────────────────────────────────────────────────
    # 优先从缓存目录枚举（有缓存时不需要 ckpt_root）
    if _all_cached:
        subject_dirs_raw = sorted(
            d for d in scores_root.iterdir()
            if d.is_dir() and d.name.startswith('subject_')
        )
        # subject_dirs_raw 是 scores/subject_XXX 目录，拿到 subject 编号即可
        subject_ids = [
            d.name.replace('subject_', '')
            for d in subject_dirs_raw
        ]
        if dataset == 'sammlv':
            subject_ids = [s.zfill(3) for s in subject_ids]
    else:
        subject_dirs_raw = sorted(
            d for d in ckpt_root_p.iterdir()
            if d.is_dir() and d.name.startswith('subject_')
        )
        subject_ids = [
            d.name.replace('subject_', '')
            for d in subject_dirs_raw
        ]
        if dataset == 'sammlv':
            subject_ids = [s.zfill(3) for s in subject_ids]
    if subjects_filter:
        subject_ids = [s for s in subject_ids if any(f in s for f in subjects_filter)]

    print(f"[Step 3/4] 开始处理 {len(subject_ids)} 个被试...")

    subject_metrics: Dict[str, Dict] = {}

    for subject in subject_ids:
        ckpt_path = (
            ckpt_root_p / f"subject_{subject}" / ckpt_name
            if not _all_cached else None
        )
        if not _all_cached and (ckpt_path is None or not ckpt_path.exists()):
            print(f"  [SKIP] subject_{subject}: 找不到 {ckpt_name}")
            continue

        print(f"\n  Subject {subject} ...")

        # 只处理有微表情的视频
        # casme3lv: video_key = "spNO.1_a"，subject 部分是 video_key.split("_")[0]
        # sammlv:   video_name = "006_1"，subject 部分是 video_name.split("_")[0]
        gt_for_subj = {
            v: itvs
            for v, itvs in gt_micro_by_video.items()
            if v.split("_")[0] == subject and len(itvs) > 0
        }
        if not gt_for_subj:
            print(f"    [SKIP] 被试 {subject} 没有微表情视频")
            continue

        if limit_videos is not None:
            keys = sorted(gt_for_subj.keys())[:limit_videos]
            gt_for_subj = {k: gt_for_subj[k] for k in keys}

        print(f"    有微表情视频数: {len(gt_for_subj)}")

        # 判断是否需要加载模型（存在未缓存的视频，或 force_infer 时）
        needs_model = (not _all_cached) and (
            force_infer or any(
                not _score_cache_path(output_dir_p, subject, vn).exists()
                for vn in gt_for_subj
            )
        )

        model = None
        feature_extractor = None
        if needs_model:
            if ckpt_path is None or not ckpt_path.exists():
                print(f"    [ERR] 需要推理但找不到 checkpoint: {ckpt_path}")
                continue
            try:
                model = _load_model(str(ckpt_path), device=device, dataset=dataset)
            except Exception as e:
                print(f"    [ERR] 模型加载失败: {e}")
                continue
            from models.feature_extractor import FeatureExtractorWrapper
            face_model_path = "weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl"
            feature_extractor = FeatureExtractorWrapper(face_model_path, device=device)
        else:
            print(f"    所有视频分数已缓存，跳过模型加载")

        pred_by_video: Dict[str, List[Interval]] = {}
        cls_probs_by_video: Dict[str, tuple] = {}  # {video_name: (cls_probs, frame_offset)}

        for video_name in tqdm(sorted(gt_for_subj.keys()), desc=f"    sub{subject}", leave=False):
            if video_name not in video_ranges:
                print(f"    [WARN] video {video_name} 帧范围未找到，跳过")
                continue

            frame_range = video_ranges[video_name]
            cache_path = _score_cache_path(output_dir_p, subject, video_name)
            is_cached = cache_path.exists() and not force_infer

            try:
                per_frame_det, per_frame_cls, pred_global, frame_offset = _infer_one_video(
                    model=model,
                    subject=subject,
                    video_name=video_name,
                    frame_range=frame_range,
                    feature_extractor=feature_extractor,
                    k_p=global_k_p,
                    device=device,
                    output_dir=output_dir_p,
                    force_infer=force_infer,
                    fps=_fps,
                    window_sec=_window_sec,
                    stride_sec=_stride_sec,
                    p=_p,
                    max_duration_sec=_max_dur,
                    extend_ratio=_extend_ratio,
                    cropped_subdir=_cropped_subdir,
                    processed_root=processed_root,
                    post_p=_post_p,
                    post_extend_before=_post_extend_before,
                    post_extend_after=_post_extend_after,
                    post_max_duration_sec=_post_max_dur_sec,
                    post_smooth_mult=_post_smooth_mult,
                )
            except Exception as e:
                print(f"    [ERR] video {video_name} 推理失败: {e}")
                traceback.print_exc()
                continue

            if is_cached:
                tqdm.write(f"      [cache] {video_name}")
            else:
                tqdm.write(f"      [infer] {video_name}  → 已保存 {cache_path}")

            # 宏/微表情 GT
            micro_gt = gt_for_subj.get(video_name, [])
            all_info = gt_all_by_video.get(video_name, {})
            macro_gt = [
                Interval(onset=itv.onset, offset=itv.offset)
                for itv in all_info.get('macro', [])
            ]

            # 过滤：与宏表情有交叉但与微表情无交叉的预测区间
            pred_global = filter_macro_only_intervals(
                pred_intervals=pred_global,
                micro_gt=micro_gt,
                macro_gt=macro_gt,
            )

            pred_by_video[video_name] = pred_global
            # 保存 cls_probs 供情绪识别评估使用
            cls_probs_by_video[video_name] = (per_frame_cls, frame_offset)

            # 可视化
            vis_out = output_dir_p / f"subject_{subject}" / f"{video_name}.png"
            _visualize_video(
                video_name=video_name,
                per_frame_det=per_frame_det,
                per_frame_cls=per_frame_cls,
                frame_offset=frame_offset,
                pred_intervals=pred_global,
                micro_intervals=micro_gt,
                macro_intervals=macro_gt,
                subject=subject,
                output_path=vis_out,
                k_p=global_k_p,
            )

        # 该被试 spotting 指标（双指标）
        macro_gt_for_eval: Dict[str, List[Interval]] = {}
        for vn in gt_for_subj:
            info = gt_all_by_video.get(vn, {})
            macro_gt_for_eval[vn] = [
                Interval(onset=itv.onset, offset=itv.offset)
                for itv in info.get('macro', [])
            ]

        # 带情绪标签的 GT（micro + other 桶，other 对应 label_3class=3）
        gt_typed_for_subj = {
            vn: gt_all_by_video.get(vn, {}).get('micro', [])
                + gt_all_by_video.get(vn, {}).get('other', [])
            for vn in gt_for_subj
        }

        m_overlap = eval_with_overlap(
            pred_by_video=pred_by_video,
            gt_by_video=gt_for_subj,
            gt_typed_by_video=gt_typed_for_subj,
            cls_probs_by_video=cls_probs_by_video,
        )
        m_iou05 = eval_iou05(
            pred_by_video=pred_by_video,
            gt_by_video=gt_for_subj,
            macro_gt_by_video=macro_gt_for_eval,
            gt_typed_by_video=gt_typed_for_subj,
            cls_probs_by_video=cls_probs_by_video,
        )
        subject_metrics[subject] = {
            'overlap': m_overlap,
            'iou05':   m_iou05,
        }

        print(
            f"    Subject {subject}  "
            f"[overlap] F1={m_overlap['f1']:.4f} P={m_overlap['precision']:.4f} "
            f"R={m_overlap['recall']:.4f} TP={m_overlap['tp']} FP={m_overlap['fp']} FN={m_overlap['fn']}\n"
            f"           [iou05 ] F1={m_iou05['f1']:.4f} P={m_iou05['precision']:.4f} "
            f"R={m_iou05['recall']:.4f} TP={m_iou05['tp']} FP={m_iou05['fp']} FN={m_iou05['fn']} "
            f"FP_macro={m_iou05.get('fp_macro',0)}"
        )

        if model is not None:
            del model
            if device != 'cpu':
                torch.cuda.empty_cache()

    # ── 汇总 ─────────────────────────────────────────────────────────────
    print(f"\n[Step 4/4] 生成汇总图和指标文件...")
    if not subject_metrics:
        print("  没有有效的被试结果。")
        return None

    # 提取各被试 overlap 指标用于汇总图
    overlap_metrics = {s: v['overlap'] for s, v in subject_metrics.items()}
    _visualize_summary(
        subject_metrics=overlap_metrics,
        output_path=output_dir_p / "loso_summary.png",
    )

    def _agg(key: str):
        ms = [subject_metrics[s][key] for s in subject_metrics]
        total_tp = sum(m.get('tp', 0) for m in ms)
        total_fp = sum(m.get('fp', 0) for m in ms)
        total_fn = sum(m.get('fn', 0) for m in ms)
        g_p  = total_tp / max(total_tp + total_fp, 1)
        g_r  = total_tp / max(total_tp + total_fn, 1)
        g_f1 = 2 * g_p * g_r / max(g_p + g_r, 1e-12)
        macro_f1 = float(np.mean([m.get('f1', 0) for m in ms]))
        return total_tp, total_fp, total_fn, g_p, g_r, g_f1, macro_f1

    tp_ov, fp_ov, fn_ov, gp_ov, gr_ov, gf1_ov, mf1_ov = _agg('overlap')
    tp_05, fp_05, fn_05, gp_05, gr_05, gf1_05, mf1_05 = _agg('iou05')

    # ── 保存各被试明细 + 全局汇总到 JSON ─────────────────────────────────
    # 情绪识别：从各被试指标里汇总全局 emotion_pairs，重新计算一次全局情绪 F1
    # （因为 per-subject 的 macro 平均不等于全局样本级的计算）
    all_ov_emotion = sum([v['overlap'].get('emotion_n', 0) for v in subject_metrics.values()])
    all_05_emotion = sum([v['iou05'].get('emotion_n', 0) for v in subject_metrics.values()])

    # 简单用加权平均计算全局 emotion_f1（按样本数加权）
    def _global_emotion_f1(key):
        total_n = sum(v[key].get('emotion_n', 0) for v in subject_metrics.values())
        if total_n == 0:
            return 0.0, 0.0, 0
        wacc = sum(v[key].get('emotion_acc', 0) * v[key].get('emotion_n', 0)
                   for v in subject_metrics.values()) / total_n
        wf1  = sum(v[key].get('emotion_f1', 0) * v[key].get('emotion_n', 0)
                   for v in subject_metrics.values()) / total_n
        return round(wacc, 4), round(wf1, 4), total_n

    ov_e_acc, ov_e_f1, ov_e_n = _global_emotion_f1('overlap')
    i5_e_acc, i5_e_f1, i5_e_n = _global_emotion_f1('iou05')

    import json
    results_payload = {
        'post_params': {
            'p': POST_P, 'extend_before': POST_EXTEND_BEFORE,
            'extend_after': POST_EXTEND_AFTER, 'max_dur_sec': POST_MAX_DUR_SEC,
            'smooth_mult': POST_SMOOTH_MULT,
        },
        'global_overlap': {
            'micro_f1':        round(gf1_ov, 6),
            'micro_precision': round(gp_ov, 6),
            'micro_recall':    round(gr_ov, 6),
            'macro_f1':        round(mf1_ov, 6),
            'total_tp': tp_ov, 'total_fp': fp_ov, 'total_fn': fn_ov,
            'emotion_acc': ov_e_acc, 'emotion_f1': ov_e_f1, 'emotion_n': ov_e_n,
        },
        'global_iou05': {
            'micro_f1':        round(gf1_05, 6),
            'micro_precision': round(gp_05, 6),
            'micro_recall':    round(gr_05, 6),
            'macro_f1':        round(mf1_05, 6),
            'total_tp': tp_05, 'total_fp': fp_05, 'total_fn': fn_05,
            'emotion_acc': i5_e_acc, 'emotion_f1': i5_e_f1, 'emotion_n': i5_e_n,
        },
        'per_subject': {
            subj: {
                'overlap': {
                    'f1': round(v['overlap'].get('f1', 0), 6),
                    'precision': round(v['overlap'].get('precision', 0), 6),
                    'recall': round(v['overlap'].get('recall', 0), 6),
                    'tp': int(v['overlap'].get('tp', 0)),
                    'fp': int(v['overlap'].get('fp', 0)),
                    'fn': int(v['overlap'].get('fn', 0)),
                    'mean_iou': round(v['overlap'].get('mean_iou', 0), 4),
                },
                'iou05': {
                    'f1': round(v['iou05'].get('f1', 0), 6),
                    'precision': round(v['iou05'].get('precision', 0), 6),
                    'recall': round(v['iou05'].get('recall', 0), 6),
                    'tp': int(v['iou05'].get('tp', 0)),
                    'fp': int(v['iou05'].get('fp', 0)),
                    'fn': int(v['iou05'].get('fn', 0)),
                    'fp_macro': int(v['iou05'].get('fp_macro', 0)),
                    'mean_iou': round(v['iou05'].get('mean_iou', 0), 4),
                },
            }
            for subj, v in sorted(subject_metrics.items())
        },
    }
    metrics_path = output_dir_p / 'spotting_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(results_payload, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  [overlap] Micro-F1={gf1_ov:.4f}  P={gp_ov:.4f}  R={gr_ov:.4f}")
    print(f"            TP={tp_ov}  FP={fp_ov}  FN={fn_ov}")
    print(f"            情绪识别: acc={ov_e_acc:.4f}  F1={ov_e_f1:.4f}  n={ov_e_n}")
    print(f"  [iou05 ] Micro-F1={gf1_05:.4f}  P={gp_05:.4f}  R={gr_05:.4f}")
    print(f"            TP={tp_05}  FP={fp_05}  FN={fn_05}")
    print(f"            情绪识别: acc={i5_e_acc:.4f}  F1={i5_e_f1:.4f}  n={i5_e_n}")
    print(f"{'='*60}")
    print(f"  指标文件 → {metrics_path}")
    print(f"  输出目录 → {output_dir_p.resolve()}")

    # ── 保存 / 追加 CSV ───────────────────────────────────────────────────
    _csv_path = Path(csv_path) if csv_path else output_dir_p / "loso_results.csv"
    # score_dir 模式下 ckpt_root 没有意义，用实际输出目录名作为实验标识
    _csv_ckpt_root = score_dir if score_dir is not None else ckpt_root
    _write_loso_csv_row(
        csv_path=_csv_path,
        ckpt_root=_csv_ckpt_root,
        dataset=dataset,
        ckpt_name=ckpt_name,
        post_params=results_payload["post_params"],
        gf1_ov=gf1_ov, gp_ov=gp_ov, gr_ov=gr_ov,
        tp_ov=tp_ov,   fp_ov=fp_ov,  fn_ov=fn_ov,
        mf1_ov=mf1_ov,
        ov_e_acc=ov_e_acc, ov_e_f1=ov_e_f1, ov_e_n=ov_e_n,
        gf1_05=gf1_05, gp_05=gp_05, gr_05=gr_05,
        tp_05=tp_05,   fp_05=fp_05,  fn_05=fn_05,
        mf1_05=mf1_05,
        i5_e_acc=i5_e_acc, i5_e_f1=i5_e_f1, i5_e_n=i5_e_n,
        subject_metrics=subject_metrics,
    )
    print(f"  CSV 结果已追加 → {_csv_path}")

    return results_payload


# ────────────────────────────────────────────────
# CLI 入口
# ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Spotting 可视化评估（支持 sammlv / casme3lv，有缓存时跳过模型加载）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--ckpt_root',       default=CKPT_ROOT,       help='checkpoints 根目录（有 score_dir 时可不传）')
    parser.add_argument('--score_dir',       default=None,
                        help='直接指定包含 scores/ 的输出目录，有缓存时跳过模型加载')
    parser.add_argument('--processed_root',  default=PROCESSED_ROOT,  help='预处理数据根目录')
    parser.add_argument('--data_root',       default=DATA_ROOT,       help='原始数据根目录')
    parser.add_argument('--output_dir',      default=OUTPUT_DIR,      help='可视化和缓存输出目录（score_dir 为 None 时才用）')
    parser.add_argument('--device',          default='cpu',           help='推理设备（cpu / cuda）')
    parser.add_argument('--dataset',         default='sammlv',        choices=['sammlv', 'casme3lv'],
                        help='数据集名称，影响 GT 加载和推理帧目录')
    parser.add_argument('--ckpt_name',       default='best_model.pth',
                        help='每个被试目录下使用的权重文件名（如 epoch_5.pth）')
    parser.add_argument('--limit_videos',    type=int, default=None,  help='每个被试最多处理的视频数（调试用）')
    parser.add_argument('--subjects', nargs='+', default=None,
                        help='只处理指定被试，例如 --subjects 006 007')
    parser.add_argument('--force_infer', action='store_true',
                        help='强制重新推理（即使缓存存在也覆盖）')
    parser.add_argument('--csv_path', default=None,
                        help='CSV 结果保存路径；不指定时自动写到 output_dir/<exp>/loso_results.csv')
    args = parser.parse_args()

    run_all(
        ckpt_root=args.ckpt_root,
        processed_root=args.processed_root,
        data_root=args.data_root,
        output_dir=args.output_dir,
        device=args.device,
        limit_videos=args.limit_videos,
        subjects_filter=args.subjects,
        force_infer=args.force_infer,
        score_dir=args.score_dir,
        dataset=args.dataset,
        ckpt_name=args.ckpt_name,
        csv_path=args.csv_path,
    )


if __name__ == '__main__':
    main()
