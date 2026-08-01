"""detection/casme3lv_spotting_pipeline.py

CASME3-LV 长视频滑窗推理 + ME-TST spotting 后处理 + IoU 评估。

与 sammlv_spotting_pipeline.py 结构完全对称，差异：
  - GT 来自 load_casme3lv_micro_gt_intervals（直接读 xls，不经 Processor）
  - 视频帧扫描：casme3lv_cropped_faces/{video_key}/{frame_idx}.jpg
  - subject 过滤：video_key = "{subject}_{video_id}"，如 "spNO.1_a"
  - 默认 fps=30，window_sec=1.0，stride_sec=0.5
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from detection.multiscale_detector import MultiScaleTemporalDetector
from detection.casme3lv_gt import load_casme3lv_micro_gt_intervals
from detection.sammlv_longvideo_infer import (
    VideoFrameRange,
    infer_video_sliding_window_scores,
)
from detection.spotting_eval import (
    Interval,
    compute_k_p_from_gt,
    eval_with_overlap,
    spotting_postprocess_v2,
)


def _load_best_model(
    model: MultiScaleTemporalDetector, ckpt_path: str, device: str
) -> MultiScaleTemporalDetector:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def scan_video_frame_ranges_from_cropped_casme3lv(
    processed_root: str = "data/processed",
) -> Dict[str, VideoFrameRange]:
    """扫描 casme3lv_cropped_faces/ 目录，返回每个视频的帧范围。

    帧文件名格式：{frame_idx}.jpg（纯数字，来自 CASME3 color 目录）
    video_key 格式："{subject}_{video_id}"，例如 "spNO.1_a"
    """
    cropped_root = Path(processed_root) / 'casme3lv_cropped_faces'
    ranges: Dict[str, VideoFrameRange] = {}

    if not cropped_root.exists():
        return ranges

    for video_dir in sorted(cropped_root.iterdir()):
        if not video_dir.is_dir():
            continue
        video_key = video_dir.name  # e.g. spNO.1_a

        frame_indices = []
        for f in video_dir.glob('*.jpg'):
            try:
                frame_indices.append(int(f.stem))
            except ValueError:
                continue

        if frame_indices:
            ranges[video_key] = VideoFrameRange(
                first_frame=min(frame_indices),
                last_frame=max(frame_indices),
            )

    return ranges


def compute_global_k_p(
    data_root: str = "datasets",
    processed_root: str = "data/processed",
) -> int:
    """用全量 GT（所有 subject）计算全局 k_p，严格对齐 ME-TST 的 cal_k_p。"""
    gt_by_video_all = load_casme3lv_micro_gt_intervals(
        data_root=data_root, processed_root=processed_root
    )
    k_p = compute_k_p_from_gt(gt_by_video_all)
    total_gt = sum(len(v) for v in gt_by_video_all.values())
    print(f"[Spotting CASME3-LV] Global k_p = {k_p}  (computed from all {total_gt} GT intervals)")
    return k_p


def run_spotting_eval_for_subject(
    test_subject: str,
    ckpt_path: str,
    processed_root: str = "data/processed",
    data_root: str = "datasets",
    fps: int = 30,
    window_sec: float = 1.0,
    stride_sec: float = 0.5,
    p: float = 0.55,
    device: str = "cuda",
    limit_videos: Optional[int] = None,
    k_p: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """对单个 test_subject 做 CASME3-LV 长视频 spotting 评估。

    Args:
        test_subject: 被试 ID，格式为 "spNO.1"
        k_p: 全局 k_p（严格对齐 ME-TST）。为 None 时退回 per-subject 计算（不推荐）。
        verbose: 是否打印详细的预测区间和GT区间对比
    """

    # 1) 全量 GT
    gt_by_video_all = load_casme3lv_micro_gt_intervals(
        data_root=data_root, processed_root=processed_root
    )

    # 2) 视频帧范围（从 casme3lv_cropped_faces 扫描）
    video_ranges = scan_video_frame_ranges_from_cropped_casme3lv(processed_root=processed_root)

    # 3) 只评估该 subject 的视频
    #    video_key = "spNO.1_a"，subject 部分是 video_key.split("_")[0]
    #    但 spNO.1 含点，split("_") 会切成 ["spNO.1", "a"]，所以取第一段是正确的
    gt_by_video = {
        v: itvs for v, itvs in gt_by_video_all.items()
        if v.split("_")[0] == str(test_subject)
    }

    if limit_videos is not None:
        keys = sorted(gt_by_video.keys())[:limit_videos]
        gt_by_video = {k: gt_by_video[k] for k in keys}

    # 4) k_p
    if k_p is None:
        k_p = compute_k_p_from_gt(gt_by_video)
        print(f"[Spotting CASME3-LV][WARN] k_p from test-subject GT only: {k_p}  "
              f"(pass k_p=compute_global_k_p(...) for strict ME-TST alignment)")

    # 5) 加载模型（从 ckpt 内嵌 config 读超参）
    import yaml
    ckpt_obj = torch.load(ckpt_path, map_location='cpu')
    saved_cfg = ckpt_obj.get('config', None)
    if saved_cfg is None:
        with open('configs/casme3lv_detection.yaml', 'r') as f:
            saved_cfg = yaml.safe_load(f)

    neutral_in_classification = saved_cfg.get('training', {}).get('neutral_in_classification', False)
    base_classes = saved_cfg.get('model', {}).get('num_classes', 4)  # LV 数据集基础 4 类
    num_classes = base_classes + 1 if neutral_in_classification else base_classes

    model = MultiScaleTemporalDetector(
        num_classes=num_classes,
        guided_net_config={
            'num_classes':          num_classes,
            'stage_channels':       saved_cfg['model']['stage_channels'],
            'stage_blocks':         saved_cfg['model']['stage_blocks'],
            'guidance_layers':      saved_cfg['model']['guidance_layers'],
            'num_heads':            saved_cfg['model']['num_heads'],
            'transformer_dropout':  saved_cfg['model']['transformer_dropout'],
            'sr_ratios':            saved_cfg['model']['sr_ratios'],
            'cnn_dropout':          saved_cfg['model']['cnn_dropout'],
            'classifier_dropout':   saved_cfg['model']['classifier_dropout'],
        },
        scales=saved_cfg['model'].get('scales', [0.025, 0.1, 0.2, 0.4]),
        share_weights=saved_cfg['model'].get('share_weights', True),
        fusion_type=saved_cfg['model'].get('fusion_type', 'attention'),
        use_dual_task=saved_cfg['model'].get('use_dual_task', True),
    )
    model = _load_best_model(model, ckpt_path=ckpt_path, device=device)

    # 创建人脸特征提取器（所有视频复用，避免重复加载）
    from models.feature_extractor import FeatureExtractorWrapper
    face_model_path = "weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl"
    feature_extractor = FeatureExtractorWrapper(face_model_path, device=device)

    # 6) 滑窗推理 + 后处理
    pred_by_video: Dict[str, List[Interval]] = {}

    for video_key in sorted(gt_by_video.keys()):
        if video_key not in video_ranges:
            print(f"  [WARN] 帧范围未找到: {video_key}，跳过")
            continue

        frame_range = video_ranges[video_key]
        per_frame = infer_video_sliding_window_scores(
            model=model,
            subject=test_subject,
            video_name=video_key,
            frame_range=frame_range,
            processed_root=processed_root,
            fps=fps,
            window_sec=window_sec,
            stride_sec=stride_sec,
            batch_size=12,
            device=device,
            feature_extractor=feature_extractor,  # 复用已加载的 feature extractor
            cropped_subdir="casme3lv_cropped_faces",
        )

        # per_frame 下标从 0 开始，对应全局帧 first_1b-1
        # spotting_postprocess_v2 返回的 onset/offset 是局部下标，需要加回偏移转为全局坐标
        frame_offset = frame_range.first_frame - 1  # 全局 0-based 起始帧
        pred_intervals_local = spotting_postprocess_v2(
            per_frame, k_p=k_p, p=p, max_duration_sec=3.0, fps=fps, extend_ratio=0.5
        )
        pred_intervals = [
            Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
            for itv in pred_intervals_local
        ]
        pred_by_video[video_key] = pred_intervals

    metrics = eval_with_overlap(
        pred_by_video=pred_by_video,
        gt_by_video=gt_by_video,
    )
    metrics["k_p"]         = float(k_p)
    metrics["num_videos"]  = float(len(gt_by_video))
    metrics["num_gt"]      = float(sum(len(v) for v in gt_by_video.values()))
    
    # Verbose: 打印详细的区间对比
    if verbose:
        print(f"\n{'='*80}")
        print(f"【详细区间对比】 Subject={test_subject}")
        print(f"{'='*80}")
        for video_key in sorted(gt_by_video.keys()):
            gt_intervals = gt_by_video[video_key]
            pred_intervals = pred_by_video.get(video_key, [])
            
            print(f"\n[{video_key}]  GT={len(gt_intervals)}  Pred={len(pred_intervals)}")
            
            if gt_intervals:
                print(f"  GT区间:   {', '.join([f'[{itv.onset:>4d}, {itv.offset:>4d}]' for itv in gt_intervals])}")
            else:
                print(f"  GT区间:   (无)")
                
            if pred_intervals:
                print(f"  Pred区间: {', '.join([f'[{itv.onset:>4d}, {itv.offset:>4d}]' for itv in pred_intervals])}")
            else:
                print(f"  Pred区间: (无)")
        
        print(f"\n{'='*80}\n")
    return metrics
