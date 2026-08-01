"""detection/sammlv_spotting_pipeline.py

把长视频滑窗推理 + ME-TST spotting 后处理 + IoU 评估串起来。

该模块本身不关心“模型怎么训练”，只负责：
1) 读取 SAMM-LV GT 区间（过滤 Macro/Other/NoLabel）
2) 扫描每个视频帧范围
3) 调用滑窗推理得到 per-frame score
4) ME-TST 后处理得到 pred 区间
5) IoU=0.5 统计 TP/FP/FN/Precision/Recall/F1/mAP

LOSO 接入点：
- 在 detection/train_sammlv.py 的 train_one_subject() 训练完成后，加载 best_model.pth，
  调用 run_spotting_eval_for_subject(test_subject, ...) 得到该 fold 的 spotting 指标。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from detection.multiscale_detector import MultiScaleTemporalDetector
from detection.sammlv_gt import load_sammlv_micro_gt_intervals
from detection.sammlv_longvideo_infer import (
    infer_video_sliding_window_scores,
    scan_video_frame_ranges_from_cropped,
)
from detection.spotting_eval import (
    Interval,
    compute_k_p_from_gt,
    eval_with_overlap,
    spotting_postprocess_v2,
)


def _load_best_model(model: MultiScaleTemporalDetector, ckpt_path: str, device: str) -> MultiScaleTemporalDetector:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def compute_global_k_p(
    data_root: str = "datasets",
    processed_root: str = "data/processed",
) -> int:
    """用全量 GT（所有 subject）计算全局 k_p，严格对齐 ME-TST 的 cal_k_p。

    ME-TST 在 LOSO 循环开始前一次性算出全局 k_p，整个 LOSO 共用同一个值。
    调用方（train_detection.py）应在 LOSO 循环外预先调用此函数，
    然后把 k_p 通过参数传给每个 fold 的 run_spotting_eval_for_subject。
    """
    gt_by_video_all = load_sammlv_micro_gt_intervals(data_root=data_root, processed_root=processed_root)
    k_p = compute_k_p_from_gt(gt_by_video_all)
    print(f"[Spotting] Global k_p = {k_p}  (computed from all {sum(len(v) for v in gt_by_video_all.values())} GT intervals)")
    return k_p


def run_spotting_eval_for_subject(
    test_subject: str,
    ckpt_path: str,
    processed_root: str = "data/processed",
    data_root: str = "datasets",
    fps: int = 200,
    window_sec: float = 0.4,
    stride_sec: float = 0.2,
    p: float = 0.55,
    device: str = "cuda",
    limit_videos: Optional[int] = None,
    k_p: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """对单个 test_subject 做长视频 spotting 评估。

    Args:
        k_p: 全局 k_p（严格对齐 ME-TST：LOSO 循环外预先计算，所有 fold 共用）。
             若为 None，则退回到只用当前 test subject 的 GT 计算（旧行为，不推荐）。
        verbose: 是否打印详细的预测区间和GT区间对比
    """

    # 1) GT（全量，用于 k_p 计算）
    gt_by_video_all = load_sammlv_micro_gt_intervals(data_root=data_root, processed_root=processed_root)

    # 2) video frame ranges
    video_ranges = scan_video_frame_ranges_from_cropped(processed_root=processed_root)

    # 3) 只评估该 subject 的视频：从 video_name 的前缀拿 subject（006_1 -> 006）
    gt_by_video = {v: itvs for v, itvs in gt_by_video_all.items() if v.split("_")[0] == str(test_subject).zfill(3)}

    if limit_videos is not None:
        keys = sorted(gt_by_video.keys())[:limit_videos]
        gt_by_video = {k: gt_by_video[k] for k in keys}

    # 4) k_p：严格对齐 ME-TST——用全量 GT 全局计算，LOSO 各 fold 共用同一个值
    if k_p is None:
        # 兼容旧调用：退回到只用 test subject 的 GT（不推荐，与 ME-TST 不一致）
        k_p = compute_k_p_from_gt(gt_by_video)
        print(f"[Spotting][WARN] k_p computed from test-subject-only GT: {k_p}  "
              f"(pass k_p=compute_global_k_p(...) for strict ME-TST alignment)")

    # 5) model
    # 注意：必须用训练时相同的 guided_net_config，否则加载 ckpt 会 size mismatch
    # 这里直接从 ckpt 里读取保存的 config（如果存在），否则回退到 configs/sammlv_detection.yaml
    import yaml

    ckpt_obj = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    saved_cfg = ckpt_obj.get('config', None)
    if saved_cfg is None:
        with open('configs/sammlv_detection.yaml', 'r') as f:
            saved_cfg = yaml.safe_load(f)

    neutral_in_classification = saved_cfg.get('training', {}).get('neutral_in_classification', False)
    base_classes = saved_cfg.get('model', {}).get('num_classes', 4)  # LV 数据集基础 4 类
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
            'ablation': saved_cfg['model'].get('ablation', {}),  # 传递 ablation 配置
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

    pred_by_video: Dict[str, List[Interval]] = {}

    for video_name in sorted(gt_by_video.keys()):
        if video_name not in video_ranges:
            continue

        frame_range = video_ranges[video_name]
        per_frame, _ = infer_video_sliding_window_scores(
            model=model,
            subject=str(test_subject).zfill(3),
            video_name=video_name,
            frame_range=frame_range,
            processed_root=processed_root,
            fps=fps,
            window_sec=window_sec,
            stride_sec=stride_sec,
            batch_size=12,
            device=device,
            feature_extractor=feature_extractor,  # 复用已加载的 feature extractor
            return_cls=False,  # pipeline 只需要检测得分
        )

        # per_frame 下标从 0 开始，对应全局帧 first_1b-1
        # spotting_postprocess_v2 返回的 onset/offset 是局部下标，需要加回偏移转为全局坐标
        frame_offset = frame_range.first_frame - 1  # 全局 0-based 起始帧
        pred_intervals_local = spotting_postprocess_v2(
            per_frame, k_p=k_p, p=p, max_duration_sec=1.0, fps=fps, extend_ratio=0.5
        )
        pred_intervals = [
            Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
            for itv in pred_intervals_local
        ]
        pred_by_video[video_name] = pred_intervals

    metrics = eval_with_overlap(pred_by_video=pred_by_video, gt_by_video=gt_by_video)
    metrics["k_p"] = float(k_p)
    metrics["num_videos"] = float(len(gt_by_video))
    metrics["num_gt"] = float(sum(len(v) for v in gt_by_video.values()))
    
    # Verbose: 打印详细的区间对比
    if verbose:
        print(f"\n{'='*80}")
        print(f"【详细区间对比】 Subject={test_subject}")
        print(f"{'='*80}")
        for video_name in sorted(gt_by_video.keys()):
            gt_intervals = gt_by_video[video_name]
            pred_intervals = pred_by_video.get(video_name, [])
            
            print(f"\n[{video_name}]  GT={len(gt_intervals)}  Pred={len(pred_intervals)}")
            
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
