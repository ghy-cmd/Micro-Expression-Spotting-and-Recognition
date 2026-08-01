"""detection/visualize_tp_samples.py

从 SAMM-LV 推理缓存（npz 格式）中找到 **IoU>=0.5 且情绪分类正确** 的 TP 样本，
并为每个样本绘制局部帧范围的详细可视化图。

两种使用方式：
  ① 直接复用已有缓存（推荐，无需重新推理）：
    python detection/visualize_tp_samples.py \\
        --cache_dir results/visualize_spotting/casme3lv_full_on_sammlv/scores/subject_all \\
        --output    results/tp_sample_vis \\
        --n_samples 2

  ② 通过 ckpt 重新推理：
    python detection/visualize_tp_samples.py \\
        --ckpt checkpoints/.../epoch_5.pth \\
        --output results/tp_sample_vis \\
        --n_samples 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import yaml

_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from detection.sammlv_gt import load_sammlv_micro_gt_intervals
from detection.sammlv_gt_all import load_sammlv_all_gt_intervals, TypedInterval
from detection.spotting_eval import (
    Interval, compute_k_p_from_gt,
    filter_macro_only_intervals,
    SAMMLV_EMOTION_TO_CLS, CLS_IDX_NAMES,
    _iou,
)
from detection.visualize_spotting_results import (
    POST_P, POST_EXTEND_BEFORE, POST_EXTEND_AFTER,
    POST_MAX_DUR_SEC, POST_SMOOTH_MULT,
    FPS, PROCESSED_ROOT, DATA_ROOT,
    CLS_LABEL_NAMES, COLOR_MICRO, COLOR_MACRO, COLOR_PRED,
    _postprocess_v3, _smooth,
)
from detection.spotting_eval import moilanen_threshold


# ── 工具：从缓存 npz 读取推理结果 ─────────────────────────────────────────────
def _load_cache(cache_dir: Path, video_name: str):
    """
    读取 {cache_dir}/{video_name}.npz，返回
    (per_frame_det, per_frame_cls, frame_offset) 或 None（不存在时）。
    """
    npz_path = cache_dir / f"{video_name}.npz"
    if not npz_path.exists():
        return None
    d = np.load(str(npz_path))
    det          = d["det_score"].astype(np.float32)
    cls_probs    = d["cls_probs"].astype(np.float32) if "cls_probs" in d else None
    frame_offset = int(d["frame_offset"])
    return det, cls_probs, frame_offset


# ── 工具：计算情绪预测类别 ────────────────────────────────────────────────────
def _pred_emotion_cls(
    pred_itv: Interval,
    cls_probs: np.ndarray,
    frame_offset: int,
) -> int:
    """返回预测区间内 cls_probs 中概率最高的非 neutral 类的 idx。"""
    n_frames = cls_probs.shape[0]
    n_emo    = cls_probs.shape[1] - 1   # 去掉 neutral
    local_s  = max(0, pred_itv.onset  - frame_offset)
    local_e  = min(n_frames - 1, pred_itv.offset - frame_offset)
    seg = cls_probs[local_s : local_e + 1, :n_emo]   # (T, n_emo)
    return int(seg.max(axis=0).argmax())


# ── 核心可视化：局部帧范围 ────────────────────────────────────────────────────
def _visualize_tp_sample(
    sample_idx: int,
    video_name: str,
    pred_itv: Interval,
    gt_itv: Interval,
    iou_val: float,
    gt_emotion: str,
    pred_cls: int,
    per_frame_det: np.ndarray,
    per_frame_cls: np.ndarray,
    frame_offset: int,
    all_pred_itvs: List[Interval],
    all_micro_gt: List[Interval],
    all_macro_gt: List[Interval],
    k_p: int,
    output_path: Path,
    fps: int = 200,
    context_sec: float = 2.0,
) -> None:
    """以 GT 区间为中心，截取 ±context_sec 的帧范围，绘制局部可视化。"""
    context_frames = int(context_sec * fps)
    win_start = max(frame_offset, gt_itv.onset  - context_frames)
    win_end   = min(frame_offset + len(per_frame_det) - 1, gt_itv.offset + context_frames)

    ls = win_start - frame_offset
    le = win_end   - frame_offset
    x  = np.arange(win_start, win_end + 1)

    det_local = per_frame_det[ls : le + 1]
    cls_local = per_frame_cls[ls : le + 1] if per_frame_cls is not None else None

    has_cls       = (cls_local is not None and cls_local.ndim == 2 and cls_local.max() > 1e-6)
    num_rows      = 3 if has_cls else 2
    height_ratios = [2.5, 2.0, 1] if has_cls else [2.5, 1]
    fig, axes = plt.subplots(
        num_rows, 1, figsize=(16, sum(height_ratios) * 1.4),
        gridspec_kw={"height_ratios": height_ratios},
    )
    fig.patch.set_facecolor("#FFFFFF")

    pred_cls_name = CLS_IDX_NAMES[pred_cls] if pred_cls < len(CLS_IDX_NAMES) else f"cls{pred_cls}"
    gt_cls        = SAMMLV_EMOTION_TO_CLS.get(gt_emotion, -1)
    gt_cls_name   = CLS_IDX_NAMES[gt_cls] if 0 <= gt_cls < len(CLS_IDX_NAMES) else gt_emotion

    fig.suptitle(
        f"Sample #{sample_idx + 1}  ·  Video: {video_name}\n"
        f"GT interval [{gt_itv.onset}–{gt_itv.offset}]  "
        f"Pred interval [{pred_itv.onset}–{pred_itv.offset}]  "
        f"IoU = {iou_val:.3f}\n"
        f"GT emotion: {gt_emotion} ({gt_cls_name})    "
        f"Pred emotion: {pred_cls_name}  ✓ CORRECT",
        fontsize=11, fontweight="bold", y=0.99,
    )

    # ── 上图：检测分数 ──────────────────────────────────────────────────────
    ax1 = axes[0]
    _raw = det_local.astype(np.float32)
    _sm  = _smooth(_raw, k_p * 2 * POST_SMOOTH_MULT) if POST_SMOOTH_MULT > 0 else _raw
    _thr = moilanen_threshold(per_frame_det.astype(np.float32), p=POST_P)  # 全局阈值

    ax1.plot(x, _raw, color="#AAAAAA", linewidth=0.6, label="Raw score", alpha=0.7, zorder=3)
    ax1.plot(x, _sm,  color="#1565C0", linewidth=1.2, label="Smoothed score", zorder=4)
    ax1.axhline(_thr, color="#FF5722", linewidth=1.0, linestyle="--",
                alpha=0.9, label=f"Threshold={_thr:.3f}", zorder=5)

    _all_v = np.concatenate([_raw, _sm])
    _pad   = (float(_all_v.max()) - float(_all_v.min())) * 0.10 + 1e-4
    _ymin  = float(_all_v.min()) - _pad
    _ymax  = float(_all_v.max()) + _pad * 2

    # 背景高亮
    for itv in all_macro_gt:
        if itv.onset <= win_end and itv.offset >= win_start:
            ax1.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                        alpha=0.10, color=COLOR_MACRO, zorder=1)
    for itv in all_micro_gt:
        if itv.onset <= win_end and itv.offset >= win_start:
            clr   = "#E05C5C" if (itv.onset == gt_itv.onset and itv.offset == gt_itv.offset) else COLOR_MICRO
            alpha = 0.40 if clr == "#E05C5C" else 0.20
            ax1.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                        alpha=alpha, color=clr, zorder=2)
    for itv in all_pred_itvs:
        if itv.onset <= win_end and itv.offset >= win_start:
            clr   = "#E05C5C" if (itv.onset == pred_itv.onset and itv.offset == pred_itv.offset) else COLOR_PRED
            alpha = 0.45 if clr == "#E05C5C" else 0.20
            ax1.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                        alpha=alpha, color=clr, zorder=3)

    # GT/Pred 区间边界竖线 + 标注
    for onset, offset, lbl, clr in [
        (gt_itv.onset,   gt_itv.offset,   "GT",   "#2E7D32"),
        (pred_itv.onset, pred_itv.offset, "Pred", "#C62828"),
    ]:
        ax1.axvline(onset,  color=clr, linewidth=1.5, linestyle="--", alpha=0.9)
        ax1.axvline(offset, color=clr, linewidth=1.5, linestyle="--", alpha=0.9)
        ax1.text(onset,  _ymax * 0.97, f"{lbl} on",  ha="left",  va="top", fontsize=9, color=clr)
        ax1.text(offset, _ymax * 0.97, f"{lbl} off", ha="right", va="top", fontsize=9, color=clr)

    ax1.set_xlim(win_start, win_end)
    ax1.set_ylim(_ymin, _ymax)
    ax1.set_ylabel("Det Score", fontsize=11)
    ax1.tick_params(labelsize=8)
    ax1.grid(True, linewidth=0.3, alpha=0.5)
    ax1.set_xticklabels([])

    patch_gt_tp   = mpatches.Patch(color="#E05C5C",  alpha=0.7, label="GT (this TP)")
    patch_gt      = mpatches.Patch(color=COLOR_MICRO, alpha=0.5, label="Other Micro GT")
    patch_macro   = mpatches.Patch(color=COLOR_MACRO, alpha=0.5, label="Macro GT")
    patch_pred_tp = mpatches.Patch(color="#E05C5C",  alpha=0.6, label="Pred (this TP)")
    patch_pred    = mpatches.Patch(color=COLOR_PRED,  alpha=0.5, label="Other Pred")
    ax1.legend(handles=[patch_gt_tp, patch_gt, patch_macro, patch_pred_tp, patch_pred],
               loc="upper left", fontsize=9, framealpha=0.85, ncol=5)

    # ── 中图：分类概率（若有）────────────────────────────────────────────────
    if has_cls:
        ax2 = axes[1]
        cmap = plt.get_cmap("tab10")
        num_cls = cls_local.shape[1]
        for c in range(num_cls):
            lbl = CLS_LABEL_NAMES[c] if c < len(CLS_LABEL_NAMES) else f"cls{c}"
            lw  = 2.0 if (c == pred_cls or c == 4) else 0.8
            ax2.plot(x, cls_local[:, c], linewidth=lw, color=cmap(c),
                     label=lbl, alpha=0.9 if c == pred_cls else 0.6)
        for itv in all_micro_gt:
            if itv.onset <= win_end and itv.offset >= win_start:
                clr = "#E05C5C" if (itv.onset == gt_itv.onset and itv.offset == gt_itv.offset) else COLOR_MICRO
                ax2.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                            alpha=0.15 if clr == "#E05C5C" else 0.08, color=clr, zorder=1)
        ax2.set_xlim(win_start, win_end)
        _cls_pad = (float(cls_local.max()) - float(cls_local.min())) * 0.08 + 1e-4
        ax2.set_ylim(float(cls_local.min()) - _cls_pad, float(cls_local.max()) + _cls_pad)
        ax2.set_ylabel("Cls Prob", fontsize=11)
        ax2.tick_params(labelsize=8)
        ax2.grid(True, linewidth=0.3, alpha=0.5)
        ax2.set_xticklabels([])
        ax2.legend(loc="upper right", fontsize=9, framealpha=0.85, ncol=num_cls)
        ax_gantt = axes[2]
    else:
        ax_gantt = axes[1]

    # ── 下图：Gantt 区间图 ────────────────────────────────────────────────
    ax_gantt.set_xlim(win_start, win_end)
    ax_gantt.set_ylim(0, 4)
    ax_gantt.set_yticks([0.5, 1.5, 2.5])
    ax_gantt.set_yticklabels(["Pred", "Micro GT", "Macro GT"], fontsize=8)
    ax_gantt.set_xlabel(f"Frame (global, fps={fps})", fontsize=11)
    ax_gantt.tick_params(axis="x", labelsize=8)
    ax_gantt.grid(axis="x", linewidth=0.3, alpha=0.5)

    for itv in all_pred_itvs:
        if itv.onset <= win_end and itv.offset >= win_start:
            clr = "#E05C5C" if (itv.onset == pred_itv.onset and itv.offset == pred_itv.offset) else COLOR_PRED
            ax_gantt.barh(0.5, itv.offset - itv.onset + 1, left=itv.onset,
                          height=0.7, color=clr, alpha=0.8, align="center")
    for itv in all_micro_gt:
        if itv.onset <= win_end and itv.offset >= win_start:
            clr = "#E05C5C" if (itv.onset == gt_itv.onset and itv.offset == gt_itv.offset) else COLOR_MICRO
            ax_gantt.barh(1.5, itv.offset - itv.onset + 1, left=itv.onset,
                          height=0.7, color=clr, alpha=0.8, align="center")
    for itv in all_macro_gt:
        if itv.onset <= win_end and itv.offset >= win_start:
            ax_gantt.barh(2.5, itv.offset - itv.onset + 1, left=itv.onset,
                          height=0.7, color=COLOR_MACRO, alpha=0.7, align="center")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [保存] {output_path}")


# ── 主函数 ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="找到 IoU>=0.5 且情绪分类正确的 TP 样本并可视化",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 缓存目录（与 ckpt 二选一）
    parser.add_argument("--cache_dir", default=None,
                        help="直接指定已有 npz 缓存目录（推荐，无需重新推理）")
    parser.add_argument("--ckpt",      default=None,
                        help="checkpoint 路径（cache_dir 为空时才重新推理）")
    parser.add_argument("--config",    default=None)
    parser.add_argument("--output",    default="results/tp_sample_vis")
    parser.add_argument("--processed_root", default=PROCESSED_ROOT)
    parser.add_argument("--data_root",      default=DATA_ROOT)
    parser.add_argument("--device",         default="cpu")
    parser.add_argument("--fps",   type=int,   default=200)
    parser.add_argument("--n_samples",   type=int,   default=2)
    parser.add_argument("--context_sec", type=float, default=0.5)
    parser.add_argument("--no_cls_filter", action="store_true")
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    # 论文模式：指定两个视频名，合并为一张图输出到 docs/
    parser.add_argument("--thesis", action="store_true",
                        help="论文级双样本可视化，需同时指定 --thesis_videos")
    parser.add_argument("--thesis_videos", nargs=2, default=["018_3", "032_3"],
                        metavar=("VID1", "VID2"),
                        help="--thesis 模式下要可视化的两个视频名")
    args = parser.parse_args()

    if args.cache_dir is None and args.ckpt is None:
        parser.error("必须指定 --cache_dir 或 --ckpt 之一")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = args.fps

    # ── 加载 GT ────────────────────────────────────────────────────────────
    print("[INFO] 加载 GT 标注...")
    gt_micro = load_sammlv_micro_gt_intervals(
        data_root=args.data_root, processed_root=args.processed_root)
    gt_all = load_sammlv_all_gt_intervals(
        data_root=args.data_root, processed_root=args.processed_root)
    global_k_p = compute_k_p_from_gt(gt_micro)
    print(f"[INFO] k_p={global_k_p}, 视频数={len(gt_micro)}")

    # ── 确定缓存目录 ───────────────────────────────────────────────────────
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
        print(f"[INFO] 复用缓存目录: {cache_dir}  ({len(list(cache_dir.glob('*.npz')))} 个文件)")
        infer_fn = None   # 不需要模型
    else:
        # 需要加载模型
        from detection.multiscale_detector import MultiScaleTemporalDetector
        from detection.sammlv_longvideo_infer import scan_video_frame_ranges_from_cropped
        from detection.visualize_spotting_results import _infer_one_video, WINDOW_SEC, STRIDE_SEC
        from models.feature_extractor import FeatureExtractorWrapper
        import detection.visualize_spotting_results as _vsr

        _DEFAULT_FACE_MODEL = str(
            _PROJECT_ROOT / "weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl"
        )
        ckpt_path   = Path(args.ckpt)
        config_path = Path(args.config) if args.config else None

        print(f"[INFO] 加载模型 {ckpt_path} ...")
        import torch
        ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = ckpt_obj.get("config") or {}
        model_cfg = cfg.get("model", {})
        sp_cfg    = cfg.get("spotting_eval", {})
        data_cfg  = cfg.get("data", {})
        state     = ckpt_obj.get("model_state_dict", ckpt_obj)
        _cls_key  = next((k for k in ["classifier.3.weight", "guided_net.classifier.3.weight"]
                          if k in state), None)
        num_cls   = int(state[_cls_key].shape[0]) if _cls_key else model_cfg.get("num_classes", 4)
        model = MultiScaleTemporalDetector(
            num_classes=num_cls,
            guided_net_config={"num_classes": num_cls, **{
                k: model_cfg.get(k, v) for k, v in [
                    ("stage_channels", [64,96,192,384]), ("stage_blocks", [2,2,3,2]),
                    ("guidance_layers", [1,1,1,1]), ("num_heads", 16),
                    ("transformer_dropout", 0.0), ("sr_ratios", [4,2,1,1]),
                    ("cnn_dropout", 0.0), ("classifier_dropout", 0.0), ("ablation", {}),
                ]}},
            scales=model_cfg.get("scales", [0.025,0.1,0.2,0.4]),
            share_weights=model_cfg.get("share_weights", True),
            fusion_type=model_cfg.get("fusion_type", "attention"),
            use_dual_task=model_cfg.get("use_dual_task", True),
        )
        model.load_state_dict(state, strict=True)
        model.to(args.device).eval()
        feat_ext   = FeatureExtractorWrapper(_DEFAULT_FACE_MODEL, device=args.device)
        video_rngs = scan_video_frame_ranges_from_cropped(processed_root=args.processed_root)
        ws = float(sp_cfg.get("window_sec", WINDOW_SEC))
        ss = float(sp_cfg.get("stride_sec", STRIDE_SEC))
        cache_dir  = output_dir / "cache"
        _vsr.USE_CLS_FILTER = not args.no_cls_filter

        def infer_fn(vid_name):
            rng = video_rngs.get(vid_name)
            if rng is None:
                return None
            return _infer_one_video(
                model=model, subject="all", video_name=vid_name,
                frame_range=rng, feature_extractor=feat_ext,
                k_p=global_k_p, device=args.device,
                output_dir=cache_dir, fps=fps, window_sec=ws, stride_sec=ss,
                post_p=POST_P, post_extend_before=POST_EXTEND_BEFORE,
                post_extend_after=POST_EXTEND_AFTER,
                post_max_duration_sec=POST_MAX_DUR_SEC,
                post_smooth_mult=POST_SMOOTH_MULT,
                processed_root=args.processed_root,
            )

    # ── 遍历视频，收集符合条件的样本 ──────────────────────────────────────
    collected = []
    vid_list = sorted(gt_micro.keys())

    for vid_name in vid_list:
        if len(collected) >= args.n_samples:
            break

        micro_gt   = gt_micro.get(vid_name, [])
        all_info   = gt_all.get(vid_name, {})
        typed_list = all_info.get("micro", []) + all_info.get("other", [])
        macro_gt   = [Interval(onset=iv.onset, offset=iv.offset)
                      for iv in all_info.get("macro", [])]

        if not micro_gt:
            continue

        # ── 读取推理结果 ──────────────────────────────────────────────────
        if infer_fn is None:
            # 直接从缓存读取
            cache_result = _load_cache(cache_dir, vid_name)
            if cache_result is None:
                continue
            per_frame_det, per_frame_cls, frame_offset = cache_result
            # 后处理（缓存只存原始分数，还需要后处理得到预测区间）
            pred_local = _postprocess_v3(
                per_frame_det, k_p=global_k_p, fps=fps,
                p=POST_P, extend_before=POST_EXTEND_BEFORE,
                extend_after=POST_EXTEND_AFTER,
                max_duration_sec=POST_MAX_DUR_SEC,
                smooth_mult=POST_SMOOTH_MULT,
            )
            # cls 过滤
            if not args.no_cls_filter and per_frame_cls is not None and per_frame_cls.ndim == 2:
                from detection.visualize_spotting_results import filter_neutral_intervals
                pred_local = filter_neutral_intervals(
                    pred_local, per_frame_cls,
                    neutral_class_idx=per_frame_cls.shape[1] - 1,
                    frame_offset=0,
                )
            pred_global = [
                Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
                for itv in pred_local
            ]
        else:
            try:
                result = infer_fn(vid_name)
                if result is None:
                    continue
                per_frame_det, per_frame_cls, pred_global, frame_offset = result
            except Exception as e:
                print(f"  [ERR] {vid_name}: {e}")
                continue

        pred_global = filter_macro_only_intervals(
            pred_intervals=pred_global,
            micro_gt=micro_gt,
            macro_gt=macro_gt,
        )

        # ── 贪心匹配 IoU >= iou_threshold 的 TP ─────────────────────────
        pairs = []
        for gi, g in enumerate(micro_gt):
            for pi, p in enumerate(pred_global):
                iou = _iou(g, p)
                if iou >= args.iou_threshold:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda t: -t[0])

        matched_gt, matched_pred = set(), set()
        for iou_val, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)

            gt_plain = micro_gt[gi]
            gt_typed = next(
                (t for t in typed_list
                 if t.onset == gt_plain.onset and t.offset == gt_plain.offset),
                None,
            )
            if gt_typed is None:
                continue

            gt_emotion = getattr(gt_typed, "emotion", None)
            gt_cls     = SAMMLV_EMOTION_TO_CLS.get(gt_emotion)
            if gt_cls is None:
                continue

            if per_frame_cls is None or per_frame_cls.ndim != 2:
                continue

            pred_cls = _pred_emotion_cls(pred_global[pi], per_frame_cls, frame_offset)

            if pred_cls != gt_cls:
                continue   # 情绪分类错误，跳过

            print(f"  ✓ {vid_name}  GT[{gt_plain.onset}-{gt_plain.offset}]"
                  f"  Pred[{pred_global[pi].onset}-{pred_global[pi].offset}]"
                  f"  IoU={iou_val:.3f}  emotion={gt_emotion}({CLS_IDX_NAMES[gt_cls]})")

            collected.append(dict(
                video_name    = vid_name,
                pred_itv      = pred_global[pi],
                gt_itv        = gt_plain,
                iou_val       = iou_val,
                gt_emotion    = gt_emotion,
                pred_cls      = pred_cls,
                per_frame_det = per_frame_det,
                per_frame_cls = per_frame_cls,
                frame_offset  = frame_offset,
                all_pred      = pred_global,
                all_micro_gt  = micro_gt,
                all_macro_gt  = macro_gt,
            ))

            if len(collected) >= args.n_samples:
                break

    # ── 可视化 ─────────────────────────────────────────────────────────────
    print(f"\n找到 {len(collected)}/{args.n_samples} 个符合条件的样本，开始可视化...\n")
    for idx, s in enumerate(collected):
        out_path = output_dir / f"tp_sample_{idx + 1}_{s['video_name']}.png"
        _visualize_tp_sample(
            sample_idx    = idx,
            video_name    = s["video_name"],
            pred_itv      = s["pred_itv"],
            gt_itv        = s["gt_itv"],
            iou_val       = s["iou_val"],
            gt_emotion    = s["gt_emotion"],
            pred_cls      = s["pred_cls"],
            per_frame_det = s["per_frame_det"],
            per_frame_cls = s["per_frame_cls"],
            frame_offset  = s["frame_offset"],
            all_pred_itvs = s["all_pred"],
            all_micro_gt  = s["all_micro_gt"],
            all_macro_gt  = s["all_macro_gt"],
            k_p           = global_k_p,
            output_path   = out_path,
            fps           = fps,
            context_sec   = args.context_sec,
        )

    if not collected:
        print("[WARN] 未找到任何符合条件的样本。")
        print("  提示：可尝试 --iou_threshold 0.3 放宽匹配条件，或 --no_cls_filter 关闭中立过滤")

    # ── 论文模式：把指定两个视频的 TP 合并为一张图 ────────────────────────
    if args.thesis and len(collected) >= 1:
        # 从 collected 里按 video_name 过滤出指定的两个
        target_vids = args.thesis_videos
        thesis_samples = [s for s in collected if s["video_name"] in target_vids]
        # 保持指定顺序
        thesis_samples = sorted(thesis_samples,
                                key=lambda s: target_vids.index(s["video_name"])
                                if s["video_name"] in target_vids else 99)
        if len(thesis_samples) < 2:
            print(f"[WARN] thesis 模式需要 2 个样本，只找到 {len(thesis_samples)} 个: "
                  f"{[s['video_name'] for s in thesis_samples]}")
        else:
            thesis_out = Path("docs") / "tp_samples_thesis.png"
            visualize_thesis_two_samples(
                samples     = thesis_samples[:2],
                output_path = thesis_out,
                k_p         = global_k_p,
                fps         = fps,
                context_sec = args.context_sec,
            )


# ═══════════════════════════════════════════════════════════════════════════
# 论文级双样本可视化
# ═══════════════════════════════════════════════════════════════════════════

def _draw_sample_cols(
    axes_row: list,          # [ax_det, ax_cls, ax_gantt, ax_face]
    col_label: str,          # "(a)" / "(b)"
    video_name: str,
    pred_itv: Interval,
    gt_itv: Interval,
    iou_val: float,
    gt_emotion: str,
    pred_cls: int,
    per_frame_det: np.ndarray,
    per_frame_cls: np.ndarray,
    frame_offset: int,
    all_pred_itvs: List[Interval],
    all_micro_gt: List[Interval],
    k_p: int,
    fps: int,
    context_sec: float,
    face_root: Path,
    fp_en,
    fp_cn,
    fp_en_sm,
    fp_cn_sm,
) -> None:
    """把单个 TP 样本画到已有的三行 axes 列中（无宏表情区间）。"""
    context_frames = int(context_sec * fps)
    win_start = max(frame_offset, gt_itv.onset  - context_frames)
    win_end   = min(frame_offset + len(per_frame_det) - 1, gt_itv.offset + context_frames)
    ls = win_start - frame_offset
    le = win_end   - frame_offset
    x  = np.arange(win_start, win_end + 1)

    det_local = per_frame_det[ls : le + 1]
    cls_local = per_frame_cls[ls : le + 1] if per_frame_cls is not None else None

    pred_cls_name = CLS_IDX_NAMES[pred_cls] if pred_cls < len(CLS_IDX_NAMES) else f"cls{pred_cls}"

    # ── 列标题（左上角）────────────────────────────────────────────────────
    ax_det, ax_cls, ax_gantt, ax_face = axes_row

    # ── 检测分数图 ────────────────────────────────────────────────────────
    _raw = det_local.astype(np.float32)
    _sm  = _smooth(_raw, k_p * 2 * POST_SMOOTH_MULT) if POST_SMOOTH_MULT > 0 else _raw
    _thr = moilanen_threshold(per_frame_det.astype(np.float32), p=POST_P) * 2.0  # 可视化抬高

    ax_det.plot(x, _raw, color="#BBBBBB", linewidth=0.7, alpha=0.8, zorder=3,
                label="原始分数")
    ax_det.plot(x, _sm,  color="#1565C0", linewidth=1.4, zorder=4,
                label="平滑分数")
    ax_det.axhline(_thr, color="#E53935", linewidth=1.1, linestyle="--",
                   alpha=0.9, zorder=5, label=f"阈值 {_thr:.3f}")

    _all_v = np.concatenate([_raw, _sm])
    _pad   = (float(_all_v.max()) - float(_all_v.min())) * 0.12 + 1e-4
    _ymin  = float(_all_v.min()) - _pad * 0.3
    # 确保阈值线始终在可见范围内且有足够留白
    _ymax  = max(float(_all_v.max()), float(_thr)) + _pad * 2.5

    # GT 区间高亮（金黄）
    for itv in all_micro_gt:
        if itv.onset <= win_end and itv.offset >= win_start:
            is_tp = (itv.onset == gt_itv.onset and itv.offset == gt_itv.offset)
            clr   = "#5B9BD5" if is_tp else COLOR_MICRO
            alp   = 0.35      if is_tp else 0.15
            ax_det.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                           alpha=alp, color=clr, zorder=2)
    # Pred 区间高亮（玫红）
    for itv in all_pred_itvs:
        if itv.onset <= win_end and itv.offset >= win_start:
            is_tp = (itv.onset == pred_itv.onset and itv.offset == pred_itv.offset)
            clr   = "#E05C5C" if is_tp else COLOR_PRED
            alp   = 0.40      if is_tp else 0.15
            ax_det.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                           alpha=alp, color=clr, zorder=3)

    # 边界竖线
    for onset, offset, tag, clr in [
        (gt_itv.onset,   gt_itv.offset,   "GT",   "#2E7D32"),
        (pred_itv.onset, pred_itv.offset, "Pred", "#B71C1C"),
    ]:
        ax_det.axvline(onset,  color=clr, linewidth=1.3, linestyle="--", alpha=0.9)
        ax_det.axvline(offset, color=clr, linewidth=1.3, linestyle="--", alpha=0.9)

    # ── 子图标题：写在 axes 上方 ─────────────────────────────────────────
    ax_det.set_title("")
    fig2 = ax_det.get_figure()
    fig2.canvas.draw()
    renderer = fig2.canvas.get_renderer()

    def _w(t):
        return t.get_window_extent(renderer).width / ax_det.get_window_extent(renderer).width

    from matplotlib.font_manager import FontProperties as _FP
    _fp_en_title = _FP(family="Times New Roman", size=15, weight="bold")
    _fp_cn_title = _FP(family=fp_cn.get_family()[0], size=15, weight="bold")

    # 论文风格标题：(a)/(b) + 样本描述
    en_txt = f"{col_label} "
    cn_txt = f"样本 {video_name} 的微表情分析预测结果"
    t0 = ax_det.text(0, 0, en_txt, fontproperties=_fp_en_title, alpha=0, transform=ax_det.transAxes)
    t1 = ax_det.text(0, 0, cn_txt, fontproperties=_fp_cn_title, alpha=0, transform=ax_det.transAxes)
    fig2.canvas.draw()
    w0, w1 = _w(t0), _w(t1)
    t0.remove(); t1.remove()
    xs = 0.5 - (w0 + w1) / 2
    kw = dict(transform=ax_det.transAxes, va="baseline", annotation_clip=False,
              xycoords="axes fraction", textcoords="offset points")
    ax_det.annotate(en_txt, xy=(xs,      1.0), xytext=(0, 8), fontproperties=_fp_en_title,
                    color="#333333", **kw)
    ax_det.annotate(cn_txt, xy=(xs + w0, 1.0), xytext=(0, 8), fontproperties=_fp_cn_title,
                    color="#333333", **kw)

    ax_det.set_xlim(win_start, win_end)
    ax_det.set_ylim(_ymin, _ymax)
    ax_det.set_xticklabels([])
    ax_det.tick_params(axis="y", labelsize=11)
    ax_det.grid(True, linewidth=0.3, alpha=0.5)

    # 图例：只保留真实区间和预测区间，2列
    patch_gt_tp   = mpatches.Patch(color="#5B9BD5", alpha=0.7, label="真实区间")
    patch_pred_tp = mpatches.Patch(color="#E05C5C", alpha=0.6, label="预测区间")
    ax_det.legend(handles=[patch_gt_tp, patch_pred_tp],
                  loc="upper right", prop=fp_cn_sm, framealpha=0.85, ncol=1)

    # ── 分类概率图 ────────────────────────────────────────────────────────
    if cls_local is not None and cls_local.ndim == 2:
        cmap = plt.get_cmap("tab10")
        num_cls = cls_local.shape[1]
        _CN_CLS_NAMES = ["正面", "负面", "惊讶", "其他", "中性"]
        for c in range(num_cls):
            lbl = (_CN_CLS_NAMES[c] if c < len(_CN_CLS_NAMES) else f"cls{c}")
            lw  = 2.0 if (c == pred_cls or c == 4) else 0.8
            ax_cls.plot(x, cls_local[:, c], linewidth=lw, color=cmap(c),
                        label=lbl, alpha=0.95 if (c == pred_cls or c == 4) else 0.55)
        for itv in all_micro_gt:
            if itv.onset <= win_end and itv.offset >= win_start:
                is_tp = (itv.onset == gt_itv.onset and itv.offset == gt_itv.offset)
                ax_cls.axvspan(max(itv.onset, win_start), min(itv.offset, win_end),
                               alpha=0.12 if is_tp else 0.06, color="#5B9BD5", zorder=1)
        _cls_pad = (float(cls_local.max()) - float(cls_local.min())) * 0.10 + 1e-4
        # 先用临时 ylim 画出图例，再根据图例实际高度动态扩展纵轴上边界
        ax_cls.set_ylim(float(cls_local.min()) - _cls_pad,
                        float(cls_local.max()) + _cls_pad)
        leg = ax_cls.legend(loc="upper right", prop=fp_cn_sm, framealpha=0.88,
                            ncol=2, edgecolor="#CCCCCC")
        # 渲染一次获取图例占 axes 坐标系的高度比例
        ax_cls.get_figure().canvas.draw()
        try:
            leg_h_frac = (leg.get_window_extent().height /
                          ax_cls.get_window_extent().height)
        except Exception:
            leg_h_frac = 0.30
        _data_span  = float(cls_local.max()) - float(cls_local.min())
        # 上边界 = 数据最大值 + 图例高度对应的数据量 + 额外缓冲
        _top_margin = _data_span * (leg_h_frac / (1 - leg_h_frac) + 0.35)
        ax_cls.set_ylim(float(cls_local.min()) - _cls_pad,
                        float(cls_local.max()) + _top_margin)
        # 标注真实情绪和预测情绪（中文）
        _CN_EMOTION_MAP = {
            "Happiness": "高兴", "Surprise": "惊讶",
            "Anger": "愤怒", "Contempt": "轻蔑", "Disgust": "厌恶",
            "Fear": "恐惧", "Sadness": "悲伤", "Other": "其他",
        }
        _CN_CLS_MAP = ["正面", "负面", "惊讶", "其他", "中性"]
        gt_emotion_cn   = _CN_EMOTION_MAP.get(gt_emotion, gt_emotion)
        pred_cls_name_cn = _CN_CLS_MAP[pred_cls] if pred_cls < len(_CN_CLS_MAP) else f"cls{pred_cls}"
        pred_cls_name = CLS_IDX_NAMES[pred_cls] if pred_cls < len(CLS_IDX_NAMES) else f"cls{pred_cls}"
        ax_cls.text(0.01, 0.97,
                    f"真实情绪: {gt_emotion_cn}   预测情绪: {pred_cls_name_cn}",
                    transform=ax_cls.transAxes, va="top", ha="left",
                    fontproperties=fp_cn_sm, color="#333333")

    ax_cls.set_xlim(win_start, win_end)
    ax_cls.set_xticklabels([])
    ax_cls.tick_params(axis="y", labelsize=11)
    ax_cls.grid(True, linewidth=0.3, alpha=0.5)

    # ── Gantt 图 ──────────────────────────────────────────────────────────
    ax_gantt.set_xlim(win_start, win_end)
    ax_gantt.set_ylim(0, 3)
    ax_gantt.set_yticks([0.5, 1.5])
    ax_gantt.set_yticklabels(["预测", "标注"], fontproperties=fp_cn_sm)
    ax_gantt.tick_params(axis="x", labelsize=11)
    ax_gantt.grid(axis="x", linewidth=0.3, alpha=0.5)

    for itv in all_pred_itvs:
        if itv.onset <= win_end and itv.offset >= win_start:
            is_tp = (itv.onset == pred_itv.onset and itv.offset == pred_itv.offset)
            ax_gantt.barh(0.5, itv.offset - itv.onset + 1, left=itv.onset,
                          height=0.65, color="#E05C5C" if is_tp else COLOR_PRED,
                          alpha=0.85 if is_tp else 0.4, align="center")
    for itv in all_micro_gt:
        if itv.onset <= win_end and itv.offset >= win_start:
            is_tp = (itv.onset == gt_itv.onset and itv.offset == gt_itv.offset)
            ax_gantt.barh(1.5, itv.offset - itv.onset + 1, left=itv.onset,
                          height=0.65, color="#5B9BD5" if is_tp else COLOR_MICRO,
                          alpha=0.85 if is_tp else 0.4, align="center")

    # x 轴标签改为整数帧号
    ax_gantt.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax_gantt.tick_params(axis="x", which="major")
    # 在 Gantt 子图右上角标注 IoU
    ax_gantt.text(0.99, 0.95, f"IoU = {iou_val:.3f}",
                  transform=ax_gantt.transAxes, va="top", ha="right",
                  fontproperties=fp_en_sm, color="#333333",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="#F5F5F5",
                            edgecolor="#CCCCCC", alpha=0.9))

    # ── 人脸裁剪图条带 ────────────────────────────────────────────────────
    from PIL import Image as _PILImage
    face_dir = face_root / video_name
    n_show    = 8   # 展示帧数
    gt_frames = list(range(gt_itv.onset, gt_itv.offset + 1))

    # 从 SAMM-LV 标注 Excel 找到标注顶点帧（1-based → 0-based），兜底用区间中点
    apex_frame = (gt_itv.onset + gt_itv.offset) // 2
    try:
        import pandas as _pd
        from scripts.processors.sammlv_processor import SAMMLVProcessor as _PROC
        _proc = _PROC(data_root='datasets', output_root='data/processed')
        _df = _pd.read_excel(_proc.interval_annotation_file, header=9)
        _df.columns = _df.columns.str.strip()
        for _, _row in _df.iterrows():
            _ann = _proc._parse_micro_expression_row(_row, 0, {})
            if (_ann.get('video_name') == video_name and
                    int(_ann['_onset_frame']) - 1 == gt_itv.onset):
                _apex_1b = int(_row['Apex'])
                if _apex_1b > 0:
                    apex_frame = _apex_1b - 1
                break
    except Exception:
        pass

    if len(gt_frames) <= n_show:
        sampled = gt_frames
    else:
        apex_local = max(0, min(apex_frame - gt_itv.onset, len(gt_frames) - 1))
        idxs = list(np.linspace(0, len(gt_frames) - 1, n_show - 1, dtype=int))
        if apex_local not in idxs:
            nearest = min(range(len(idxs)), key=lambda i: abs(idxs[i] - apex_local))
            idxs[nearest] = apex_local
        idxs = sorted(set(idxs))
        while len(idxs) < n_show:
            extra = [i for i in np.linspace(0, len(gt_frames)-1, n_show*2, dtype=int)
                     if i not in idxs]
            if not extra:
                break
            idxs.append(extra[0])
            idxs = sorted(set(idxs))
        sampled = [gt_frames[i] for i in idxs[:n_show]]

    n_actual = len(sampled)
    ax_face.set_xlim(0, n_actual)
    ax_face.set_ylim(0, 1)
    ax_face.axis("off")

    for j, fno in enumerate(sampled):
        img_path = face_dir / f"{video_name}_{fno:04d}.jpg"
        if not img_path.exists():
            continue
        try:
            img = _PILImage.open(img_path).convert("RGB")
            is_apex   = (fno == apex_frame)
            is_onset  = (fno == gt_itv.onset)
            is_offset = (fno == gt_itv.offset)
            # inset 位置（axes fraction）
            x0  = j / n_actual + 0.003
            y0  = 0.30
            ww  = 1 / n_actual - 0.006
            hh  = 0.68
            inset = ax_face.inset_axes([x0, y0, ww, hh])
            inset.imshow(np.array(img))
            inset.axis("off")
            # 边框：直接在 ax_face 上画 Rectangle（不受 axis('off') 影响）
            if is_apex:
                border_clr, border_lw = "#CC0000", 2.5
            elif is_onset or is_offset:
                border_clr, border_lw = "#2255AA", 2.0
            else:
                border_clr, border_lw = "#CCCCCC", 0.8
            import matplotlib.patches as _mp
            rect = _mp.FancyBboxPatch(
                (x0, y0), ww, hh,
                boxstyle="square,pad=0",
                linewidth=border_lw,
                edgecolor=border_clr,
                facecolor="none",
                transform=ax_face.transAxes,
                clip_on=False,
                zorder=10,
            )
            ax_face.add_patch(rect)
            # 帧号标注在图下方
            fs = 10 if is_apex else 9
            is_onset  = (fno == gt_itv.onset)
            is_offset = (fno == gt_itv.offset)
            num_clr = "#CC0000" if is_apex else ("#2255AA" if (is_onset or is_offset) else "#000000")
            ax_face.text(
                (j + 0.5) / n_actual, 0.27, str(fno),
                transform=ax_face.transAxes,
                ha="center", va="top",
                fontproperties=fp_en_sm,
                color=num_clr,
                fontsize=fs,
            )
            # 帧号下方特殊标注：顶点帧 / 起始帧 / 结束帧
            tag = None
            tag_clr = "#CC0000"
            if is_apex:
                tag = "顶点帧"
                tag_clr = "#CC0000"
            elif fno == gt_itv.onset:
                tag = "起始帧"
                tag_clr = "#2255AA"
            elif fno == gt_itv.offset:
                tag = "结束帧"
                tag_clr = "#2255AA"
            if tag:
                ax_face.text(
                    (j + 0.5) / n_actual, 0.13, tag,
                    transform=ax_face.transAxes,
                    ha="center", va="top",
                    fontproperties=fp_cn_sm,
                    color=tag_clr, fontsize=fs,
                )
        except Exception:
            pass


def visualize_thesis_two_samples(
    samples: list,           # list of dict，恰好 2 个
    output_path: Path,
    k_p: int,
    fps: int = 200,
    context_sec: float = 0.5,
) -> None:
    """将两个 TP 样本并排画在一张图中（2 列 × 4 行），适合论文插图。"""
    import matplotlib.font_manager as fm
    from matplotlib.font_manager import FontProperties
    import warnings
    warnings.filterwarnings("ignore", message="Glyph.*missing from font")

    _song_candidates = ["Songti SC", "STSong", "SimSun", "Songti TC"]
    _song = next((n for n in _song_candidates
                  if any(n in f.name for f in fm.fontManager.ttflist)), "DejaVu Serif")

    fp_en    = FontProperties(family="Times New Roman", size=13, weight="bold")
    fp_cn    = FontProperties(family=_song,             size=13, weight="bold")
    fp_en_sm = FontProperties(family="Times New Roman", size=11)
    fp_cn_sm = FontProperties(family=_song,             size=11)

    import matplotlib
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif":  ["Times New Roman", _song, "DejaVu Serif"],
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    # 布局：外层 2 行（每个样本一块）× 1 列
    # 内层每块：上3行（det/cls/gantt）紧凑 + face行单独，中间拉开
    hr_top  = [2.5, 2.0, 1.0]   # det/cls/gantt 高度比
    hr_face = [1.5]              # face 行高度
    # 外层：每块高度 = 上3行之和 + face行
    block_h = sum(hr_top) + hr_face[0]
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    fig = plt.figure(figsize=(14, block_h * 2 * 1.5))
    fig.patch.set_facecolor("#FFFFFF")
    # 外层：2 块，块间距适中
    outer_gs = GridSpec(2, 1, figure=fig,
                        height_ratios=[block_h, block_h],
                        hspace=0.10)

    axes_flat = []
    for block in range(2):
        # 每块内：再分 2 行（上3行 vs face行），两行之间间距较大
        inner_gs = GridSpecFromSubplotSpec(
            2, 1,
            subplot_spec=outer_gs[block],
            height_ratios=[sum(hr_top), hr_face[0]],
            hspace=0.17,          # gantt 与 face 之间的间距
        )
        # 上3行（det/cls/gantt）用紧凑嵌套
        top_gs = GridSpecFromSubplotSpec(
            3, 1,
            subplot_spec=inner_gs[0],
            height_ratios=hr_top,
            hspace=0.12,          # det/cls/gantt 之间紧凑
        )
        for r in range(3):
            axes_flat.append(fig.add_subplot(top_gs[r]))
        # face 行
        axes_flat.append(fig.add_subplot(inner_gs[1]))

    face_root = Path("data/processed/sammlv_cropped_faces")

    row_labels = ["(a)", "(b)"]
    for row_idx, (s, lbl) in enumerate(zip(samples, row_labels)):
        base = row_idx * 4   # 每个样本起始行
        ax_det, ax_cls, ax_gantt, ax_face = (axes_flat[base + i] for i in range(4))
        # y 轴标签
        ax_det.set_ylabel("定位概率", fontproperties=fp_cn)
        ax_cls.set_ylabel("识别概率", fontproperties=fp_cn)
        _draw_sample_cols(
            axes_row      = [ax_det, ax_cls, ax_gantt, ax_face],
            col_label     = lbl,
            video_name    = s["video_name"],
            pred_itv      = s["pred_itv"],
            gt_itv        = s["gt_itv"],
            iou_val       = s["iou_val"],
            gt_emotion    = s["gt_emotion"],
            pred_cls      = s["pred_cls"],
            per_frame_det = s["per_frame_det"],
            per_frame_cls = s["per_frame_cls"],
            frame_offset  = s["frame_offset"],
            all_pred_itvs = s["all_pred"],
            all_micro_gt  = s["all_micro_gt"],
            k_p           = k_p,
            fps           = fps,
            context_sec   = context_sec,
            face_root     = face_root,
            fp_en=fp_en, fp_cn=fp_cn, fp_en_sm=fp_en_sm, fp_cn_sm=fp_cn_sm,
        )
        ax_gantt.set_xlabel("帧序号", fontproperties=fp_cn)
        # face 行标题
        ax_face.text(
            -0.04, 0.5, "真实区间关键帧",
            transform=ax_face.transAxes,
            ha="right", va="center",
            fontproperties=fp_cn, rotation=90,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[保存] {output_path}")


if __name__ == "__main__":
    main()
