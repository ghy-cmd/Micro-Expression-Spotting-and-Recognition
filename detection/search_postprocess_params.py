"""detection/search_postprocess_params.py

基于已缓存的推理分数（.npz 文件），对后处理超参数做网格搜索，
以最大化 IoU ≥ 0.5 的 F1 分数（使用 eval_iou05）。

支持两种后处理模式（通过 --mode 切换）：
  v2 : 超阈值连续段 + 对称扩展（extend_ratio）
  v3 : 峰值为中心的非对称扩展（extend_before / extend_after）
       适用于模型以窗口最后一帧为基准，峰值落在 onset~apex 附近的场景

缓存目录结构（由 visualize_spotting_results.py 生成）：
  {score_dir}/scores/subject_{XXX}/{video_name}.npz
    ├─ det_score   : float32 array, shape=(N,)
    ├─ cls_probs   : float32 array, shape=(N, C)
    └─ frame_offset: int scalar

用法：
  # v3 模式（推荐，非对称峰值扩展）
  python detection/search_postprocess_params.py --mode v3 --top_k 20

  # v2 模式（对称扩展，作为对比基线）
  python detection/search_postprocess_params.py --mode v2 --top_k 20

  # 只针对少数被试快速调试
  python detection/search_postprocess_params.py --mode v3 \\
      --subjects 006 011 020 --top_k 5
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# ── 项目根目录 ─────────────────────────────────────────────────────────────
_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from detection.sammlv_gt import load_sammlv_micro_gt_intervals
from detection.sammlv_gt_all import load_sammlv_all_gt_intervals
from detection.spotting_eval import (
    Interval,
    compute_k_p_from_gt,
    smooth as _smooth,
    spotting_postprocess_v2,
    spotting_postprocess_v3,
    eval_iou05,
    eval_with_overlap,
    filter_neutral_intervals,
    filter_neutral_intervals_oracle,
    filter_macro_only_intervals,
)

# ────────────────────────────────────────────────────────────────────────────
# 默认参数
# ────────────────────────────────────────────────────────────────────────────
DEFAULT_FPS            = 200
DEFAULT_SCORE_DIR      = "results/visualize_spotting/detection_ablation_sammlv_full"
DEFAULT_DATA_ROOT      = "datasets"
DEFAULT_PROCESSED_ROOT = "data/processed"

# ────────────────────────────────────────────────────────────────────────────
# 搜索空间定义
# ────────────────────────────────────────────────────────────────────────────

# v3：峰值非对称扩展（主搜索）
# 背景：k_p=37，GT 平均时长 74 帧
#   extend_before（向前）：峰值在 onset~apex，向前少扩展
#   extend_after （向后）：需要覆盖 apex→offset，向后多扩展
SEARCH_SPACE_V3 = {
    "p":                [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    "extend_before":    [0, 5, 10, 15, 20, 25, 30, 40, 50],
    "extend_after":     [0, 5, 10, 15, 20, 25, 30, 40, 50],
    "max_duration_sec": [0.5, 0.75, 1.0, 1.5],
    "smooth_mult":      [0],          # 固定：不平滑（平顶区间锚点）
    "use_cls_filter":   [True],        # 固定：必须使用分类概率过滤
    "use_oracle_cls_filter": [False],  # 默认关闭 oracle 过滤
}

# v3 平滑版：有平滑 + 峰值扩展（overlap 最优搜索用）
SEARCH_SPACE_V3_SMOOTH = {
    "p":                [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    "extend_before":    [0, 5, 10, 15, 20, 25, 30, 40, 50],
    "extend_after":     [0, 5, 10, 15, 20, 25, 30, 40, 50],
    "max_duration_sec": [0.5, 0.75, 1.0, 1.5],
    "smooth_mult":      [1, 2, 3],     # 固定：必须平滑（find_peaks 尖峰锚点）
    "use_cls_filter":   [True],        # 固定：必须使用分类概率过滤
}

# v2：超阈值段 + 对称扩展（对比基线）
SEARCH_SPACE_V2 = {
    "p":                [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
    "extend_ratio":     [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    "max_duration_sec": [0.5, 0.75, 1.0, 1.5, 2.0],
    "smooth_mult":      [1, 2, 3],
    "use_cls_filter":   [False, True],
}


# ────────────────────────────────────────────────────────────────────────────
# 加载缓存分数
# ────────────────────────────────────────────────────────────────────────────
def load_all_scores(
    score_dir: Path,
    subjects_filter: Optional[List[str]] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, int]]:
    """加载所有被试的缓存分数。

    Returns:
        {video_name: (det_score, cls_probs, frame_offset)}
    """
    scores: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    scores_root = score_dir / "scores"

    if not scores_root.exists():
        raise FileNotFoundError(f"scores 目录不存在: {scores_root}")

    for subj_dir in sorted(scores_root.iterdir()):
        if not subj_dir.is_dir() or not subj_dir.name.startswith("subject_"):
            continue
        subject = subj_dir.name.replace("subject_", "").zfill(3)
        if subjects_filter and subject not in subjects_filter:
            continue
        for npz_path in sorted(subj_dir.glob("*.npz")):
            video_name = npz_path.stem
            try:
                data = np.load(str(npz_path), allow_pickle=False)
                det_score    = data["det_score"]
                cls_probs    = data["cls_probs"]
                frame_offset = int(data["frame_offset"])
            except Exception as e:
                print(f"  [WARN] 加载 {npz_path} 失败: {e}")
                continue
            scores[video_name] = (det_score, cls_probs, frame_offset)

    return scores


# ────────────────────────────────────────────────────────────────────────────
# 单次评估（v3 模式）
# ────────────────────────────────────────────────────────────────────────────
def evaluate_params_v3(
    scores: Dict[str, Tuple[np.ndarray, np.ndarray, int]],
    gt_micro_by_video: Dict[str, List[Interval]],
    k_p: int,
    fps: int,
    p: float,
    extend_before: int,
    extend_after: int,
    max_duration_sec: float,
    smooth_mult: int,
    use_cls_filter: bool,
    macro_gt_by_video: Optional[Dict[str, List[Interval]]] = None,
    metric: str = "iou05",   # "iou05" | "overlap"
    use_oracle_cls_filter: bool = False,   # oracle 后验校正：neutral+FP → 剔除
) -> Dict:
    """v3 后处理：峰值非对称扩展，支持 iou05（含宏豁免）和 overlap 两种评估标准。"""
    pred_by_video: Dict[str, List[Interval]] = {}
    smooth_window = k_p * 2 * smooth_mult  # smooth_mult=0 时窗口为 0，即不平滑

    for video_name, (det_score, cls_probs, frame_offset) in scores.items():
        if video_name not in gt_micro_by_video:
            continue

        raw_score = det_score.astype(np.float32)
        if smooth_mult > 0:
            # 外部平滑，传入已平滑分数，v3 使用 find_peaks 尖峰锚点
            score_in      = _smooth(raw_score, smooth_window)
            pre_smoothed_ = True
        else:
            # 不平滑，传入原始分数，v3 使用平顶区间锚点
            score_in      = raw_score
            pre_smoothed_ = False

        pred_local = spotting_postprocess_v3(
            score_in,
            k_p=k_p,
            p=p,
            extend_before=extend_before,
            extend_after=extend_after,
            max_duration_sec=max_duration_sec,
            fps=fps,
            pre_smoothed=pre_smoothed_,
        )

        # 可选 cls 过滤：区间内 max-pooling 后概率最大类为 neutral 则剔除
        if use_cls_filter and cls_probs is not None and cls_probs.ndim == 2 and cls_probs.max() > 1e-6:
            num_cls     = cls_probs.shape[1]
            neutral_idx = num_cls - 1
            pred_local  = filter_neutral_intervals(
                pred_local, cls_probs, neutral_class_idx=neutral_idx, frame_offset=0
            )

        pred_global = [
            Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
            for itv in pred_local
        ]

        # 宏表情过滤：与宏表情有交叉但与微表情无交叉的预测区间丢弃
        micro_gt_list = gt_micro_by_video.get(video_name, [])
        macro_gt_list = (macro_gt_by_video or {}).get(video_name, [])
        if macro_gt_list:
            from detection.spotting_eval import filter_macro_only_intervals as _fmoi
            pred_global = _fmoi(
                pred_intervals=pred_global,
                micro_gt=micro_gt_list,
                macro_gt=macro_gt_list,
            )

        # oracle 后验校正：neutral 且 FP → 剔除（仅用于消融研究）
        if use_oracle_cls_filter and cls_probs is not None and cls_probs.ndim == 2 and cls_probs.max() > 1e-6:
            num_cls     = cls_probs.shape[1]
            neutral_idx = num_cls - 1
            pred_global = filter_neutral_intervals_oracle(
                pred_global,
                cls_probs,
                gt_intervals=micro_gt_list,
                neutral_class_idx=neutral_idx,
                frame_offset=frame_offset,
            )

        pred_by_video[video_name] = pred_global

    for video_name in gt_micro_by_video:
        if video_name not in pred_by_video:
            pred_by_video[video_name] = []

    if metric == "overlap":
        return eval_with_overlap(pred_by_video=pred_by_video, gt_by_video=gt_micro_by_video)
    return eval_iou05(
        pred_by_video=pred_by_video,
        gt_by_video=gt_micro_by_video,
        macro_gt_by_video=macro_gt_by_video,
    )


# ────────────────────────────────────────────────────────────────────────────
# 单次评估（v2 模式）
# ────────────────────────────────────────────────────────────────────────────
def evaluate_params_v2(
    scores: Dict[str, Tuple[np.ndarray, np.ndarray, int]],
    gt_micro_by_video: Dict[str, List[Interval]],
    k_p: int,
    fps: int,
    p: float,
    extend_ratio: float,
    max_duration_sec: float,
    smooth_mult: int,
    use_cls_filter: bool,
    macro_gt_by_video: Optional[Dict[str, List[Interval]]] = None,
    metric: str = "iou05",   # "iou05" | "overlap"
) -> Dict:
    """v2 后处理：超阈值段对称扩展，支持 iou05（含宏豁免）和 overlap 两种评估标准。"""
    pred_by_video: Dict[str, List[Interval]] = {}
    smooth_window = k_p * 2 * smooth_mult

    for video_name, (det_score, cls_probs, frame_offset) in scores.items():
        if video_name not in gt_micro_by_video:
            continue

        raw_score = det_score.astype(np.float32)
        score_sm  = _smooth(raw_score, smooth_window) if smooth_mult > 0 else raw_score
        pred_local = spotting_postprocess_v2(
            score_sm,
            k_p=k_p,
            p=p,
            max_duration_sec=max_duration_sec,
            fps=fps,
            extend_ratio=extend_ratio,
            pre_smoothed=True,
        )

        if use_cls_filter and cls_probs is not None and cls_probs.ndim == 2 and cls_probs.max() > 1e-6:
            num_cls     = cls_probs.shape[1]
            neutral_idx = num_cls - 1
            pred_local  = filter_neutral_intervals(
                pred_local, cls_probs, neutral_class_idx=neutral_idx, frame_offset=0
            )

        pred_global = [
            Interval(onset=itv.onset + frame_offset, offset=itv.offset + frame_offset)
            for itv in pred_local
        ]
        pred_by_video[video_name] = pred_global

    for video_name in gt_micro_by_video:
        if video_name not in pred_by_video:
            pred_by_video[video_name] = []

    if metric == "overlap":
        return eval_with_overlap(pred_by_video=pred_by_video, gt_by_video=gt_micro_by_video)
    return eval_iou05(
        pred_by_video=pred_by_video,
        gt_by_video=gt_micro_by_video,
        macro_gt_by_video=macro_gt_by_video,
    )


# ────────────────────────────────────────────────────────────────────────────
# 主流程
# ────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="基于缓存推理分数，搜索最优后处理超参数（最大化 IoU≥0.5 F1）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--score_dir",      default=DEFAULT_SCORE_DIR,      help="包含 scores/ 子目录的输出目录")
    parser.add_argument("--data_root",      default=DEFAULT_DATA_ROOT,      help="原始数据根目录")
    parser.add_argument("--processed_root", default=DEFAULT_PROCESSED_ROOT, help="预处理数据根目录")
    parser.add_argument("--fps",            type=int, default=DEFAULT_FPS,  help="视频帧率")
    parser.add_argument("--mode",           default="v3", choices=["v2", "v3"],
                        help="后处理模式：v3=峰值非对称扩展（推荐），v2=超阈值段对称扩展（基线）")
    parser.add_argument("--metric",         default="iou05", choices=["iou05", "overlap"],
                        help="评估标准：iou05=IoU≥0.5才算TP（含宏豁免），overlap=任意重叠即TP")
    parser.add_argument("--subjects",       nargs="+", default=None,
                        help="只使用指定被试（如 --subjects 006 011）")
    parser.add_argument("--top_k",          type=int, default=20,           help="打印 Top-K 配置")
    parser.add_argument("--output_json",    default=None,
                        help="将搜索结果保存到 JSON 文件（默认自动命名）")
    parser.add_argument("--smooth",         action="store_true",
                        help="使用平滑版搜索空间（smooth_mult=[1,2,3]，适合 overlap 搜索）")
    parser.add_argument("--no_cls_filter",  action="store_true",
                        help="跳过 use_cls_filter=True 的搜索（加速）")
    parser.add_argument("--oracle_cls_filter", action="store_true",
                        help="开启 oracle 后验 cls 过滤：neutral+FP → 剔除（消融上界实验）")
    args = parser.parse_args()

    score_dir_p     = Path(args.score_dir)
    subjects_filter = [s.zfill(3) for s in args.subjects] if args.subjects else None

    # ── 加载 GT ───────────────────────────────────────────────────────────
    print("[1/4] 加载 GT 区间...")
    gt_micro_by_video = load_sammlv_micro_gt_intervals(
        data_root=args.data_root,
        processed_root=args.processed_root,
    )
    # 加载宏表情 GT，用于豁免命中宏表情的预测区间
    _all_gt = load_sammlv_all_gt_intervals(
        data_root=args.data_root,
        processed_root=args.processed_root,
    )
    from detection.sammlv_gt_all import Interval as _AllInterval
    macro_gt_by_video: Dict[str, List[Interval]] = {
        vn: [Interval(onset=itv.onset, offset=itv.offset) for itv in info.get('macro', [])]
        for vn, info in _all_gt.items()
    }
    if subjects_filter:
        gt_micro_by_video = {
            v: itvs for v, itvs in gt_micro_by_video.items()
            if v.split("_")[0] in subjects_filter
        }
        macro_gt_by_video = {
            v: itvs for v, itvs in macro_gt_by_video.items()
            if v.split("_")[0] in subjects_filter
        }
    k_p       = compute_k_p_from_gt(gt_micro_by_video)
    total_gt  = sum(len(v) for v in gt_micro_by_video.values())
    total_macro = sum(len(v) for v in macro_gt_by_video.values())
    print(f"  GT 视频数: {len(gt_micro_by_video)}  总微表情GT: {total_gt}  总宏表情GT: {total_macro}  k_p={k_p}")

    # ── 加载缓存分数 ──────────────────────────────────────────────────────
    print("[2/4] 加载缓存推理分数...")
    scores = load_all_scores(score_dir_p, subjects_filter=subjects_filter)
    print(f"  已加载 {len(scores)} 个视频的分数缓存")

    # ── 构建参数网格 ───────────────────────────────────────────────────────
    if args.mode == "v3":
        search_space = dict(SEARCH_SPACE_V3_SMOOTH if args.smooth else SEARCH_SPACE_V3)
    else:
        search_space = dict(SEARCH_SPACE_V2)
    if args.no_cls_filter:
        search_space["use_cls_filter"] = [False]
    if args.mode == "v3":
        search_space["use_oracle_cls_filter"] = [True] if args.oracle_cls_filter else [False]

    keys   = list(search_space.keys())
    values = list(search_space.values())
    total_combos = 1
    for v in values:
        total_combos *= len(v)
    print(f"[3/4] 模式={args.mode.upper()}  指标={args.metric}，开始网格搜索（共 {total_combos} 种参数组合）...")

    results = []
    for combo in tqdm(itertools.product(*values), total=total_combos, desc="Grid Search"):
        params = dict(zip(keys, combo))

        if args.mode == "v3":
            metrics = evaluate_params_v3(
                scores=scores,
                gt_micro_by_video=gt_micro_by_video,
                k_p=k_p,
                fps=args.fps,
                p=params["p"],
                extend_before=params["extend_before"],
                extend_after=params["extend_after"],
                max_duration_sec=params["max_duration_sec"],
                smooth_mult=params["smooth_mult"],
                use_cls_filter=params["use_cls_filter"],
                macro_gt_by_video=macro_gt_by_video,
                metric=args.metric,
                use_oracle_cls_filter=params.get("use_oracle_cls_filter", False),
            )
        else:
            metrics = evaluate_params_v2(
                scores=scores,
                gt_micro_by_video=gt_micro_by_video,
                k_p=k_p,
                fps=args.fps,
                p=params["p"],
                extend_ratio=params["extend_ratio"],
                max_duration_sec=params["max_duration_sec"],
                smooth_mult=params["smooth_mult"],
                use_cls_filter=params["use_cls_filter"],
                macro_gt_by_video=macro_gt_by_video,
                metric=args.metric,
            )

        results.append({
            "params":  params,
            "metrics": {
                "f1":        round(metrics["f1"],        6),
                "precision": round(metrics["precision"], 6),
                "recall":    round(metrics["recall"],    6),
                "tp":        metrics["tp"],
                "fp":        metrics["fp"],
                "fn":        metrics["fn"],
                "fp_macro":  metrics.get("fp_macro", 0),
                "mean_iou":  round(metrics.get("mean_iou", 0.0), 4),
            },
        })

    # ── 排序 & 展示 ───────────────────────────────────────────────────────
    results.sort(key=lambda x: x["metrics"]["f1"], reverse=True)

    metric_label = "任意重叠" if args.metric == "overlap" else "IoU≥0.5+宏豁免"
    print(f"\n[4/4] Top-{args.top_k} 参数配置 (mode={args.mode}, metric={metric_label})")
    print("=" * 120)

    if args.mode == "v3":
        header = (
            f"{'#':>4}  {'F1':>7}  {'P':>7}  {'R':>7}  "
            f"{'TP':>4}  {'FP':>4}  {'FP_M':>5}  {'FN':>4}  {'mIoU':>5}  | "
            f"{'p':>5}  {'bef':>4}  {'aft':>4}  {'maxDur':>6}  {'smMul':>5}  {'cls':>3}"
        )
        print(header)
        print("-" * 128)
        for rank, r in enumerate(results[:args.top_k], 1):
            m, pr = r["metrics"], r["params"]
            print(
                f"{rank:4d}  {m['f1']:7.4f}  {m['precision']:7.4f}  {m['recall']:7.4f}  "
                f"{m['tp']:4d}  {m['fp']:4d}  {m.get('fp_macro',0):5d}  {m['fn']:4d}  {m['mean_iou']:5.3f}  | "
                f"{pr['p']:5.2f}  {pr['extend_before']:4d}  {pr['extend_after']:4d}  "
                f"{pr['max_duration_sec']:6.2f}  {pr['smooth_mult']:5d}  "
                f"{'Y' if pr['use_cls_filter'] else 'N':>3}"
            )
    else:
        header = (
            f"{'#':>4}  {'F1':>7}  {'P':>7}  {'R':>7}  "
            f"{'TP':>4}  {'FP':>4}  {'FP_M':>5}  {'FN':>4}  {'mIoU':>5}  | "
            f"{'p':>5}  {'ext':>5}  {'maxDur':>6}  {'smMul':>5}  {'cls':>3}"
        )
        print(header)
        print("-" * 128)
        for rank, r in enumerate(results[:args.top_k], 1):
            m, pr = r["metrics"], r["params"]
            print(
                f"{rank:4d}  {m['f1']:7.4f}  {m['precision']:7.4f}  {m['recall']:7.4f}  "
                f"{m['tp']:4d}  {m['fp']:4d}  {m.get('fp_macro',0):5d}  {m['fn']:4d}  {m['mean_iou']:5.3f}  | "
                f"{pr['p']:5.2f}  {pr['extend_ratio']:5.2f}  {pr['max_duration_sec']:6.2f}  "
                f"{pr['smooth_mult']:5d}  {'Y' if pr['use_cls_filter'] else 'N':>3}"
            )

    best = results[0]
    print(f"\n{'='*50}")
    print(f"  最优 F1 (IoU≥0.5) = {best['metrics']['f1']:.4f}")
    print(f"  Precision         = {best['metrics']['precision']:.4f}")
    print(f"  Recall            = {best['metrics']['recall']:.4f}")
    print(f"  TP={best['metrics']['tp']}  FP={best['metrics']['fp']}  FP_macro={best['metrics'].get('fp_macro',0)}  FN={best['metrics']['fn']}")
    print(f"  Mean IoU          = {best['metrics']['mean_iou']:.4f}")
    print(f"  最优参数 (mode={args.mode}):")
    for k, v in best["params"].items():
        print(f"    {k:20s} = {v}")
    print("=" * 50)

    # ── 保存 JSON ─────────────────────────────────────────────────────────
    output_json = args.output_json
    if output_json is None:
        smooth_tag = "_smooth" if args.smooth else ""
        output_json = str(score_dir_p / f"postprocess_search_{args.mode}{smooth_tag}_{args.metric}.json")

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "search_info": {
                    "mode":            args.mode,
                    "score_dir":       args.score_dir,
                    "total_gt":        total_gt,
                    "k_p":             k_p,
                    "fps":             args.fps,
                    "total_combos":    total_combos,
                    "subjects_filter": subjects_filter,
                },
                "top_results":       results[:50],
                "all_results_count": len(results),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n  搜索结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
