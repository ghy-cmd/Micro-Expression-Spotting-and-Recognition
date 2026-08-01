#!/usr/bin/env python3
"""scripts/diagnose_flow_magnitude.py

诊断脚本：在 006 被试的视频上用与模型相同的滑窗参数滑动，
计算每个窗口「首帧 → 尾帧」的 Farneback 光流幅值（mean magnitude），
并与 GT 区间叠加可视化，判断视频中是否真的存在可检测的运动信号。

与模型参数对齐：
  - fps=200, window=0.4s=80帧, stride=0.2s=40帧
  - Farneback 参数与 OpticalFlowExtractor 完全一致

输出：
  - 终端：逐视频打印 score 分布统计 + GT 区间附近的幅值
  - 图像：results/diagnose_flow/006_flow_magnitude.png

用法：
  python scripts/diagnose_flow_magnitude.py
  python scripts/diagnose_flow_magnitude.py --subject 006 --window 0.4 --stride 0.2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# 添加项目根目录到 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ─── 光流计算（与 OpticalFlowExtractor 完全一致）────────────────────────────

def _compute_farneback(prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """与 scripts/utils/optical_flow.py OpticalFlowExtractor 参数完全一致。"""
    return cv2.calcOpticalFlowFarneback(
        prev_gray, cur_gray,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def _mean_magnitude(flow: np.ndarray) -> float:
    u = flow[..., 0]
    v = flow[..., 1]
    return float(np.mean(np.sqrt(u ** 2 + v ** 2)))


def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"图像不存在: {path}")
    return img


def frame_path(video_dir: Path, video_name: str, frame_1b: int) -> Path:
    """与 sammlv_longvideo_infer._frame_path 完全一致，自动兼容两种格式。"""
    p = video_dir / f"{video_name}_{frame_1b:04d}.jpg"
    if p.exists():
        return p
    return video_dir / f"{frame_1b:04d}.jpg"


# ─── 单视频滑窗光流幅值 ──────────────────────────────────────────────────────

def compute_flow_magnitude_sliding(
    video_name: str,
    first_1b: int,
    last_1b: int,
    cropped_root: Path,
    fps: int = 200,
    window_sec: float = 0.4,
    stride_sec: float = 0.2,
) -> tuple[np.ndarray, list[int]]:
    """对单个视频做滑窗，返回每个窗口「首帧→尾帧」的平均光流幅值。

    Returns:
        per_window_mag:  (N,) float32，每个窗口的平均幅值
        window_centers:  (N,) 每个窗口中心帧的 0-based 全局索引（用于 x 轴）
    """
    video_dir = cropped_root / video_name
    window = int(window_sec * fps)
    stride = int(stride_sec * fps)

    mags: list[float] = []
    centers: list[int] = []

    end_frames = list(range(first_1b + window, last_1b + 1, stride))
    total = len(end_frames)
    print(f"    {video_name}: {total} 个窗口 "
          f"(first={first_1b}, last={last_1b}, window={window}帧, stride={stride}帧)")

    for i, end_1b in enumerate(end_frames):
        start_1b = end_1b - window

        prev_p = frame_path(video_dir, video_name, start_1b)
        cur_p  = frame_path(video_dir, video_name, end_1b)

        if not prev_p.exists() or not cur_p.exists():
            mags.append(0.0)
            centers.append(start_1b + window // 2 - 1)  # 0-based
            continue

        prev_g = load_gray(prev_p)
        cur_g  = load_gray(cur_p)
        flow   = _compute_farneback(prev_g, cur_g)
        mag    = _mean_magnitude(flow)
        mags.append(mag)
        # 窗口中心（0-based 全局）
        centers.append((start_1b + window // 2) - 1)

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"      [{i+1:4d}/{total}]  mag={mag:.4f}", flush=True)

    return np.array(mags, dtype=np.float32), centers


# ─── 可视化 ──────────────────────────────────────────────────────────────────

def visualize(
    results: dict,          # {video_name: (mags, centers)}
    gt_by_video: dict,      # {video_name: [Interval]}
    save_path: Path,
    fps: int = 200,
    window_sec: float = 0.4,
    stride_sec: float = 0.2,
):
    video_names = sorted(results.keys())
    n = len(video_names)
    fig, axes = plt.subplots(n, 1, figsize=(18, 3.5 * n), squeeze=False)

    for ax, video_name in zip(axes[:, 0], video_names):
        mags, centers = results[video_name]
        gt_intervals  = gt_by_video.get(video_name, [])

        x = np.array(centers)

        # ── GT 区间（绿色竖带）──────────────────────────────────────────
        for itv in gt_intervals:
            ax.axvspan(itv.onset, itv.offset, color='limegreen', alpha=0.30,
                       label='_GT')

        # ── 光流幅值（蓝线）─────────────────────────────────────────────
        ax.plot(x, mags, color='steelblue', linewidth=1.0, label='flow magnitude')

        # ── GT 区间内的平均幅值（用红色竖线标注峰值位置）───────────────
        for itv in gt_intervals:
            # 找落在 GT 区间内的窗口中心
            in_gt = [
                (i, m) for i, (c, m) in enumerate(zip(centers, mags))
                if itv.onset <= c <= itv.offset
            ]
            if in_gt:
                best_i, best_m = max(in_gt, key=lambda t: t[1])
                ax.axvline(centers[best_i], color='red', lw=1.2, alpha=0.8,
                           label='_peak_in_GT')

        # ── 统计 ─────────────────────────────────────────────────────────
        in_gt_mags, out_gt_mags = [], []
        for c, m in zip(centers, mags):
            in_gt = any(itv.onset <= c <= itv.offset for itv in gt_intervals)
            (in_gt_mags if in_gt else out_gt_mags).append(m)

        in_mean  = float(np.mean(in_gt_mags))  if in_gt_mags  else float('nan')
        out_mean = float(np.mean(out_gt_mags)) if out_gt_mags else float('nan')

        title = (
            f"{video_name}  |  GT={len(gt_intervals)}  "
            f"mag∈[{mags.min():.4f}, {mags.max():.4f}]  "
            f"mean={mags.mean():.4f}  "
            f"GT内均值={in_mean:.4f}  GT外均值={out_mean:.4f}"
        )
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(f"窗口中心帧 (global 0-based)  |  window={window_sec}s  stride={stride_sec}s",
                      fontsize=7)
        ax.set_ylabel("平均光流幅值", fontsize=8)
        ax.tick_params(labelsize=7)

        handles = [
            mpatches.Patch(color='limegreen', alpha=0.5, label=f'GT 区间 ({len(gt_intervals)})'),
            plt.Line2D([0], [0], color='steelblue', lw=1.5, label='flow magnitude'),
            plt.Line2D([0], [0], color='red', lw=1.2, label='GT 内峰值帧'),
        ]
        ax.legend(handles=handles, fontsize=7, loc='upper right')

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
    print(f"\n✅ 图像已保存: {save_path}")
    plt.close()


# ─── 主函数 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="滑窗光流幅值诊断脚本")
    parser.add_argument("--subject",     default="006",  help="被试 ID，如 006")
    parser.add_argument("--window",      type=float, default=0.4,  help="窗口长度（秒）")
    parser.add_argument("--stride",      type=float, default=0.2,  help="步长（秒）")
    parser.add_argument("--fps",         type=int,   default=200,  help="视频帧率")
    parser.add_argument("--processed",   default="data/processed", help="预处理根目录")
    parser.add_argument("--out",         default="results/diagnose_flow", help="输出目录")
    args = parser.parse_args()

    subject      = str(args.subject).zfill(3)
    window_sec   = args.window
    stride_sec   = args.stride
    fps          = args.fps
    processed    = Path(args.processed)
    out_dir      = Path(args.out)
    cropped_root = processed / "sammlv_cropped_faces"

    print("=" * 70)
    print(f"滑窗光流幅值诊断  subject={subject}")
    print(f"  window={window_sec}s={int(window_sec*fps)}帧  "
          f"stride={stride_sec}s={int(stride_sec*fps)}帧  fps={fps}")
    print(f"  裁剪帧目录: {cropped_root}")
    print("=" * 70)

    # ── 1. 加载 GT ────────────────────────────────────────────────────────
    from detection.sammlv_gt import load_sammlv_micro_gt_intervals
    gt_all     = load_sammlv_micro_gt_intervals(processed_root=str(processed))
    gt_subject = {v: itvs for v, itvs in gt_all.items()
                  if v.split("_")[0] == subject}
    print(f"\n✅ GT: {len(gt_subject)} 个视频, "
          f"{sum(len(v) for v in gt_subject.values())} 个微表情区间\n")

    # ── 2. 扫描帧范围 ─────────────────────────────────────────────────────
    from detection.sammlv_longvideo_infer import scan_video_frame_ranges_from_cropped
    video_ranges = scan_video_frame_ranges_from_cropped(str(processed))

    # ── 3. 逐视频计算滑窗光流幅值 ─────────────────────────────────────────
    results: dict = {}
    for video_name in sorted(gt_subject.keys()):
        if video_name not in video_ranges:
            print(f"  ⚠️  {video_name}: 帧范围未找到，跳过")
            continue

        vr = video_ranges[video_name]
        print(f"\n[{video_name}]  GT={len(gt_subject[video_name])} 个区间")
        mags, centers = compute_flow_magnitude_sliding(
            video_name=video_name,
            first_1b=vr.first_frame,
            last_1b=vr.last_frame,
            cropped_root=cropped_root,
            fps=fps,
            window_sec=window_sec,
            stride_sec=stride_sec,
        )

        # ── 打印 GT 附近的幅值统计 ─────────────────────────────────────
        in_gt, out_gt = [], []
        for c, m in zip(centers, mags):
            in_any = any(itv.onset <= c <= itv.offset
                         for itv in gt_subject[video_name])
            (in_gt if in_any else out_gt).append(m)

        in_mean  = float(np.mean(in_gt))  if in_gt  else float('nan')
        out_mean = float(np.mean(out_gt)) if out_gt else float('nan')
        ratio    = in_mean / out_mean if out_mean > 0 else float('nan')

        print(f"  全局:    min={mags.min():.4f}  max={mags.max():.4f}  "
              f"mean={mags.mean():.4f}  std={mags.std():.4f}")
        print(f"  GT 内:   均值={in_mean:.4f}  ({len(in_gt)} 个窗口)")
        print(f"  GT 外:   均值={out_mean:.4f}  ({len(out_gt)} 个窗口)")
        print(f"  GT内/GT外 幅值比: {ratio:.3f}  "
              f"{'✅ GT区间运动明显更强' if ratio > 1.2 else '⚠️  GT区间运动不明显'}")

        results[video_name] = (mags, centers)

    if not results:
        print("\n❌ 没有找到任何视频，请检查 --processed 路径和被试 ID")
        return

    # ── 4. 汇总统计 ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("汇总统计")
    print("=" * 70)
    all_in, all_out = [], []
    for video_name, (mags, centers) in results.items():
        for c, m in zip(centers, mags):
            in_any = any(itv.onset <= c <= itv.offset
                         for itv in gt_subject.get(video_name, []))
            (all_in if in_any else all_out).append(m)

    if all_in and all_out:
        print(f"  所有视频 GT 内窗口:  均值={np.mean(all_in):.4f}  "
              f"中位数={np.median(all_in):.4f}  n={len(all_in)}")
        print(f"  所有视频 GT 外窗口:  均值={np.mean(all_out):.4f}  "
              f"中位数={np.median(all_out):.4f}  n={len(all_out)}")
        ratio = np.mean(all_in) / np.mean(all_out)
        print(f"  GT内/GT外 全局比:    {ratio:.3f}  "
              f"{'✅ 信号存在' if ratio > 1.1 else '⚠️  信号微弱，可能是预处理问题'}")

    # ── 5. 简单阈值判断：把幅值 > 阈值的窗口作为预测 ──────────────────
    print("\n" + "=" * 70)
    print("简单阈值判断：幅值 > 阈值的窗口 = 预测微表情")
    print("=" * 70)
    
    from detection.spotting_eval import Interval, eval_iou_map
    
    # 动态阈值：用所有窗口幅值的均值作为阈值
    all_mags = np.concatenate([mags for mags, _ in results.values()])
    threshold = float(np.mean(all_mags))
    print(f"✅ 阈值 = 所有窗口幅值均值 = {threshold:.4f}")
    
    # 逐视频做简单阈值判断
    pred_by_video = {}
    window = int(window_sec * fps)
    
    for video_name, (mags, centers) in results.items():
        pred_intervals = []
        
        # 找出所有幅值 > 阈值的窗口
        for c, mag in zip(centers, mags):
            if mag > threshold:
                # c 是窗口中心（全局 0-based），反推窗口边界
                start_0b = c - window // 2
                end_0b   = c + window // 2
                pred_intervals.append(Interval(onset=start_0b, offset=end_0b))
        
        # 合并重叠的预测区间（相邻窗口可能有重叠）
        if pred_intervals:
            pred_intervals.sort(key=lambda x: x.onset)
            merged = [pred_intervals[0]]
            for itv in pred_intervals[1:]:
                if itv.onset <= merged[-1].offset + 1:  # 有重叠或相邻
                    merged[-1] = Interval(
                        onset=merged[-1].onset,
                        offset=max(merged[-1].offset, itv.offset)
                    )
                else:
                    merged.append(itv)
            pred_intervals = merged
        
        pred_by_video[video_name] = pred_intervals
        
        print(f"  {video_name:<20}  GT={len(gt_subject[video_name]):>2}  "
              f"Pred={len(pred_intervals):>2}  "
              f"(幅值>{threshold:.3f}的窗口数: {sum(1 for m in mags if m > threshold)})")
        
        # 打印详细区间对比
        if pred_intervals and gt_subject[video_name]:
            print(f"    GT 区间:   {[(itv.onset, itv.offset) for itv in gt_subject[video_name]]}")
            print(f"    Pred 区间: {[(itv.onset, itv.offset) for itv in pred_intervals]}")
    
    # ── 6. 评估 IoU mAP ───────────────────────────────────────────────────
    metrics = eval_iou_map(
        pred_by_video=pred_by_video,
        gt_by_video=gt_subject,
        iou_threshold=0.5,
    )
    
    print("\n" + "=" * 70)
    print("评估结果（简单阈值判断，不用模型，不做后处理）")
    print("=" * 70)
    print(f"  阈值:      {threshold:.4f}  (所有窗口幅值均值)")
    print(f"  mAP@0.5:   {metrics['map']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}")
    print(f"\n  结论: 如果 F1 > 0.3，说明光流信号本身就能粗略检测微表情；")
    print(f"        如果 F1 < 0.2，说明单纯的首尾帧光流幅值无法检测微表情。")
    
    # ── 7. 可视化 ─────────────────────────────────────────────────────────
    save_path = out_dir / f"subject_{subject}_flow_magnitude.png"
    visualize(
        results=results,
        gt_by_video=gt_subject,
        save_path=save_path,
        fps=fps,
        window_sec=window_sec,
        stride_sec=stride_sec,
    )


if __name__ == "__main__":
    main()
