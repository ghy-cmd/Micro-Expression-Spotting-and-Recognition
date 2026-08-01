"""detection/spotting_eval.py

SAMM-LV 长视频 spotting 评估（ME-TST 风格）

你要求的评估范式：
- LOSO：只在 test subject 上评估
- 长视频：对每个视频做 0.4s 窗口滑动推理
- stride：窗口一半（window/2）
- 每个窗口输出一个 score（模型 detection_scores）
- 重叠部分取平均，得到帧级 score 序列
- 后处理：smooth + Moilanen threshold + find_peaks(distance=k_p) + peak 扩展区间
- IoU=0.5：用 ME-TST 的 MeanAveragePrecision2d 统计 TP/FP/FN、mAP@0.5

注意：
- 这里统一用 0-based frame index 做计算，以对齐 ME-TST 的实现。
- SAMM-LV 原始标注里 Onset/Apex/Offset 是 1-based 的帧号；我在加载 GT 时会减 1。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks

# 复用 ME-TST 的 mAP 实现
# 需要先安装：pip install -e ME-TST/Utils/mean_average_precision/
from mean_average_precision import MeanAveragePrecision2d  # type: ignore
@dataclass
class Interval:
    onset: int  # inclusive, 0-based
    offset: int  # inclusive, 0-based


def smooth(y: np.ndarray, box_pts: int) -> np.ndarray:
    if box_pts <= 1:
        return y
    box = np.ones(box_pts) / box_pts
    return np.convolve(y, box, mode="same")


def moilanen_threshold(score: np.ndarray, p: float = 0.55) -> float:
    mean = float(score.mean()) if score.size > 0 else 0.0
    mx = float(score.max()) if score.size > 0 else 0.0
    return mean + p * (mx - mean)


def peaks_to_intervals(peaks: np.ndarray, k_p: int) -> List[Interval]:
    intervals: List[Interval] = []
    for peak in peaks.tolist():
        intervals.append(Interval(onset=int(peak - k_p), offset=int(peak + k_p)))
    return intervals


def compute_k_p_from_gt(gt_intervals: Dict[str, List[Interval]]) -> int:
    """计算全局 k_p，严格对齐 ME-TST/load_label.py: cal_k_p。

    ME-TST 做法：在 LOSO 循环开始前，用「所有 subject」的 GT 区间一次性算出
    全局 k_p，整个 LOSO 过程共用同一个值。

    因此调用方应传入 gt_by_video_all（全量 GT），而非只传 test subject 的子集。

    公式：k_p = int((avg_duration + 1) / 2)
        其中 avg_duration = mean(offset - onset)  over all intervals
    """
    lengths: List[int] = []
    for intervals in gt_intervals.values():
        for itv in intervals:
            lengths.append(max(0, itv.offset - itv.onset))
    if not lengths:
        return 1
    avg_len = float(np.mean(lengths))
    return max(1, int((avg_len + 1) / 2))


def build_frame_score_timeline(
    frame_range: Tuple[int, int],
    window_scores: List[Tuple[int, int, float]],
) -> np.ndarray:
    """把窗口 score 聚合成帧级 score（重叠取平均）

    Args:
        frame_range: (first_frame, last_frame) inclusive, 0-based
        window_scores: [(start_frame, end_frame, score)] inclusive, 0-based

    Returns:
        per_frame_score: np.ndarray length = last-first+1
    """
    first_frame, last_frame = frame_range
    n = last_frame - first_frame + 1
    sum_arr = np.zeros(n, dtype=np.float32)
    cnt_arr = np.zeros(n, dtype=np.float32)

    for s, e, sc in window_scores:
        s = max(s, first_frame)
        e = min(e, last_frame)
        if e < s:
            continue
        si = s - first_frame
        ei = e - first_frame
        sum_arr[si : ei + 1] += float(sc)
        cnt_arr[si : ei + 1] += 1.0

    out = np.zeros(n, dtype=np.float32)
    mask = cnt_arr > 0
    out[mask] = sum_arr[mask] / cnt_arr[mask]
    return out


def spotting_postprocess(
    per_frame_score: np.ndarray,
    k_p: int,
    p: float = 0.55,
) -> List[Interval]:
    """ME-TST 风格：smooth + threshold + find_peaks + extend"""
    score_sm = smooth(per_frame_score.astype(np.float32), k_p * 2)
    thr = moilanen_threshold(score_sm, p=p)
    peaks, _ = find_peaks(score_sm, height=thr, distance=k_p)
    return peaks_to_intervals(peaks, k_p=k_p)


def _find_plateau_intervals(
    score: np.ndarray,
    thr: float,
    k_p: int,
) -> List[Tuple[int, int]]:
    """在超阈值帧中找每个连续段内的最高分平顶区间。

    对每个超阈值连续段：
      1. 找该段内的局部最大值（段内最高分，允许平顶）
      2. 返回该最高分对应的连续帧段 [peak_start, peak_end]

    相邻两段之间距离 < k_p 时合并后再处理。

    Returns:
        List of (peak_start, peak_end) —— 每个高分区间的左右端点（含）
    """
    n = len(score)
    above = score > thr
    if not above.any():
        return []

    # 找超阈值连续段
    segs: List[Tuple[int, int]] = []
    start = None
    for i in range(n):
        if above[i] and start is None:
            start = i
        elif not above[i] and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, n - 1))

    # 合并距离 < k_p 的相邻段
    merged_segs: List[Tuple[int, int]] = []
    for seg in segs:
        if merged_segs and seg[0] - merged_segs[-1][1] < k_p:
            merged_segs[-1] = (merged_segs[-1][0], seg[1])
        else:
            merged_segs.append(seg)

    # 每段内找最高分平顶区间
    plateaus: List[Tuple[int, int]] = []
    for s, e in merged_segs:
        seg_score = score[s : e + 1]
        seg_max   = seg_score.max()
        at_max    = (seg_score >= seg_max - 1e-6)
        # 找平顶内的连续段，取最长/最靠前的一段
        best_start = best_end = None
        cur_start  = None
        best_len   = 0
        for i, v in enumerate(at_max):
            if v and cur_start is None:
                cur_start = i
            elif not v and cur_start is not None:
                seg_len = i - cur_start
                if seg_len > best_len:
                    best_len   = seg_len
                    best_start = cur_start
                    best_end   = i - 1
                cur_start = None
        if cur_start is not None:
            seg_len = len(at_max) - cur_start
            if seg_len > best_len:
                best_start = cur_start
                best_end   = len(at_max) - 1
        if best_start is not None:
            plateaus.append((s + best_start, s + best_end))

    return plateaus


def spotting_postprocess_v3(
    per_frame_score: np.ndarray,
    k_p: int,
    p: float = 0.55,
    extend_before: int = 10,
    extend_after: int = 60,
    max_duration_sec: float = 1.0,
    fps: int = 200,
    pre_smoothed: bool = False,
) -> List[Interval]:
    """非对称扩展后处理，兼容平滑与不平滑两种场景。

    背景：模型以窗口最后一帧为基准，分数峰值落在微表情 onset~apex 附近。
    预测区间应向后（offset 方向）多扩展，向前（onset 方向）少扩展。

    两种锚点策略：
      - 已平滑（pre_smoothed=True）：用 find_peaks 找单一尖峰，
        以峰值帧为锚点做非对称扩展。
      - 未平滑（pre_smoothed=False）：原始分数曲线可能出现连续
        平顶（多帧并列最大值），改为找超阈值段内的最高分连续区间，
        以该区间的左端点向前扩展 extend_before，右端点向后扩展
        extend_after。

    流程：
      1. （可选 smooth）+ Moilanen 阈值
      2. 定位锚点区间 [peak_s, peak_e]：
           平滑  → find_peaks，peak_s = peak_e = peak
           未平滑 → 最高分平顶区间的两端
      3. 非对称扩展：
           onset  = peak_s - extend_before
           offset = peak_e + extend_after
      4. 合并重叠区间
      5. 过滤超长区间

    Args:
        per_frame_score : 帧级检测分数，shape=(N,)
        k_p             : 峰值最小间距 / 合并间隙阈值
        p               : Moilanen 阈值参数
        extend_before   : 锚点左端向前扩展帧数
        extend_after    : 锚点右端向后扩展帧数
        max_duration_sec: 最大区间时长（秒），超长区间被过滤
        fps             : 帧率
        pre_smoothed    : True → 已外部平滑，跳过内部 smooth，使用峰值锚点；
                          False → 使用原始分数，使用平顶区间锚点
    """
    score = per_frame_score.astype(np.float32)
    n     = len(score)

    if pre_smoothed:
        # ── 已平滑：用 find_peaks 找尖峰，peak_s == peak_e ──────────────
        thr    = moilanen_threshold(score, p=p)
        peaks, _ = find_peaks(score, height=thr, distance=k_p)
        if len(peaks) == 0:
            return []
        anchors: List[Tuple[int, int]] = [(pk, pk) for pk in peaks.tolist()]
    else:
        # ── 未平滑：找超阈值段内最高分平顶区间 ──────────────────────────
        thr     = moilanen_threshold(score, p=p)
        anchors = _find_plateau_intervals(score, thr, k_p)
        if not anchors:
            return []

    # 非对称扩展
    expanded: List[Interval] = []
    for peak_s, peak_e in anchors:
        onset  = max(0,     peak_s - extend_before)
        offset = min(n - 1, peak_e + extend_after)
        expanded.append(Interval(onset=onset, offset=offset))

    # 合并重叠区间或间隔 < k_p 的区间
    expanded.sort(key=lambda x: x.onset)
    merged = [expanded[0]]
    for itv in expanded[1:]:
        if itv.onset <= merged[-1].offset + k_p:
            merged[-1] = Interval(
                onset=merged[-1].onset,
                offset=max(merged[-1].offset, itv.offset),
            )
        else:
            merged.append(itv)

    # 过滤超长区间
    max_frames = int(max_duration_sec * fps)
    return [itv for itv in merged if (itv.offset - itv.onset + 1) <= max_frames]


def spotting_postprocess_v2(
    per_frame_score: np.ndarray,
    k_p: int,
    p: float = 0.55,
    max_duration_sec: float = 1.0,
    fps: int = 200,
    extend_ratio: float = 1.0,
    pre_smoothed: bool = False,  # 若为 True，跳过内部 smooth（外部已 smooth）
) -> List[Interval]:
    """改进版后处理：对超阈值区间进行扩展（而不是只用峰值点）
    
    流程：
    1. smooth（可跳过，若 pre_smoothed=True）+ threshold
    2. 找到所有 score > threshold 的连续区间
    3. 对每个区间向前后扩展 k_p * extend_ratio 帧
    4. 合并重叠的区间
    5. 过滤掉过长的区间（减少假阳性）
    
    Args:
        per_frame_score: 帧级score数组
        k_p: 峰值扩展参数
        p: Moilanen阈值参数
        max_duration_sec: 最大区间长度（秒），超过此长度的区间被舍弃
        fps: 帧率，用于计算最大帧数
        extend_ratio: 扩展比例，实际扩展 = k_p * extend_ratio（例如0.5表示扩展±k_p/2）
        pre_smoothed: 若为 True 则跳过内部 smooth，适用于外部已做过 smooth 的场景
    
    优势：利用了所有超阈值的帧信息，而不只是峰值点
    """
    if pre_smoothed:
        score_sm = per_frame_score.astype(np.float32)
    else:
        score_sm = smooth(per_frame_score.astype(np.float32), k_p * 2)
    thr = moilanen_threshold(score_sm, p=p)
    
    # 找到所有超阈值的帧
    above_threshold = score_sm > thr
    
    if not above_threshold.any():
        return []
    
    # 找连续的超阈值区间
    intervals: List[Interval] = []
    start = None
    
    for i in range(len(above_threshold)):
        if above_threshold[i] and start is None:
            # 新区间开始
            start = i
        elif not above_threshold[i] and start is not None:
            # 区间结束
            intervals.append(Interval(onset=start, offset=i - 1))
            start = None
    
    # 处理最后一个区间
    if start is not None:
        intervals.append(Interval(onset=start, offset=len(above_threshold) - 1))
    
    # 对每个区间扩展 ±(k_p * extend_ratio)
    extend_frames = int(k_p * extend_ratio)
    expanded: List[Interval] = []
    for itv in intervals:
        expanded.append(Interval(
            onset=max(0, itv.onset - extend_frames),
            offset=min(len(per_frame_score) - 1, itv.offset + extend_frames)
        ))
    
    # 合并重叠的区间
    if not expanded:
        return []
    
    expanded.sort(key=lambda x: x.onset)
    merged = [expanded[0]]
    
    for itv in expanded[1:]:
        if itv.onset <= merged[-1].offset + 1:  # 有重叠或相邻
            merged[-1] = Interval(
                onset=merged[-1].onset,
                offset=max(merged[-1].offset, itv.offset)
            )
        else:
            merged.append(itv)
    
    # 过滤掉过长的区间（减少假阳性）
    max_frames = int(max_duration_sec * fps)
    filtered = []
    for itv in merged:
        duration = itv.offset - itv.onset + 1
        if duration <= max_frames:
            filtered.append(itv)
    
    return filtered


def to_map_format_preds(pred_intervals: List[Interval], confidence: float = 1.0) -> np.ndarray:
    """对齐 MeanAveragePrecision2d.add 的 preds 形状: (N, 7)

    preds: [xmin, ymin, xmax, ymax, class_id, confidence, peak]
    注意：把时间区间伪装成 2D 框，y 方向设为 [0,1] 以保证面积非零
    """
    rows = []
    for itv in pred_intervals:
        onset = int(max(0, itv.onset))
        offset = int(max(0, itv.offset))
        peak = int(max(0, (onset + offset) // 2))
        rows.append([onset, 0, offset, 1, 0, float(confidence), peak])  # ymax=1
    if not rows:
        return np.empty((0, 7), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def to_map_format_gt(gt_intervals: List[Interval]) -> np.ndarray:
    """对齐 MeanAveragePrecision2d.add 的 gt 形状: (M, 8)

    gt: [xmin, ymin, xmax, ymax, class_id, difficult, crowd, apex]
    注意：把时间区间伪装成 2D 框，y 方向设为 [0,1] 以保证面积非零
    """
    rows = []
    for itv in gt_intervals:
        onset = int(max(0, itv.onset))
        offset = int(max(0, itv.offset))
        apex = int(max(0, (onset + offset) // 2))
        rows.append([onset, 0, offset, 1, 0, 0, 0, apex])  # ymax=1
    if not rows:
        return np.empty((0, 8), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def eval_iou_map(
    pred_by_video: Dict[str, List[Interval]],
    gt_by_video: Dict[str, List[Interval]],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    metric = MeanAveragePrecision2d(num_classes=1)

    # img_id 在这个实现里就是 add 的调用顺序（每个视频一个 img）
    for video_name in sorted(set(gt_by_video.keys()) | set(pred_by_video.keys())):
        preds = to_map_format_preds(pred_by_video.get(video_name, []), confidence=1.0)
        gt = to_map_format_gt(gt_by_video.get(video_name, []))
        metric.add(preds, gt)

    val = metric.value(iou_thresholds=[iou_threshold])

    tp = int(np.sum(val[iou_threshold][0]["tp"]))
    fp = int(np.sum(val[iou_threshold][0]["fp"]))
    total_gt = int(sum(len(v) for v in gt_by_video.values()))
    fn = int(total_gt - tp)

    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(total_gt, 1))
    f1 = float(2 * precision * recall / max(precision + recall, 1e-12))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map": float(val["mAP"]),
    }


def eval_with_overlap(
    pred_by_video: Dict[str, List[Interval]],
    gt_by_video: Dict[str, List[Interval]],
    gt_typed_by_video: Optional[Dict] = None,          # {vname: [TypedInterval]}
    cls_probs_by_video: Optional[Dict] = None,          # {vname: (cls_probs, frame_offset)}
) -> Dict[str, float]:
    """有重叠即 TP（贪心匹配，优先选重叠帧数最多的对应），同时记录每个 TP 的 IoU。

    当传入 gt_typed_by_video 和 cls_probs_by_video 时，额外计算 TP 样本的情绪识别 F1。

    Returns:
        metrics: {tp, fp, fn, precision, recall, f1, mean_iou[, emotion_*]}
    """
    tp, fp, fn = 0, 0, 0
    iou_list = []
    emotion_pairs: List[Tuple[int, int]] = []   # (gt_cls, pred_cls)

    for vname, gt_list in gt_by_video.items():
        pred_list = pred_by_video.get(vname, [])
        matched_gt   = set()
        matched_pred = set()
        pairs = []
        for gi, g in enumerate(gt_list):
            for pi, p_ in enumerate(pred_list):
                inter_s = max(g.onset, p_.onset)
                inter_e = min(g.offset, p_.offset)
                if inter_s <= inter_e:
                    inter = inter_e - inter_s + 1
                    union = (g.offset - g.onset + 1) + (p_.offset - p_.onset + 1) - inter
                    iou = inter / union if union > 0 else 0.0
                    pairs.append((inter, iou, gi, pi))
        pairs.sort(key=lambda x: -x[0])  # 按重叠帧数降序贪心
        for inter, iou, gi, pi in pairs:
            if gi not in matched_gt and pi not in matched_pred:
                matched_gt.add(gi)
                matched_pred.add(pi)
                iou_list.append(iou)
                # 情绪识别：对应上的 TP 匹配
                _collect_emotion_pair(
                    vname, gi, pi, gt_typed_by_video, pred_list, cls_probs_by_video, emotion_pairs,
                    gt_plain_list=gt_list,
                )
        tp += len(matched_gt)
        fp += len(pred_list) - len(matched_pred)
        fn += len(gt_list)   - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou  = float(np.mean(iou_list)) if iou_list else 0.0
    result = dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1, mean_iou=mean_iou)
    if gt_typed_by_video is not None:
        result.update(_emotion_f1_from_pairs(emotion_pairs))
    return result


def filter_neutral_intervals(
    pred_intervals: List[Interval],
    cls_probs: np.ndarray,          # shape=(N_frames, C)  帧级 cls softmax 概率（局部坐标）
    neutral_class_idx: int,         # 中立类的 class index（通常是最后一类）
    frame_offset: int = 0,          # 若 pred_intervals 为全局坐标，传入 frame_offset 做偏移
) -> List[Interval]:
    """过滤掉预测区间内分类概率峰值最大类别为"中性"的区间。

    对每个 pred 区间：
      1. 取区间内所有帧对应的 cls_probs，计算各类别的逐帧最大概率（max pooling）
      2. 若最大概率最突出的类别（argmax）== neutral_class_idx → 剔除
      3. 否则保留

    Args:
        pred_intervals   : 预测区间列表，onset/offset 可为局部或全局坐标
        cls_probs        : 帧级 softmax 概率，shape=(N_frames, C)，局部坐标
        neutral_class_idx: 中性类的索引（通常为最后一类）
        frame_offset     : pred_intervals 为全局坐标时减去此偏移，转为局部坐标；
                           局部坐标时保持默认值 0
    """
    if cls_probs is None or cls_probs.ndim != 2 or len(pred_intervals) == 0:
        return pred_intervals

    n_frames = cls_probs.shape[0]
    kept = []
    for itv in pred_intervals:
        # 转为局部坐标（cls_probs 始终是局部坐标索引）
        local_s = max(0, itv.onset - frame_offset)
        local_e = min(n_frames - 1, itv.offset - frame_offset)
        if local_e < local_s:
            # 区间超出帧范围，保守保留
            kept.append(itv)
            continue
        # 区间内所有帧的 cls 概率取逐帧最大值（max pooling），argmax 为最突出的情绪类别
        avg_cls = cls_probs[local_s : local_e + 1].max(axis=0)   # shape=(C,)
        if int(avg_cls.argmax()) != neutral_class_idx:
            kept.append(itv)
        # else: 均值概率最大类为 neutral → 视为中性区间，剔除
    return kept


def filter_neutral_intervals_oracle(
    pred_intervals: List[Interval],
    cls_probs: np.ndarray,          # shape=(N_frames, C)  帧级 cls softmax 概率（局部坐标）
    gt_intervals: List[Interval],   # 该视频的微表情 GT 区间（全局坐标）
    neutral_class_idx: int,         # 中立类的 class index
    frame_offset: int = 0,
    iou_threshold: float = 0.5,
) -> List[Interval]:
    """后验 oracle cls 过滤：仅剔除"情绪预测为 neutral 且定位结果为 FP"的预测区间。

    逻辑：
      - 若区间情绪不是 neutral → 无论定位对错，保留（不做额外过滤）
      - 若区间情绪是 neutral：
          * 与任意 GT 区间 IoU >= iou_threshold → TP，保留
          * 否则 → FP，剔除

    这是一个 oracle（上界）实验：利用 GT 信息后验校正，评估"理想 cls 过滤"的
    性能上界。不可用于真实部署，仅用于消融研究。

    Args:
        pred_intervals   : 预测区间列表（全局坐标）
        cls_probs        : 帧级 softmax 概率，shape=(N_frames, C)，局部坐标
        gt_intervals     : 微表情 GT 区间列表（全局坐标）
        neutral_class_idx: 中性类的索引（通常为最后一类）
        frame_offset     : 用于将全局坐标转为局部坐标的偏移量
        iou_threshold    : IoU 阈值，与 eval_iou05 保持一致，默认 0.5
    """
    if cls_probs is None or cls_probs.ndim != 2 or len(pred_intervals) == 0:
        return pred_intervals

    n_frames = cls_probs.shape[0]
    kept = []
    for itv in pred_intervals:
        # 转为局部坐标
        local_s = max(0, itv.onset - frame_offset)
        local_e = min(n_frames - 1, itv.offset - frame_offset)
        if local_e < local_s:
            kept.append(itv)
            continue

        # 判断情绪是否为 neutral
        seg_cls = cls_probs[local_s : local_e + 1].max(axis=0)  # (C,)
        is_neutral = (int(seg_cls.argmax()) == neutral_class_idx)

        if not is_neutral:
            # 非 neutral 区间：直接保留
            kept.append(itv)
        else:
            # neutral 区间：检查是否与任意 GT 有 IoU >= threshold（即 TP）
            is_tp = any(_iou(itv, g) >= iou_threshold for g in gt_intervals)
            if is_tp:
                kept.append(itv)
            # else: neutral 且 FP → 剔除
    return kept


# SAMM-LV GT emotion → 模型 cls 类别索引（0=positive,1=negative,2=surprise,3=others,4=neutral）
SAMMLV_EMOTION_TO_CLS: Dict[str, int] = {
    'Happiness': 0, 'Surprise': 2,
    'Anger': 1, 'Contempt': 1, 'Disgust': 1, 'Fear': 1, 'Sadness': 1,
    'Other': 3,
}
CLS_IDX_NAMES = ['positive', 'negative', 'surprise', 'others', 'neutral']


def _emotion_f1_from_pairs(pairs: list) -> Dict:
    """给定 [(gt_cls, pred_cls), ...] 计算情绪识别 accuracy 和 macro-F1。

    macro-F1：对 GT 中实际出现的每个类别单独计算 F1，再取算术平均。
    per_class 保留各类 P/R/F1 以便分析。
    """
    if not pairs:
        return dict(emotion_acc=0.0, emotion_f1=0.0, emotion_n=0,
                    emotion_per_class={}, emotion_confusion=[])
    gt_arr   = np.array([p[0] for p in pairs], dtype=np.int32)
    pred_arr = np.array([p[1] for p in pairs], dtype=np.int32)
    acc = float((gt_arr == pred_arr).mean())
    f1s = []
    per_cls: Dict[str, Dict] = {}
    for c in sorted(set(gt_arr.tolist())):
        tp_c = int(((gt_arr == c) & (pred_arr == c)).sum())
        fp_c = int(((gt_arr != c) & (pred_arr == c)).sum())
        fn_c = int(((gt_arr == c) & (pred_arr != c)).sum())
        p_c  = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        r_c  = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        f_c  = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
        name = CLS_IDX_NAMES[c] if c < len(CLS_IDX_NAMES) else str(c)
        per_cls[name] = dict(precision=round(p_c, 4), recall=round(r_c, 4),
                             f1=round(f_c, 4), support=int((gt_arr == c).sum()))
        f1s.append(f_c)
    from collections import Counter
    confusion = [
        {'gt':   CLS_IDX_NAMES[g] if g < len(CLS_IDX_NAMES) else str(g),
         'pred': CLS_IDX_NAMES[p] if p < len(CLS_IDX_NAMES) else str(p),
         'count': cnt}
        for (g, p), cnt in Counter(zip(gt_arr.tolist(), pred_arr.tolist())).items()
    ]
    confusion.sort(key=lambda x: -x['count'])
    return dict(
        emotion_acc=round(acc, 4),
        emotion_f1=round(float(np.mean(f1s)), 4),   # macro-F1
        emotion_n=len(pairs),
        emotion_per_class=per_cls,
        emotion_confusion=confusion,
    )


def _collect_emotion_pair(
    vname: str,
    gi: int,
    pi: int,
    gt_typed_by_video: Optional[Dict],
    pred_list: List[Interval],
    cls_probs_by_video: Optional[Dict],
    out_pairs: list,
    gt_plain_list: Optional[List] = None,   # 传入 eval 函数里用到的 gt_list（普通 Interval）
) -> None:
    """在 TP 匹配时，收集 (gt_cls, pred_cls) 对用于情绪识别评估。"""
    if gt_typed_by_video is None or cls_probs_by_video is None:
        return
    gt_typed_list = gt_typed_by_video.get(vname)
    score_data    = cls_probs_by_video.get(vname)
    if gt_typed_list is None or score_data is None:
        return

    # 用 onset/offset 匹配找到对应的 TypedInterval（因为 plain 和 typed 列表可能不等长）
    gt_typed = None
    if gt_plain_list is not None and gi < len(gt_plain_list):
        plain = gt_plain_list[gi]
        for t in gt_typed_list:
            if t.onset == plain.onset and t.offset == plain.offset:
                gt_typed = t
                break
    if gt_typed is None:
        # fallback：直接用索引
        if gi < len(gt_typed_list):
            gt_typed = gt_typed_list[gi]
        else:
            return

    gt_cls = SAMMLV_EMOTION_TO_CLS.get(getattr(gt_typed, 'emotion', None))
    if gt_cls is None:
        return
    cls_probs, frame_offset = score_data
    if cls_probs is None or cls_probs.ndim != 2:
        return
    n_frames = cls_probs.shape[0]
    n_emo    = cls_probs.shape[1] - 1   # 去掉 neutral 类
    if n_emo <= 0:
        return
    p_itv   = pred_list[pi]
    local_s = max(0, p_itv.onset  - frame_offset)
    local_e = min(n_frames - 1, p_itv.offset - frame_offset)
    if local_s > local_e:
        return
    seg      = cls_probs[local_s : local_e + 1, :n_emo]   # (T, n_emo)
    pred_cls = int(seg.max(axis=0).argmax())
    out_pairs.append((gt_cls, pred_cls))


def _iou(a: Interval, b: Interval) -> float:
    """计算两个区间的 IoU。"""
    inter_s = max(a.onset,  b.onset)
    inter_e = min(a.offset, b.offset)
    if inter_s > inter_e:
        return 0.0
    inter = inter_e - inter_s + 1
    union = (a.offset - a.onset + 1) + (b.offset - b.onset + 1) - inter
    return inter / union if union > 0 else 0.0


def filter_macro_only_intervals(
    pred_intervals: List[Interval],
    micro_gt: List[Interval],
    macro_gt: List[Interval],
) -> List[Interval]:
    """过滤掉「只命中宏表情、没有命中微表情」的预测区间。

    保留条件（满足其中一个即保留）：
      - 与任意微表情 GT 有交叉（onset <= offset 重叠）→ 保留
      - 与所有宏表情 GT 都没有交叉 → 保留（普通误检，不处理）

    过滤条件（同时满足）：
      - 与某个宏表情 GT 有交叉
      - 与所有微表情 GT 都没有交叉
      → 视为"检测到宏表情"，丢弃

    Args:
        pred_intervals: 预测区间列表（全局坐标）
        micro_gt      : 微表情 GT 列表（全局坐标）
        macro_gt      : 宏表情 GT 列表（全局坐标）
    """
    def _has_overlap(a: Interval, b: Interval) -> bool:
        return a.onset <= b.offset and b.onset <= a.offset

    kept = []
    for p in pred_intervals:
        hits_micro = any(_has_overlap(p, g) for g in micro_gt)
        if hits_micro:
            kept.append(p)
            continue
        hits_macro = any(_has_overlap(p, m) for m in macro_gt)
        if hits_macro:
            pass   # 只命中宏表情 → 过滤
        else:
            kept.append(p)   # 普通误检，保留
    return kept


def eval_iou05(
    pred_by_video: Dict[str, List[Interval]],
    gt_by_video: Dict[str, List[Interval]],
    macro_gt_by_video: Optional[Dict[str, List[Interval]]] = None,
    iou_threshold: float = 0.5,
    gt_typed_by_video: Optional[Dict] = None,      # {vname: [TypedInterval]}
    cls_probs_by_video: Optional[Dict] = None,     # {vname: (cls_probs, frame_offset)}
) -> Dict[str, float]:
    """严格评估：IoU >= iou_threshold 才算 TP（贪心匹配，优先选 IoU 最高的对应）。

    宏表情豁免逻辑（当 macro_gt_by_video 不为 None 时启用）：
      若某个预测区间未能与任何微表情 GT 匹配（本应计 FP），
      但它与某个宏表情 GT 的 IoU >= iou_threshold，
      则该预测视为"命中宏表情"，不计入 FP（也不计入 TP/FN）。

    当传入 gt_typed_by_video 和 cls_probs_by_video 时，额外计算 TP 样本的情绪识别 F1。

    Returns:
        metrics: {tp, fp, fn, fp_macro, precision, recall, f1, mean_iou[, emotion_*]}
          fp_macro: 被宏表情豁免而不计入 FP 的预测数量
    """
    tp, fp, fn = 0, 0, 0
    fp_macro   = 0
    iou_list   = []
    emotion_pairs: List[Tuple[int, int]] = []

    for vname, gt_list in gt_by_video.items():
        pred_list  = pred_by_video.get(vname, [])
        macro_list = (macro_gt_by_video or {}).get(vname, [])

        matched_gt   = set()
        matched_pred = set()

        # ── 第一步：微表情匹配（IoU >= threshold，贪心取最高） ──────────
        pairs = []
        for gi, g in enumerate(gt_list):
            for pi, p_ in enumerate(pred_list):
                iou = _iou(g, p_)
                if iou >= iou_threshold:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda x: -x[0])
        for iou, gi, pi in pairs:
            if gi not in matched_gt and pi not in matched_pred:
                matched_gt.add(gi)
                matched_pred.add(pi)
                iou_list.append(iou)
                _collect_emotion_pair(
                    vname, gi, pi, gt_typed_by_video, pred_list, cls_probs_by_video, emotion_pairs,
                    gt_plain_list=gt_list,
                )

        tp += len(matched_gt)
        fn += len(gt_list) - len(matched_gt)

        # ── 第二步：统计未匹配预测的 FP，豁免命中宏表情的预测 ──────────
        for pi, p_ in enumerate(pred_list):
            if pi in matched_pred:
                continue
            if macro_list and any(_iou(p_, m) >= iou_threshold for m in macro_list):
                fp_macro += 1
            else:
                fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou  = float(np.mean(iou_list)) if iou_list else 0.0
    result = dict(
        tp=tp, fp=fp, fn=fn, fp_macro=fp_macro,
        precision=precision, recall=recall, f1=f1, mean_iou=mean_iou,
    )
    if gt_typed_by_video is not None:
        result.update(_emotion_f1_from_pairs(emotion_pairs))
    return result
