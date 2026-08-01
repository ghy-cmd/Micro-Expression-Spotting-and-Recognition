"""detection/casme3lv_gt.py

从 CASME3 Long Video 官方标注中读取 micro-expression spotting GT 区间。

标注来源：
  - annotations/CAS(ME)3_part_A_v2.xls
      列：Subject, Filename, Onset, Apex, Offset, AU, Expression type, Objective class
      Expression type: 'Micro-expression' / 'Macro-expression'
      Objective class: I~VII（CASME3 情绪编码，见下表）

帧号说明（重要）：
  xls 里的 Onset/Offset 是 JpgIndex，即对应 {onset}.jpg / {offset}.jpg 文件名。
  与情绪标注 xlsx 中完全一致（两者都是 JpgIndex）。
  因此帧号直接使用，无需 ±1 转换。

输出格式与 SAMM-LV 保持一致：
  - key:   video_name = "{subject}_{video_id}"，例如 "spNO.1_a"
  - value: [Interval(onset, offset), ...]，以 JpgIndex 为单位（即裁剪帧目录中的文件名数字）

CASME3 Objective class → emotion 映射（参考官方 README）：
  I   = Happiness  → positive
  II  = Surprise   → surprise
  III = Others     → others
  IV  = Repression → negative
  V   = Disgust    → negative
  VI  = Fear       → negative
  VII = Contempt   → others
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple

import xlrd

from detection.spotting_eval import Interval


# ── 情绪映射 ──────────────────────────────────────────────────────────────
# Objective class (罗马数字) → 与模型输出对应的情绪字符串
# 与 SAMMLV_EMOTION_TO_CLS 的 key 保持语义一致
CASME3LV_OBJCLS_TO_EMOTION: Dict[str, str] = {
    "I":   "positive",
    "II":  "surprise",
    "III": "others",
    "IV":  "negative",
    "V":   "negative",
    "VI":  "negative",
    "VII": "others",
}


class TypedInterval(NamedTuple):
    """带情绪标签的区间（与 sammlv_gt_all.py 中的 TypedInterval 对齐）。"""
    onset:   int
    offset:  int
    emotion: Optional[str] = None   # e.g. 'positive', 'surprise', 'others', 'negative'


def load_casme3lv_micro_gt_intervals(
    data_root: str = "datasets",
    processed_root: str = "data/processed",
) -> Dict[str, List[Interval]]:
    """读取每个 video 的 micro-expression GT 区间（已过滤 Macro）。

    Args:
        data_root:      原始数据根目录（本函数只读标注文件，不访问视频帧）
        processed_root: 预处理输出目录（保留参数，与 SAMM-LV 接口对称；本函数暂不使用）

    Returns:
        gt_by_video: {video_name: [Interval(onset, offset), ...]}
            onset/offset 为 0-based（JpgIndex - 1），与推理侧 infer_video_sliding_window_scores 的坐标系一致。
    """
    typed = load_casme3lv_micro_gt_typed(data_root=data_root, processed_root=processed_root)
    return {
        v: [Interval(onset=t.onset, offset=t.offset) for t in itvs]
        for v, itvs in typed.items()
    }


def load_casme3lv_micro_gt_typed(
    data_root: str = "datasets",
    processed_root: str = "data/processed",
) -> Dict[str, List[TypedInterval]]:
    """读取带情绪标签的 GT 区间。

    Returns:
        {video_name: [TypedInterval(onset, offset, emotion), ...]}
    """
    annotation_file = "annotations/CAS(ME)3_part_A_v2.xls"

    wb = xlrd.open_workbook(annotation_file)
    ws = wb.sheet_by_index(0)
    headers = [str(c).strip() for c in ws.row_values(0)]

    gt_by_video: Dict[str, List[TypedInterval]] = {}

    for i in range(1, ws.nrows):
        row_vals = ws.row_values(i)
        row = dict(zip(headers, row_vals))

        expr_type = str(row.get('Expression type', '')).strip()

        # 只保留 Micro-expression，过滤 Macro
        if 'micro' not in expr_type.lower():
            continue

        subject  = str(row.get('Subject',  '')).strip()   # e.g. 'spNO.1'
        video_id = str(row.get('Filename', '')).strip()   # e.g. 'a'

        try:
            onset_1b  = int(float(row.get('Onset',  0)))
            offset_1b = int(float(row.get('Offset', 0)))
        except (ValueError, TypeError):
            continue

        if onset_1b <= 0 or offset_1b <= 0:
            continue

        video_key = f"{subject}_{video_id}"   # 'spNO.1_a'

        # 转 0-based：与推理侧 infer_video_sliding_window_scores 保持一致
        onset  = onset_1b  - 1
        offset = offset_1b - 1

        # 情绪标签
        obj_cls = str(row.get('Objective class', '')).strip()
        emotion = CASME3LV_OBJCLS_TO_EMOTION.get(obj_cls)   # None 表示未知

        gt_by_video.setdefault(video_key, []).append(
            TypedInterval(onset=onset, offset=offset, emotion=emotion)
        )

    # 按 onset 排序
    for v in gt_by_video:
        gt_by_video[v].sort(key=lambda x: (x.onset, x.offset))

    return gt_by_video


def scan_video_frame_ranges_from_annotation(
    data_root: str = "datasets",
    processed_root: str = "data/processed",
) -> Dict[str, "VideoFrameRange"]:
    """从标注文件推算每个视频的帧范围（不依赖裁剪帧目录）。

    用标注里所有行（包括 Macro）的 Onset/Offset 聚合 min/max，
    作为该视频的有效帧范围估算。

    Returns:
        {video_name: VideoFrameRange(first_frame, last_frame)}
        帧号为 0-based（JpgIndex - 1）。
    """
    from detection.sammlv_longvideo_infer import VideoFrameRange

    annotation_file = "annotations/CAS(ME)3_part_A_v2.xls"
    wb = xlrd.open_workbook(annotation_file)
    ws = wb.sheet_by_index(0)
    headers = [str(c).strip() for c in ws.row_values(0)]

    # {video_key: [frame_idx, ...]}
    frame_map: Dict[str, List[int]] = {}

    for i in range(1, ws.nrows):
        row = dict(zip(headers, ws.row_values(i)))
        subject  = str(row.get('Subject',  '')).strip()
        video_id = str(row.get('Filename', '')).strip()
        if not subject or not video_id:
            continue
        try:
            onset_1b  = int(float(row.get('Onset',  0)))
            offset_1b = int(float(row.get('Offset', 0)))
        except (ValueError, TypeError):
            continue
        if onset_1b <= 0 or offset_1b <= 0:
            continue
        video_key = f"{subject}_{video_id}"
        frame_map.setdefault(video_key, [])
        frame_map[video_key].append(onset_1b - 1)
        frame_map[video_key].append(offset_1b - 1)

    return {
        vk: VideoFrameRange(first_frame=min(frames), last_frame=max(frames))
        for vk, frames in frame_map.items()
    }
