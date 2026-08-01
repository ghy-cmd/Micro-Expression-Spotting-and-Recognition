"""detection/sammlv_gt.py

从 SAMM-LV 官方长视频标注中读取 spotting GT 区间。

标注来源：
- annotations/SAMM_LongVideos_V3_Release.xlsx: 提供 Onset/Apex/Offset/Type（含 Macro/Other）

注意：spotting 任务只关心是否发生了微表情事件（Type 字段），不关心情绪类别。
过滤逻辑与 casme3lv_gt.py 完全对称：只过滤 Macro，保留所有 Micro（含 Other 情绪类别）。

输出统一为 0-based 帧索引（与 ME-TST 的实现一致）。
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from detection.spotting_eval import Interval

INTERVAL_ANNOTATION_FILE = 'annotations/SAMM_LongVideos_V3_Release.xlsx'


def load_sammlv_micro_gt_intervals(
    data_root: str = "datasets",
    processed_root: str = "data/processed",
) -> Dict[str, List[Interval]]:
    """读取每个 video 的 micro-expression GT 区间（仅过滤 Macro，与 casme3lv_gt.py 一致）。

    spotting 任务只关心是否发生了微表情事件（Type 字段），不关心情绪类别，
    因此 Other、NoLabel 等情绪标注不影响 GT 区间的纳入。

    Returns:
        gt_by_video: {video_name: [Interval(onset, offset), ...]}
            其中 onset/offset 为 0-based、inclusive。
    """
    df_intervals = pd.read_excel(INTERVAL_ANNOTATION_FILE, header=9)
    df_intervals.columns = df_intervals.columns.str.strip()

    gt_by_video: Dict[str, List[Interval]] = {}

    for _, row in df_intervals.iterrows():
        # 直接按 Type 字段过滤：只保留 Micro，过滤 Macro
        # 与 casme3lv_gt.py 的 'micro' not in expr_type.lower() 逻辑完全对称
        type_str = str(row.get('Type', '')).strip()
        if 'micro' not in type_str.lower():
            continue

        # 提取 subject / video_name
        # subject 补零到 3 位，video_name = "{subject}_{clip_id}"，如 "006_1"
        subject = str(row['Subject']).strip().zfill(3)
        filename = str(row['Filename']).strip()
        parts = filename.split('_')
        video_name = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else filename

        try:
            onset_1b  = int(row['Onset'])
            offset_1b = int(row['Offset'])
        except (ValueError, TypeError):
            continue

        if onset_1b <= 0 or offset_1b <= 0:
            continue

        # 转 0-based（SAMM-LV 标注为 1-based）
        onset  = onset_1b - 1
        offset = offset_1b - 1

        gt_by_video.setdefault(video_name, []).append(Interval(onset=onset, offset=offset))

    # 按 onset 排序
    for v in gt_by_video:
        gt_by_video[v].sort(key=lambda x: (x.onset, x.offset))

    return gt_by_video
