"""detection/sammlv_gt_all.py

读取 SAMM-LV 长视频标注的所有事件区间，并按类型/情绪做分类。

来源：
- annotations/SAMM_LongVideos_V3_Release.xlsx: Onset/Apex/Offset/Type
- annotations/SAMM_Micro_FACS_Codes_v2.xlsx: micro-expression 的 Estimated Emotion

输出全部统一为 0-based, inclusive。

返回结构：
{
  video_name: {
    'micro': [Interval, ...],
    'macro': [Interval, ...],
    'other': [Interval, ...],      # emotion=='Other'
    'nolabel': [Interval, ...],    # emotion=='NoLabel'
    'all': [TypedInterval, ...],   # 可选：全量
  }
}

注意：
- Macro 通常没有情绪标注（emotion_map 不一定覆盖），这里 emotion 默认为 'Macro'
- 这里的 other/nolabel 是针对 micro-expression 行中 emotion_map 的结果
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal

import pandas as pd

from scripts.processors.sammlv_processor import SAMMLVProcessor


@dataclass
class Interval:
    onset: int
    offset: int


@dataclass
class TypedInterval(Interval):
    kind: Literal['micro', 'macro', 'other', 'nolabel']
    emotion: str


def load_sammlv_all_gt_intervals(
    data_root: str = 'datasets',
    processed_root: str = 'data/processed',
) -> Dict[str, Dict[str, List[TypedInterval]]]:
    processor = SAMMLVProcessor(data_root=data_root, output_root=processed_root)

    # interval annotation
    df_intervals = pd.read_excel(processor.interval_annotation_file, header=9)
    df_intervals.columns = df_intervals.columns.str.strip()

    # emotion map
    df_emotions_raw = pd.read_excel(processor.emotion_annotation_file, header=12)
    actual_columns = df_emotions_raw.iloc[0].tolist()
    df_emotions = df_emotions_raw.iloc[1:].reset_index(drop=True)
    df_emotions.columns = actual_columns
    df_emotions.columns = df_emotions.columns.str.strip()

    emotion_map = {}
    for _, r in df_emotions.iterrows():
        subject = str(r['Subject']).strip().zfill(3)
        filename = str(r['Filename']).strip()
        emotion = str(r['Estimated Emotion']).strip()
        emotion_map[f"{subject}_{filename}"] = emotion

    out: Dict[str, Dict[str, List[TypedInterval]]] = {}

    def _add(video_name: str, item: TypedInterval):
        if video_name not in out:
            out[video_name] = {'micro': [], 'macro': [], 'other': [], 'nolabel': [], 'all': []}
        out[video_name][item.kind].append(item)
        out[video_name]['all'].append(item)

    for idx, row in df_intervals.iterrows():
        ann = processor._parse_micro_expression_row(row, idx, emotion_map)

        video_name = ann['video_name']
        onset_0b = int(ann['_onset_frame']) - 1
        offset_0b = int(ann['_offset_frame']) - 1

        typ = str(ann.get('_type', '')).strip()
        emo = str(ann.get('emotion', 'NoLabel')).strip()

        if typ == 'Macro':
            _add(video_name, TypedInterval(onset_0b, offset_0b, kind='macro', emotion='Macro'))
        else:
            # 非Macro都视为 micro 类条目（原表里一般是 Micro - 1/2, Micro - 2/2）
            if emo == 'Other':
                kind = 'other'
            elif emo == 'NoLabel':
                kind = 'nolabel'
            else:
                kind = 'micro'
            _add(video_name, TypedInterval(onset_0b, offset_0b, kind=kind, emotion=emo))

    # sort
    for v in out:
        for k in out[v]:
            out[v][k].sort(key=lambda x: (x.onset, x.offset))

    return out
