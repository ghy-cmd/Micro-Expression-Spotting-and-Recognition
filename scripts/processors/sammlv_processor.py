"""
SAMM-LV数据集处理器
处理SAMM Long Videos数据集，生成4分类标注（3种微表情+1种中性）
"""

import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
from collections import Counter
from natsort import natsorted

from scripts.processors.base_processor import BaseProcessor
from scripts.utils.face_cropper import FaceCropper


class SAMMLVProcessor(BaseProcessor):
    """SAMM Long Videos数据集处理器"""
    
    # 4分类标签映射（与 ME-TST 对齐）
    # 0=positive, 1=negative, 2=surprise, 3=others
    # neutral_in_classification=False → 4分类（neutral 只参与检测损失）
    # neutral_in_classification=True  → 5分类（neutral 作为第4类参与分类）
    LABEL_SET_3 = {
        'Anger': 1,        # negative
        'Contempt': 1,     # negative
        'Disgust': 1,      # negative
        'Fear': 1,         # negative
        'Happiness': 0,    # positive
        'Sadness': 1,      # negative
        'Surprise': 2,     # surprise
        'Other': 3,        # others（ME-TST 第4类，不再排除）
    }
    
    # 4分类标签映射（3种微表情+1种中性）
    LABEL_SET_4 = {
        'positive': 0,
        'negative': 1,
        'surprise': 2,
        'neutral': 3,  # 中性表情（neutral_in_classification=True 时作为第4类）
    }
    
    def __init__(self, data_root: str, output_root: str, num_workers: int = 4):
        super().__init__(data_root, output_root, num_workers)
        
        # SAMM-LV特定路径
        self.sammlv_root = self.data_root / 'SAMM_longvideos'
        
        # 标注文件
        self.interval_annotation_file = Path('annotations/SAMM_LongVideos_V3_Release.xlsx')  # 区间标注
        self.emotion_annotation_file = Path('annotations/SAMM_Micro_FACS_Codes_v2.xlsx')    # 情绪标注
        
        # 数据集帧率（SAMM-LV为200fps）
        self.fps = 200
        
        # 人脸裁剪缩放因子（适应头部运动）
        self.scale_factor = 1.3  # 比默认的1.15更大，适应长视频中的头部运动
        
        # 输出路径
        self.processed_annotations = self.output_root / 'sammlv_annotations.csv'
        self.cropped_faces_dir = self.output_root / 'sammlv_cropped_faces'
        self.features_dir = self.output_root / 'sammlv_features'
        
        # 创建输出目录
        self.cropped_faces_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)    
        
    def process_annotations(self, neutral_ratio: float = 1.0, neutral_sampling_window_sec: float = 0.4) -> None:
        """
        处理SAMM-LV标注文件
        
        Args:
            neutral_ratio: 中性样本数 / 微表情样本数的比例（默认1:1）
            neutral_sampling_window_sec: 中性样本采样窗口时长（秒），默认0.4秒
                对应SAMM-LV(200fps)的80帧，即最大尺度
        """
        print("\n[1/2] 处理SAMM-LV标注文件...")
        print(f"参数: neutral_ratio={neutral_ratio}, sampling_window={neutral_sampling_window_sec}s")
        
        # 检查标注文件
        if not self.interval_annotation_file.exists():
            raise FileNotFoundError(f"区间标注文件不存在: {self.interval_annotation_file}")
        if not self.emotion_annotation_file.exists():
            raise FileNotFoundError(f"情绪标注文件不存在: {self.emotion_annotation_file}")
        
        # ===== 0. 构建视频帧范围映射 =====
        print(f"\n构建视频帧范围映射...")
        video_frame_ranges = self._build_video_frame_ranges()
        print(f"  - 成功获取 {len(video_frame_ranges)} 个视频的帧范围")
        
        # ===== 1. 读取区间标注（包括所有类型：Micro, Macro, Other等） =====
        print(f"\n读取区间标注: {self.interval_annotation_file}")
        df_intervals = pd.read_excel(self.interval_annotation_file, header=9)
        df_intervals.columns = df_intervals.columns.str.strip()
        
        print(f"  - 总行数: {len(df_intervals)}")
        print(f"  - 完整列名: {list(df_intervals.columns)}")  # 打印完整列名
        
        
        # ===== 2. 读取情绪标注（微表情的情绪类别） =====
        print(f"\n读取情绪标注: {self.emotion_annotation_file}")
        df_emotions_raw = pd.read_excel(self.emotion_annotation_file, header=12)
        
        # 第一行是真正的列名
        actual_columns = df_emotions_raw.iloc[0].tolist()
        df_emotions = df_emotions_raw.iloc[1:].reset_index(drop=True)
        df_emotions.columns = actual_columns
        
        # 清理列名
        df_emotions.columns = df_emotions.columns.str.strip()
        
        print(f"  - 微表情样本数: {len(df_emotions)}")
        print(f"  - 列名: {list(df_emotions.columns)}")
        
        # 创建情绪查找字典 (Subject_Filename -> Emotion)
        # 注意：Subject需要统一格式（补零到3位），因为区间文件是"6"，情绪文件是"006"
        emotion_map = {}
        for _, row in df_emotions.iterrows():
            subject = str(row['Subject']).strip().zfill(3)  # 统一补零到3位
            filename = str(row['Filename']).strip()
            emotion = str(row['Estimated Emotion']).strip()
            key = f"{subject}_{filename}"
            emotion_map[key] = emotion
        
        print(f"  - 情绪映射条目数: {len(emotion_map)}")
        
        # ===== 3. 构建所有表情区间（用于中性采样时避开） =====
        # 包括：Micro（含Other类型）、Macro等所有类型
        all_expression_intervals = self._extract_all_expression_intervals(df_intervals)
        
        print(f"\n提取所有表情区间（用于中性采样避让）:")
        print(f"  - 总区间数: {sum(len(intervals) for intervals in all_expression_intervals.values())}")
        
        # ===== 4. 提取微表情样本（排除 Macro 和 NoLabel，保留 Other 作为第3类） =====
        micro_annotations = []
        macro_filtered = []
        no_emotion_label = []
        invalid_samples = []
        
        print(f"\n提取微表情样本（共{len(df_intervals)}行）...")
        
        for idx, row in tqdm(df_intervals.iterrows(), total=len(df_intervals), desc="解析微表情标注"):
            try:
                annotation = self._parse_micro_expression_row(row, idx, emotion_map)
                # 过滤Macro样本（使用临时字段_type）
                if annotation['_type'] == 'Macro':
                    macro_filtered.append({
                        'row': idx,
                        'subject': annotation['subject'],
                        'filename': annotation.get('_filename', ''),
                        'reason': f'类型为{annotation["_type"]}（非微表情）'
                    })
                    continue
                
                # 过滤没有情绪标注的样本（label==-1 表示未知情绪，才排除）
                if annotation['emotion'] == 'NoLabel':
                    no_emotion_label.append({
                        'row': idx,
                        'subject': annotation['subject'],
                        'filename': annotation.get('_filename', ''),
                        'reason': '在emotion标注文件中找不到对应的情绪标签'
                    })
                    continue
                
                # 验证有效性
                validation_result = self._validate_annotation(annotation)
                if not validation_result['valid']:
                    invalid_samples.append({
                        'row': idx,
                        'subject': annotation['subject'],
                        'filename': annotation.get('_filename', ''),
                        'reason': validation_result['reason']
                    })
                    continue
                
                # 将一个微表情区间扩展为5个参考帧样本
                reference_frame_samples = self._expand_to_reference_frame_samples(
                    annotation, video_frame_ranges,
                    max_scale_sec=neutral_sampling_window_sec,
                )
                micro_annotations.extend(reference_frame_samples)
                    
            except Exception as e:
                print(f"\n解析错误 (行{idx}): {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n微表情提取结果:")
        print(f"  - 参考帧样本总数: {len(micro_annotations)}")
        print(f"  - Macro过滤: {len(macro_filtered)}")
        print(f"  - 无情绪标签: {len(no_emotion_label)}")
        print(f"  - 验证失败: {len(invalid_samples)}")
        
        # ===== 5. 采样中性样本 =====
        print(f"\n采样中性样本...")
        num_micro = len(micro_annotations)
        num_neutral_target = int(num_micro * neutral_ratio)
        
        print(f"  - 微表情样本数: {num_micro}")
        print(f"  - 目标中性样本数: {num_neutral_target}")
        
        neutral_annotations = self._sample_neutral_frames(
            all_expression_intervals=all_expression_intervals,
            num_target=num_neutral_target,
            sampling_window_sec=neutral_sampling_window_sec,
            video_frame_ranges=video_frame_ranges
        )
        
        # ===== 6. 合并并保存 =====
        all_annotations = micro_annotations + neutral_annotations
        
        if len(all_annotations) == 0:
            print("\n错误: 没有有效的标注数据！")
            return
        
        df_annotations = pd.DataFrame(all_annotations)
        
        print(f"\n保存标注到: {self.processed_annotations}")
        df_annotations['subject'] = df_annotations['subject'].astype(str)
        df_annotations.to_csv(self.processed_annotations, index=False, encoding='utf-8')
        
        # ===== 7. 统计信息 =====
        print(f"\n{'='*60}")
        print(f"标注处理完成:")
        print(f"  - 微表情样本: {num_micro}")
        print(f"  - 中性样本: {len(neutral_annotations)}")
        print(f"  - 总样本: {len(all_annotations)}")
        print(f"  - 过滤Macro: {len(macro_filtered)}")
        print(f"  - 无情绪标签: {len(no_emotion_label)}")
        print(f"  - 无效样本: {len(invalid_samples)}")
        if len(all_annotations) > 0:
            print(f"  - 保存路径: {self.processed_annotations}")
        print(f"{'='*60}")
        
        # 详细统计
        if macro_filtered:
            print(f"\n过滤的Macro样本详情 (共{len(macro_filtered)}个):")
            for item in macro_filtered[:5]:
                print(f"  行{item['row']}: {item['subject']}/{item['filename']} - {item['reason']}")
            if len(macro_filtered) > 5:
                print(f"  ... 还有 {len(macro_filtered) - 5} 个")
        
        if no_emotion_label:
            print(f"\n无情绪标签样本详情 (共{len(no_emotion_label)}个):")
            for item in no_emotion_label[:5]:
                print(f"  行{item['row']}: {item['subject']}/{item['filename']} - {item['reason']}")
            if len(no_emotion_label) > 5:
                print(f"  ... 还有 {len(no_emotion_label) - 5} 个")
        
        if invalid_samples:
            print(f"\n无效样本详情 (共{len(invalid_samples)}个):")
            for item in invalid_samples[:10]:
                print(f"  行{item['row']}: {item['subject']}/{item['filename']}")
                print(f"    原因: {item['reason']}")
            if len(invalid_samples) > 10:
                print(f"  ... 还有 {len(invalid_samples) - 10} 个")
        
        # 打印类别分布（只有在有数据时才打印）
        if len(all_annotations) > 0:
            self._print_class_distribution(all_annotations)
    
    def _parse_micro_expression_row(self, row: pd.Series, row_idx: int, emotion_map: Dict) -> Dict:
        """
        解析SAMM-LV微表情标注行
        
        Args:
            row: 区间标注行（来自SAMM_LongVideos_V3_Release.xlsx）
            row_idx: 行索引
            emotion_map: Subject_Filename -> Emotion的映射字典
            
        Returns:
            annotation: 标注字典
        """
        # 提取主体ID（统一格式：补零到3位）
        subject = str(row['Subject']).strip().zfill(3)  # "6" -> "006"
        
        # 提取Filename（如006_1_1）
        filename = str(row['Filename']).strip()
        
        # 从Filename提取video_name（如006_1）
        parts = filename.split('_')
        if len(parts) >= 2:
            video_name = f"{parts[0]}_{parts[1]}"
        else:
            video_name = filename
        
        # 提取帧索引
        onset_frame = int(row['Onset'])
        apex_frame = int(row['Apex'])
        offset_frame = int(row['Offset'])
        duration = int(row['Duration'])
        
        # 提取类型（Micro vs Macro）
        type_str = str(row['Type']).strip()
        
        # SAMM-LV的Type格式可能是:
        # - "Macro"
        # - "Micro - 1/2" 或 "Micro - 2/2" (表示微表情的不同部分)
        # 我们只保留包含"Micro"的样本
        is_micro = 'Micro' in type_str or 'micro' in type_str.lower()
        
        # 提取Action Units（如果存在）
        action_units = str(row['Action Units']).strip() if pd.notna(row['Action Units']) else ''
        
        # 从emotion_map查找情绪标签
        lookup_key = f"{subject}_{filename}"
        emotion = emotion_map.get(lookup_key, 'NoLabel')
        
        # 映射到3分类标签
        label_3class = self.LABEL_SET_3.get(emotion, -1)
        
        # 映射到4分类标签（微表情）
        label_4class = label_3class  # 微表情保持原标签0/1/2
        
        # 构建路径
        video_path = self.sammlv_root / video_name
        cropped_face_path = self.cropped_faces_dir / video_name
        
        # 构建特征路径
        face_feature_path = self.features_dir / 'face_features' / video_name
        sample_id = f"{subject}_{video_name}_{onset_frame}_{apex_frame}_{offset_frame}"
        optical_flow_path = self.features_dir / 'optical_flow' / sample_id
        
        annotation = {
            'id': f'sammlv_{row_idx:04d}',
            'subject': subject,
            'video_name': video_name,
            'emotion': emotion,
            'label_3class': label_3class,
            'is_neutral': False,
            # 以下字段用于过滤和扩展，不保存到CSV
            '_type': type_str,
            '_onset_frame': onset_frame,
            '_apex_frame': apex_frame,
            '_offset_frame': offset_frame,
        }
        
        return annotation
    
    def _build_video_frame_ranges(self) -> Dict[str, Dict[str, int]]:
        """
        构建视频帧范围映射
        
        Returns:
            {video_name: {'first_frame': int, 'last_frame': int}}
        """
        video_ranges = {}
        
        # 遍历所有视频文件夹
        if not self.sammlv_root.exists():
            raise FileNotFoundError(f"SAMM-LV根目录不存在: {self.sammlv_root}")
        
        for video_dir in self.sammlv_root.iterdir():
            if not video_dir.is_dir():
                continue
            
            video_name = video_dir.name
            
            # 获取该视频的所有帧文件
            frame_files = natsorted(list(video_dir.glob(f"{video_name}_*.jpg")))
            
            if not frame_files:
                print(f"  警告: 视频 {video_name} 没有帧文件")
                continue
            
            # 提取帧号
            frame_indices = []
            for frame_file in frame_files:
                frame_name = frame_file.stem  # 例如：006_1_0001
                try:
                    # 提取最后一个数字部分作为帧号
                    frame_idx = int(frame_name.split('_')[-1])
                    frame_indices.append(frame_idx)
                except ValueError:
                    continue
            
            if frame_indices:
                video_ranges[video_name] = {
                    'first_frame': min(frame_indices),
                    'last_frame': max(frame_indices)
                }
        
        return video_ranges
    
    def _expand_to_reference_frame_samples(self, annotation: Dict, video_frame_ranges: Dict[str, Dict[str, int]], max_scale_sec: float = 0.4) -> List[Dict]:
        """
        将一个微表情区间扩展为5个参考帧样本
        
        每个参考帧包含：
        1. 顶点帧(apex): 微表情概率 = 1.0
        2. onset→apex 1/3分位点: 微表情概率 = 0.4 (远离顶点)
        3. onset→apex 2/3分位点: 微表情概率 = 0.8 (靠近顶点)
        4. apex→offset 1/3分位点: 微表情概率 = 0.8 (靠近顶点)
        5. apex→offset 2/3分位点: 微表情概率 = 0.4 (远离顶点)
        
        注意：会过滤掉reference_frame无法向前偏移足够帧数的样本（基于视频实际帧范围）
        
        Args:
            annotation: 微表情区间标注
            video_frame_ranges: 视频帧范围映射
            
        Returns:
            符合条件的参考帧样本列表（可能少于5个）
        """
        onset = annotation['_onset_frame']
        apex = annotation['_apex_frame']
        offset = annotation['_offset_frame']
        video_name = annotation['video_name']
        
        # 获取该视频的帧范围
        if video_name not in video_frame_ranges:
            print(f"  警告: 视频 {video_name} 没有帧范围信息，跳过")
            return []
        
        first_frame = video_frame_ranges[video_name]['first_frame']
        last_frame = video_frame_ranges[video_name]['last_frame']
        
        # 时间偏移配置（由调用方传入的 max_scale_sec 决定，等于最大尺度窗口长度）
        max_offset_frames = int(max_scale_sec * self.fps)
        
        # apex==onset 时跳过 onset→apex 段（与 casme3lv_processor 一致）
        onset_apex_refs = [] if apex == onset else [
            ('onset_apex_1_3', onset + int((apex - onset) * 1 / 3), 0.4),
            ('onset_apex_2_3', onset + int((apex - onset) * 2 / 3), 0.8),
        ]

        ref_frames = [
            ('apex',             apex,                                  1.0),
            *onset_apex_refs,
            ('apex_offset_1_3', apex + int((offset - apex) * 1 / 3),   0.8),
            ('apex_offset_2_3', apex + int((offset - apex) * 2 / 3),   0.4),
        ]
        
        samples = []
        for ref_name, ref_frame_idx, micro_prob in ref_frames:
            # 边界检查：基于视频实际帧范围
            # 1. reference_frame必须在视频范围内
            if ref_frame_idx < first_frame or ref_frame_idx > last_frame:
                continue
            
            # 2. reference_frame - max_offset必须 >= first_frame（确保能向前偏移）
            if ref_frame_idx - max_offset_frames < first_frame:
                continue
            
            # 创建新样本（只保留核心字段）
            sample = {
                'id': f"{annotation['id']}_{ref_name}",
                'subject': annotation['subject'],
                'video_name': annotation['video_name'],
                'reference_frame': ref_frame_idx,
                'reference_name': ref_name,
                'micro_probability': micro_prob,
                'emotion': annotation['emotion'],
                'label_3class': annotation['label_3class'],
                'is_neutral': False,
            }
            
            samples.append(sample)
        
        return samples
    
    def _extract_all_expression_intervals(self, df_intervals: pd.DataFrame) -> Dict[str, List[Tuple[int, int]]]:
        """
        提取所有表情区间（包括Micro、Macro、Other等），按视频分组
        用于中性样本采样时避开这些区间
        
        Args:
            df_intervals: 区间标注DataFrame
            
        Returns:
            {video_name: [(onset1, offset1), (onset2, offset2), ...]}
        """
        expression_intervals = {}
        
        for _, row in df_intervals.iterrows():
            try:
                # 提取主体ID和Filename
                subject = str(row['Subject']).strip()
                filename = str(row['Filename']).strip()
                
                # 从Filename提取video_name
                parts = filename.split('_')
                if len(parts) >= 2:
                    video_name = f"{parts[0]}_{parts[1]}"
                else:
                    video_name = filename
                
                # 提取帧索引
                onset_frame = int(row['Onset'])
                offset_frame = int(row['Offset'])
                
                # 添加到对应视频
                if video_name not in expression_intervals:
                    expression_intervals[video_name] = []
                
                expression_intervals[video_name].append((onset_frame, offset_frame))
                
            except Exception as e:
                print(f"\n提取区间时出错: {e}")
                continue
        
        # 对每个视频的区间排序
        for video_name in expression_intervals:
            expression_intervals[video_name].sort()
        
        return expression_intervals
    
    def _sample_neutral_frames(self, 
                              all_expression_intervals: Dict[str, List[Tuple[int, int]]],
                              num_target: int,
                              sampling_window_sec: float = 0.4,
                              video_frame_ranges: Dict[str, Dict[str, int]] = None) -> List[Dict]:
        """
        采样中性样本（确保整个采样窗口不在任何表情区间内）
        
        Args:
            all_expression_intervals: 所有表情区间 {video_name: [(onset, offset), ...]}
            num_target: 目标中性样本数
            sampling_window_sec: 采样窗口时长（秒），默认0.4秒
                对应SAMM-LV(200fps)的80帧，即最大尺度
                
        Returns:
            中性样本标注列表
            
        设计思路:
            1. 优先在所有被试上采样，确保每个被试都有中性样本
            2. 采样位置随机化，避免固定间隔
            3. 确保采样窗口[frame_idx-max_scale, frame_idx]完全不在任何表情区间内
        """
        # 将采样窗口时长转换为帧数
        sampling_window_frames = int(sampling_window_sec * self.fps)
        
        print(f"  - 采样窗口: {sampling_window_sec}s = {sampling_window_frames}帧 @ {self.fps}fps")
        print(f"  - 目标样本数: {num_target}")
        
        # ===== 第1步：为每个视频生成所有候选中性帧 =====
        video_candidates = {}  # {video_name: [candidate_frame_idx, ...]}
        subject_videos = {}    # {subject: [video_name, ...]}
        
        # 时间偏移配置（与extract_features保持一致）
        max_offset_frames = sampling_window_frames  # 等于最大尺度窗口长度（由 neutral_sampling_window_sec 决定）
        
        for video_name, expression_intervals in tqdm(all_expression_intervals.items(), desc="生成候选中性帧"):
            # 获取该视频的帧范围
            if video_name not in video_frame_ranges:
                print(f"\n警告: 视频 {video_name} 没有帧范围信息，跳过")
                continue
            
            first_frame = video_frame_ranges[video_name]['first_frame']
            last_frame = video_frame_ranges[video_name]['last_frame']
            
            # 提取被试ID
            subject = video_name.split('_')[0]
            if subject not in subject_videos:
                subject_videos[subject] = []
            subject_videos[subject].append(video_name)
            
            # 生成候选帧列表（基于实际帧范围）
            # 采样步长：设置为窗口的一半（50% overlap），避免逐帧扫描过慢，同时保证覆盖充分
            step_frames = max(1, sampling_window_frames // 2)
            candidates = []
            # 从first_frame + max_offset开始，到last_frame结束（按 step_frames 步进）
            for frame_idx in range(first_frame + max_offset_frames, last_frame + 1, step_frames):
                # 计算采样窗口
                window_start = frame_idx - sampling_window_frames
                window_end = frame_idx
                
                # 检查窗口是否与任何表情区间重叠
                is_overlapping = False
                for onset, offset in expression_intervals:
                    if window_start <= offset and window_end >= onset:
                        is_overlapping = True
                        break
                
                if not is_overlapping:
                    candidates.append(frame_idx)
            
            video_candidates[video_name] = candidates
            print(f"  视频 {video_name}: 帧范围[{first_frame}, {last_frame}], {len(candidates)}个候选中性帧")
        
        # ===== 第2步：按被试均匀分配采样数量 =====
        num_subjects = len(subject_videos)
        if num_subjects == 0:
            print("警告: 没有找到任何视频")
            return []
        
        samples_per_subject = num_target // num_subjects
        remaining_samples = num_target % num_subjects
        
        print(f"\n采样策略:")
        print(f"  - 总被试数: {num_subjects}")
        print(f"  - 每被试采样: {samples_per_subject}")
        print(f"  - 剩余样本: {remaining_samples}")
        
        # ===== 第3步：从每个被试随机采样 =====
        neutral_samples = []
        sample_id_counter = 0
        
        for subject, videos in tqdm(subject_videos.items(), desc="从各被试采样"):
            # 收集该被试所有视频的候选（已经在生成候选时完成了边界检查）
            subject_candidates = []
            for video_name in videos:
                candidates = video_candidates.get(video_name, [])
                for frame_idx in candidates:
                    subject_candidates.append({
                        'video_name': video_name,
                        'frame_idx': frame_idx
                    })
            
            if not subject_candidates:
                print(f"\n警告: 被试 {subject} 没有候选中性帧")
                continue
            
            # 随机采样（确保随机性）
            np.random.shuffle(subject_candidates)
            num_samples = min(samples_per_subject, len(subject_candidates))
            
            for i in range(num_samples):
                candidate = subject_candidates[i]
                video_name = candidate['video_name']
                frame_idx = candidate['frame_idx']
                
                neutral_ann = {
                    'id': f'sammlv_neutral_{sample_id_counter:04d}',
                    'subject': subject,
                    'video_name': video_name,
                    'reference_frame': frame_idx,
                    'reference_name': 'neutral',
                    'micro_probability': 0.0,
                    'emotion': 'Neutral',
                    'label_3class': -1,
                    'is_neutral': True,
                }
                
                neutral_samples.append(neutral_ann)
                sample_id_counter += 1
        
        # ===== 第4步：如果样本不足，从候选丰富的被试补充 =====
        if len(neutral_samples) < num_target:
            print(f"\n样本不足({len(neutral_samples)}/{num_target})，从候选丰富的被试补充...")
            
            # 收集所有剩余候选（已经在生成候选时完成了边界检查）
            all_remaining_candidates = []
            for subject, videos in subject_videos.items():
                for video_name in videos:
                    candidates = video_candidates.get(video_name, [])
                    for frame_idx in candidates:
                        all_remaining_candidates.append({
                            'subject': subject,
                            'video_name': video_name,
                            'frame_idx': frame_idx
                        })
            
            # 随机打乱
            np.random.shuffle(all_remaining_candidates)
            
            # 补充到目标数量
            need_samples = num_target - len(neutral_samples)
            for i in range(min(need_samples, len(all_remaining_candidates))):
                candidate = all_remaining_candidates[i]
                
                neutral_ann = {
                    'id': f'sammlv_neutral_{sample_id_counter:04d}',
                    'subject': candidate['subject'],
                    'video_name': candidate['video_name'],
                    'reference_frame': candidate['frame_idx'],
                    'reference_name': 'neutral',
                    'micro_probability': 0.0,
                    'emotion': 'Neutral',
                    'label_3class': -1,
                    'is_neutral': True,
                }
                
                neutral_samples.append(neutral_ann)
                sample_id_counter += 1
        
        print(f"\n最终采样到中性帧: {len(neutral_samples)} (目标: {num_target})")
        
        # 打印被试分布
        subject_counts = {}
        for sample in neutral_samples:
            subject = sample['subject']
            subject_counts[subject] = subject_counts.get(subject, 0) + 1
        
        print(f"\n被试分布:")
        for subject, count in sorted(subject_counts.items()):
            print(f"  {subject}: {count}")
        
        # 最终随机打乱（确保随机性）
        np.random.shuffle(neutral_samples)
        
        return neutral_samples[:num_target]
    
    def _validate_annotation(self, annotation: Dict) -> Dict:
        """验证标注有效性（与 casme3lv_processor 保持一致）"""
        # 检查必要字段
        if not annotation.get('subject') or not annotation.get('video_name'):
            return {'valid': False, 'reason': '缺少subject或video_name'}
        
        # 检查帧号（与 casme3lv 一致：onset 允许为 0，apex 允许等于 onset）
        onset_frame  = annotation.get('_onset_frame', 0)
        apex_frame   = annotation.get('_apex_frame', 0)
        offset_frame = annotation.get('_offset_frame', 0)
        
        if onset_frame < 0:
            return {'valid': False, 'reason': f'onset_frame({onset_frame}) < 0'}
        
        if apex_frame < onset_frame:
            return {'valid': False, 'reason': f'apex_frame({apex_frame}) < onset_frame({onset_frame})'}
        
        if offset_frame < apex_frame:
            return {'valid': False, 'reason': f'offset_frame({offset_frame}) < apex_frame({apex_frame})'}
        
        # 检查视频路径
        video_path = self.sammlv_root / annotation['video_name']
        if not video_path.exists():
            return {'valid': False, 'reason': f'视频路径不存在: {video_path}'}
        
        return {'valid': True, 'reason': ''}
    
    def _print_class_distribution(self, annotations: List[Dict]) -> None:
        """打印类别分布"""
        # 微表情vs中性
        micro_count = sum(1 for ann in annotations if not ann['is_neutral'])
        neutral_count = sum(1 for ann in annotations if ann['is_neutral'])
        
        print(f"\n样本类型分布:")
        print(f"  - 微表情: {micro_count}")
        print(f"  - 中性: {neutral_count}")
        
        # 3分类标签分布（微表情）
        micro_annotations = [ann for ann in annotations if not ann['is_neutral']]
        if micro_annotations:
            labels_3class = [ann['label_3class'] for ann in micro_annotations]
            label_counts = Counter(labels_3class)
            
            label_names = {0: 'positive', 1: 'negative', 2: 'surprise', 3: 'others'}
            print(f"\n微表情 4 分类标签分布:")
            for label_id in sorted(label_counts.keys()):
                if label_id in label_names:
                    print(f"  - {label_names[label_id]}: {label_counts[label_id]}")
        
        # 情绪分布（微表情）
        if micro_annotations:
            emotions = [ann['emotion'] for ann in micro_annotations]
            emotion_counts = Counter(emotions)
            
            print(f"\n微表情情绪分布:")
            for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"  - {emotion}: {count}")
    
    def crop_faces(self) -> None:
        """
        裁剪所有长视频的所有帧
        
        注意：SAMM-LV是长视频，需要裁剪所有帧，而不只是onset/apex帧
        """
        print("\n[2/2] 裁剪人脸...")
        
        # 检查标注文件
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行process_annotations阶段: {self.processed_annotations}")
        
        # 读取标注
        df_annotations = pd.read_csv(self.processed_annotations, dtype={'subject': str})
        
        # 获取所有唯一的视频名称
        video_names = df_annotations['video_name'].unique()
        print(f"需要处理{len(video_names)}个长视频")
        
        # 初始化人脸裁剪器（使用更大的scale_factor适应头部运动）
        try:
            face_cropper = FaceCropper(
                predictor_path='weights/dlib/shape_predictor_68_face_landmarks.dat',
                output_size=256,
                align_corners=True
            )
        except FileNotFoundError as e:
            print(f"\n错误: {e}")
            print("请从以下地址下载模型文件:")
            print("  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            raise
        
        # 统计信息
        total_videos = len(video_names)
        total_frames_processed = 0
        failed_frames = 0
        
        # 处理每个视频
        for video_idx, video_name in enumerate(video_names, 1):
            print(f"\n[{video_idx}/{total_videos}] 处理视频: {video_name}")
            
            video_dir = self.sammlv_root / video_name
            output_dir = self.cropped_faces_dir / video_name
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 获取该视频的所有帧
            frame_files = natsorted(list(video_dir.glob(f"{video_name}_*.jpg")))
            
            if len(frame_files) == 0:
                print(f"  警告: 未找到帧文件")
                continue
            
            print(f"  总帧数: {len(frame_files)}")
            
            # 使用第一帧检测人脸参数
            first_frame = str(frame_files[0])
            try:
                scale, center_w, center_h = face_cropper.detect_face_params(first_frame)
                
                # 应用更大的缩放因子（适应头部运动）
                scale = scale / 1.15 * self.scale_factor  # 从默认1.15调整到self.scale_factor
                
                # 计算变换矩阵
                matrix = face_cropper.get_transform_matrix(scale, center_w, center_h)
                
                print(f"  人脸参数: scale={scale:.2f}, center=({center_w:.1f}, {center_h:.1f})")
                print(f"  缩放因子: {self.scale_factor} (适应头部运动)")
                
            except Exception as e:
                print(f"  错误: 无法检测人脸参数 - {e}")
                continue
            
            # 处理所有帧（使用第一帧的变换矩阵）
            for frame_file in tqdm(frame_files, desc=f"  裁剪帧", leave=False):
                try:
                    # 提取帧号
                    frame_name = frame_file.stem  # 例如: 006_1_0001
                    output_path = output_dir / f"{frame_name}.jpg"
                    
                    # 如果已经处理过，跳过
                    if output_path.exists():
                        total_frames_processed += 1
                        continue
                    
                    # 裁剪人脸
                    cropped = face_cropper.crop_face(str(frame_file), matrix)
                    
                    # 保存
                    cv2.imwrite(str(output_path), cropped)
                    
                    total_frames_processed += 1
                    
                except Exception as e:
                    print(f"  裁剪失败 [{frame_file.name}]: {e}")
                    failed_frames += 1
                    continue
        
        # 打印统计信息
        print(f"\n{'='*60}")
        print(f"人脸裁剪完成:")
        print(f"  - 处理视频数: {total_videos}")
        print(f"  - 处理帧数: {total_frames_processed}")
        print(f"  - 失败帧数: {failed_frames}")
        print(f"  - 输出目录: {self.cropped_faces_dir}")
        print(f"  - 缩放因子: {self.scale_factor}")
        print(f"{'='*60}")
    
    def extract_features(self, scales_sec: List[float] = None) -> None:
        """
        提取人脸特征和光流特征（按需提取，避免提取长视频中所有的特征）

        特征提取策略（与 casme3lv_processor 完全一致）：
          1. 人脸特征（face_features）：
             - 参考帧本身 + 往前各时间偏移帧，按视频去重提取
             - 调用 feature_extractor.extract_from_file(path)
             - 保存 dict {'feature', 'landmarks', 'frame_idx'}
          2. 光流特征（optical_flow）：
             - 对每个样本，提取 len(scales_sec) 个光流（prev→ref）
             - OpticalFlowExtractor(method='farneback')，第三通道 strain
             - 按样本组织，文件名 flow_{prev}_to_{ref}.pt

        与 casme3lv 的唯一差异：帧文件名格式
          - SAMM-LV: {video_name}_{frame_idx:04d}.jpg（解析最后一段）
          - CASME3-LV: {frame_idx}.jpg（直接 stem 转 int）
        """
        if scales_sec is None:
            scales_sec = [0.025, 0.1, 0.2, 0.4]

        print("\n[3/3] 提取人脸特征和光流特征...")

        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行process_annotations阶段: {self.processed_annotations}")
        if not self.cropped_faces_dir.exists():
            raise FileNotFoundError(f"请先运行crop_faces阶段: {self.cropped_faces_dir}")

        df_annotations = pd.read_csv(self.processed_annotations, dtype={'subject': str})

        # ── 初始化人脸特征提取器 ────────────────────────────────────────────
        try:
            from models.feature_extractor import FeatureExtractorWrapper
            import torch
            model_path = 'weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl'
            device = 'cuda' if Path('/dev/nvidia0').exists() else 'cpu'
            feature_extractor = FeatureExtractorWrapper(model_path, device=device)
            print(f"人脸特征提取器初始化完成，device={device}")
        except Exception as e:
            print(f"\n错误: 无法初始化人脸特征提取器: {e}")
            raise

        # ── 初始化光流提取器（Farneback，第三通道 strain）──────────────────────
        from scripts.utils.optical_flow import OpticalFlowExtractor
        flow_extractor = OpticalFlowExtractor(method='farneback')
        print("光流提取器初始化完成（Farneback 算法，第三通道 strain）")

        time_offsets_frames = [int(t * self.fps) for t in scales_sec]
        print(f"\n时间尺度: {scales_sec} 秒 → {time_offsets_frames} 帧 @ {self.fps}fps")

        total  = len(df_annotations)
        ok     = 0
        failed = 0

        video_groups = df_annotations.groupby('video_name')
        print(f"\n开始提取特征（{total} 样本，{len(video_groups)} 个视频）...")

        for video_name, group_df in tqdm(video_groups, desc="处理视频"):
            try:
                face_feat_dir    = self.features_dir / 'face_features' / video_name
                face_feat_dir.mkdir(parents=True, exist_ok=True)

                cropped_video_dir = self.cropped_faces_dir / video_name
                if not cropped_video_dir.exists():
                    raise FileNotFoundError(f"裁剪帧目录不存在: {cropped_video_dir}")

                # 建立帧索引映射：SAMM-LV 文件名格式 {video_name}_{idx:04d}.jpg
                frame_map: Dict[int, Path] = {}
                for p in natsorted(cropped_video_dir.glob(f"{video_name}_*.jpg")):
                    try:
                        frame_map[int(p.stem.split('_')[-1])] = p
                    except ValueError:
                        continue

                if not frame_map:
                    raise FileNotFoundError(f"未找到裁剪帧: {cropped_video_dir}")

                # ── 确定需要提取人脸特征的帧（去重）──────────────────────────
                frames_to_extract: set = set()
                for _, row in group_df.iterrows():
                    ref = int(row['reference_frame'])
                    frames_to_extract.add(ref)
                    for off in time_offsets_frames:
                        prev = ref - off
                        if prev in frame_map:
                            frames_to_extract.add(prev)

                # ── 提取人脸特征（按帧去重）────────────────────────────────────
                for frame_idx in sorted(frames_to_extract):
                    feat_path = face_feat_dir / f"{frame_idx}_feature.pt"
                    if feat_path.exists():
                        continue
                    if frame_idx not in frame_map:
                        print(f"  警告: 帧 {frame_idx} 不存在于 {video_name}，跳过")
                        continue
                    try:
                        landmarks, feature = feature_extractor.extract_from_file(str(frame_map[frame_idx]))
                        torch.save({
                            'feature':   feature,
                            'landmarks': landmarks,
                            'frame_idx': frame_idx,
                        }, feat_path)
                    except Exception as fe:
                        print(f"\n  帧特征提取失败 [{video_name}/{frame_idx}]: {fe}")

                # ── 提取光流（按样本，Farneback + strain）──────────────────────
                for _, row in group_df.iterrows():
                    sample_id = f"{row['subject']}_{row['video_name']}_{row['reference_name']}_{int(row['reference_frame'])}"
                    ref       = int(row['reference_frame'])

                    flow_dir = self.features_dir / 'optical_flow' / sample_id
                    flow_dir.mkdir(parents=True, exist_ok=True)

                    if ref not in frame_map:
                        continue
                    ref_path = str(frame_map[ref])

                    for off in time_offsets_frames:
                        prev = ref - off
                        flow_path = flow_dir / f"flow_{prev}_to_{ref}.pt"
                        if flow_path.exists():
                            continue
                        if prev <= 0 or prev not in frame_map:
                            continue
                        try:
                            flow_extractor.extract_and_save(
                                onset_frame_path=str(frame_map[prev]),
                                apex_frame_path=ref_path,
                                output_dir=str(flow_dir),
                                onset_idx=prev,
                                apex_idx=ref,
                                third_channel='strain',
                                save_visualization=False,
                            )
                        except Exception as fe:
                            print(f"\n  光流提取失败 [{sample_id} off={off}]: {fe}")

                ok += len(group_df)
            except Exception as e:
                import traceback
                print(f"\n视频 {video_name} 处理失败: {e}")
                traceback.print_exc()
                failed += len(group_df)

        print(f"\n{'='*60}")
        print(f"特征提取完成: ok={ok}, failed={failed}")
        print(f"  - 人脸特征: {self.features_dir / 'face_features'}")
        print(f"  - 光流特征: {self.features_dir / 'optical_flow'}")
        print(f"{'='*60}")
