"""
CASME3 Long Video 数据集处理器

任务：长视频微表情 Spotting（与 CASME3 短片段识别不同）

数据源说明：
  - 视频帧路径：data/processed/casme3_lv/{subject}/{video_id}/color/{frame_idx}.jpg
      例：data/processed/casme3_lv/spNO.1/a/color/37.jpg
      注意：有多模态（color/depth/...），只取 color。
  - 区间标注：annotations/CAS(ME)3_part_A_v2.xls
      列：Subject, Filename, Onset, Apex, Offset, AU, Expression type, Objective class
      Expression type: 'Micro-expression' / 'Macro-expression'
  - 情绪标注：annotations/cas(me)3_part_A_ME_label_JpgIndex_v2.xlsx
      列：Subject, Filename, Onset, Apex, Offset, AU, Objective class, emotion
      作用：为 Micro-expression 提供情绪类别

与 SAMM-LV 的差异：
  - 路径结构不同：casme3_lv/{subject}/{video_id}/color/ vs sammlv/{video_name}/
  - Subject 格式：spNO.1 vs 006
  - 帧文件名：{frame_idx}.jpg（纯数字）vs {video_name}_{frame_idx:04d}.jpg
  - 帧率：不同视频可能帧率不同，统一按 30fps 处理
"""

import xlrd
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from collections import Counter
from natsort import natsorted

from scripts.processors.base_processor import BaseProcessor
from scripts.utils.face_cropper import FaceCropper


class CASME3LVProcessor(BaseProcessor):
    """CASME3 Long Video 数据集处理器（用于 spotting 任务）"""

    # 4 分类标签映射（与 ME-TST 对齐）
    # 0=positive, 1=negative, 2=surprise, 3=others
    # neutral_in_classification=False → 4 分类（neutral 只参与检测损失）
    # neutral_in_classification=True  → 5 分类（neutral 作为第 4 类参与分类）
    LABEL_SET_3 = {
        'happiness': 0,    # positive
        'happy':     0,
        'positive':  0,
        'disgust':   1,    # negative
        'repression':1,
        'fear':      1,
        'sadness':   1,
        'sad':       1,
        'anger':     1,
        'contempt':  1,
        'negative':  1,
        'surprise':  2,
        'others':    3,    # others（ME-TST 第 3 类，不再排除）
        'other':     3,
    }

    # CASME3-LV 帧率（color 视频通常为 30fps）
    FPS = 30

    def __init__(self, data_root: str, output_root: str, num_workers: int = 4):
        super().__init__(data_root, output_root, num_workers)

        # 原始视频帧根目录（服务器上）
        self.casme3lv_root = Path(data_root) / 'casme3_lv'

        # 标注文件
        self.interval_annotation_file = Path('annotations/CAS(ME)3_part_A_v2.xls')
        self.emotion_annotation_file  = Path('annotations/cas(me)3_part_A_ME_label_JpgIndex_v2.xlsx')

        # 输出路径
        self.processed_annotations = Path(output_root) / 'casme3lv_annotations.csv'
        self.cropped_faces_dir      = Path(output_root) / 'casme3lv_cropped_faces'
        self.features_dir           = Path(output_root) / 'casme3lv_features'

        self.cropped_faces_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 公共接口（与 SAMMLVProcessor 对齐）
    # ------------------------------------------------------------------

    def process_annotations(
        self,
        neutral_ratio: float = 1.0,
        neutral_sampling_window_sec: float = 1.0,
    ) -> None:
        """
        生成 casme3lv_annotations.csv

        流程：
          1. 读取区间标注（全部类型：Micro / Macro）
          2. 读取情绪标注，建立 (Subject, Filename, Onset) -> emotion 映射
          3. 扫描视频帧范围
          4. 过滤 Macro / Others / 无情绪标签，扩展每个 Micro 为 5 个参考帧样本
          5. 采样中性样本（避开所有表情区间）
          6. 保存 CSV
        """
        print("\n[1/3] 处理 CASME3-LV 标注...")
        print(f"参数: neutral_ratio={neutral_ratio}, sampling_window={neutral_sampling_window_sec}s")

        if not self.interval_annotation_file.exists():
            raise FileNotFoundError(f"区间标注不存在: {self.interval_annotation_file}")
        if not self.emotion_annotation_file.exists():
            raise FileNotFoundError(f"情绪标注不存在: {self.emotion_annotation_file}")
        if not self.casme3lv_root.exists():
            raise FileNotFoundError(f"视频根目录不存在: {self.casme3lv_root}")

        # ── 1. 读取区间标注 ──────────────────────────────────────────────
        print(f"\n读取区间标注: {self.interval_annotation_file}")
        wb = xlrd.open_workbook(str(self.interval_annotation_file))
        ws = wb.sheet_by_index(0)
        headers = [str(c).strip() for c in ws.row_values(0)]
        rows = [dict(zip(headers, ws.row_values(i))) for i in range(1, ws.nrows)]
        df_intervals = pd.DataFrame(rows)
        print(f"  - 总行数: {len(df_intervals)}")
        print(f"  - 列名: {list(df_intervals.columns)}")

        # ── 2. 读取情绪标注，建立映射 ────────────────────────────────────
        print(f"\n读取情绪标注: {self.emotion_annotation_file}")
        df_emo = pd.read_excel(self.emotion_annotation_file, engine='openpyxl')
        df_emo.columns = df_emo.columns.str.strip()
        print(f"  - 微表情样本数: {len(df_emo)}")
        print(f"  - 列名: {list(df_emo.columns)}")

        # key = (Subject, Filename, Onset) -> emotion
        # Onset 在 ME 标注里是字符串整数（来自 xlsx）
        emotion_map: Dict[Tuple[str, str, int], str] = {}
        for _, row in df_emo.iterrows():
            subj = str(row['Subject']).strip()
            fn   = str(row['Filename']).strip().lower()  # 统一小写，与区间标注保持一致
            try:
                onset = int(str(row['Onset']).strip())
            except (ValueError, TypeError):
                continue
            emo = str(row['emotion']).strip().lower()
            emotion_map[(subj, fn, onset)] = emo
        print(f"  - 情绪映射条目数: {len(emotion_map)}")

        # ── 3. 扫描视频帧范围 ────────────────────────────────────────────
        print(f"\n扫描视频帧范围: {self.casme3lv_root}")
        video_frame_ranges = self._build_video_frame_ranges()
        print(f"  - 扫描到 {len(video_frame_ranges)} 个视频")

        # ── 4. 提取所有区间（用于中性采样避让） ──────────────────────────
        all_expression_intervals = self._extract_all_expression_intervals(df_intervals)

        # ── 5. 提取微表情样本 ────────────────────────────────────────────
        micro_annotations = []
        macro_filtered    = []
        no_label          = []
        invalid_samples   = []

        print(f"\n提取微表情样本（共 {len(df_intervals)} 行）...")
        for idx, row in tqdm(df_intervals.iterrows(), total=len(df_intervals), desc="解析微表情"):
            try:
                ann = self._parse_interval_row(row, idx, emotion_map)

                expr_type = ann.pop('_type')
                if 'macro' in expr_type.lower():
                    macro_filtered.append({'row': idx, 'subject': ann['subject'], 'video_id': ann.get('_video_id', '')})
                    continue

                if ann['emotion'] == 'NoLabel':
                    no_label.append({'row': idx, 'subject': ann['subject']})
                    continue

                ok = self._validate_annotation(ann)
                if not ok['valid']:
                    invalid_samples.append({'row': idx, 'reason': ok['reason']})
                    continue

                samples = self._expand_to_reference_frame_samples(
                    ann, video_frame_ranges,
                    max_scale_sec=neutral_sampling_window_sec,
                )
                micro_annotations.extend(samples)

            except Exception as e:
                import traceback
                print(f"\n解析错误 (行 {idx}): {e}")
                traceback.print_exc()

        print(f"\n微表情提取结果:")
        print(f"  - 参考帧样本总数: {len(micro_annotations)}")
        print(f"  - Macro 过滤: {len(macro_filtered)}")
        print(f"  - 无情绪标签: {len(no_label)}")
        print(f"  - 验证失败: {len(invalid_samples)}")
        if invalid_samples:
            from collections import Counter
            reasons = Counter(s['reason'] for s in invalid_samples)
            print(f"  验证失败详情:")
            for reason, cnt in reasons.most_common():
                print(f"    [{cnt}] {reason}")

        # ── 6. 采样中性样本 ──────────────────────────────────────────────
        num_micro  = len(micro_annotations)
        num_target = int(num_micro * neutral_ratio)
        print(f"\n采样中性样本 (目标: {num_target})...")
        neutral_annotations = self._sample_neutral_frames(
            all_expression_intervals=all_expression_intervals,
            num_target=num_target,
            sampling_window_sec=neutral_sampling_window_sec,
            video_frame_ranges=video_frame_ranges,
        )

        # ── 7. 合并保存 ──────────────────────────────────────────────────
        all_annotations = micro_annotations + neutral_annotations
        if not all_annotations:
            print("\n错误：没有有效标注！")
            return

        df_out = pd.DataFrame(all_annotations)
        df_out['subject'] = df_out['subject'].astype(str)
        df_out.to_csv(self.processed_annotations, index=False, encoding='utf-8')

        print(f"\n{'='*60}")
        print(f"标注处理完成:")
        print(f"  - 微表情样本: {num_micro}")
        print(f"  - 中性样本:   {len(neutral_annotations)}")
        print(f"  - 总样本:     {len(all_annotations)}")
        print(f"  - 保存路径:   {self.processed_annotations}")
        print(f"{'='*60}")

        self._print_class_distribution(all_annotations)

    def crop_faces(self) -> None:
        """
        裁剪 CASME3-LV 长视频的所有帧。

        输入帧：{casme3lv_root}/{subject}/{video_id}/color/{frame_idx}.jpg
        输出帧：{cropped_faces_dir}/{video_key}/{frame_idx}.jpg
            其中 video_key = {subject}_{video_id}，例如 spNO.1_a
        """
        print("\n[2/3] 裁剪人脸（CASME3-LV）...")

        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行 process_annotations: {self.processed_annotations}")

        df = pd.read_csv(self.processed_annotations, dtype={'subject': str})
        video_keys = df['video_name'].unique()
        print(f"需要处理 {len(video_keys)} 个长视频")

        try:
            face_cropper = FaceCropper(
                predictor_path='weights/dlib/shape_predictor_68_face_landmarks.dat',
                output_size=256,
                align_corners=True,
            )
        except FileNotFoundError as e:
            print(f"\n错误: {e}")
            print("请下载 dlib 模型: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            raise

        scale_factor = 1.3  # 长视频头部运动较大，用更大的裁剪区域

        total_videos    = len(video_keys)
        total_frames    = 0
        failed_frames   = 0

        for vid_idx, video_key in enumerate(video_keys, 1):
            # video_key = "spNO.1_a"
            subject, video_id = video_key.split('_', 1)
            color_dir  = self.casme3lv_root / subject / video_id / 'color'
            output_dir = self.cropped_faces_dir / video_key
            output_dir.mkdir(parents=True, exist_ok=True)

            frame_files = natsorted(list(color_dir.glob('*.jpg')))
            if not frame_files:
                print(f"  [{vid_idx}/{total_videos}] 警告: {color_dir} 无帧文件，跳过")
                continue

            print(f"\n  [{vid_idx}/{total_videos}] {video_key}: {len(frame_files)} 帧")

            # 用第一帧确定人脸参数，后续帧共用变换矩阵
            try:
                scale, cw, ch = face_cropper.detect_face_params(str(frame_files[0]))
                scale = scale / 1.15 * scale_factor
                matrix = face_cropper.get_transform_matrix(scale, cw, ch)
            except Exception as e:
                print(f"  错误: 无法检测人脸 [{frame_files[0].name}]: {e}")
                continue

            for frame_file in tqdm(frame_files, desc=f"  裁剪 {video_key}", leave=False):
                out_path = output_dir / frame_file.name
                if out_path.exists():
                    total_frames += 1
                    continue
                try:
                    cropped = face_cropper.crop_face(str(frame_file), matrix)
                    cv2.imwrite(str(out_path), cropped)
                    total_frames += 1
                except Exception as e:
                    print(f"  裁剪失败 [{frame_file.name}]: {e}")
                    failed_frames += 1

        print(f"\n{'='*60}")
        print(f"人脸裁剪完成:")
        print(f"  - 视频数:   {total_videos}")
        print(f"  - 帧总数:   {total_frames}")
        print(f"  - 失败帧数: {failed_frames}")
        print(f"{'='*60}")

    def extract_features(self, scales_sec: Optional[List[float]] = None) -> None:
        """
        提取人脸特征和光流特征。

        特征提取调用方式与 casme3_processor（识别任务）完全一致：
          - 人脸特征：feature_extractor.extract_from_file(path)
              保存 dict {'feature': ..., 'landmarks': ..., 'frame_idx': ...}
          - 光流：OpticalFlowExtractor(method='farneback')，第三通道为 strain
              保存路径 flow_{prev}_{ref}.pt（检测任务命名）

        输入帧逻辑仍为检测任务：reference_frame + 多尺度 prev_frame（与识别任务不同）

        输出路径：
          - 人脸特征：{features_dir}/face_features/{video_key}/{frame_idx}_feature.pt
          - 光流特征：{features_dir}/optical_flow/{sample_id}/flow_{prev}_{ref}.pt
        """
        if scales_sec is None:
            scales_sec = [0.025, 0.1, 0.2, 0.4]

        print("\n[3/3] 提取人脸特征和光流特征（CASME3-LV）...")
        print("  人脸特征：extract_from_file（与识别任务一致）")
        print("  光流算法：Farneback，第三通道 strain（与识别任务一致）")

        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行 process_annotations: {self.processed_annotations}")
        if not self.cropped_faces_dir.exists():
            raise FileNotFoundError(f"请先运行 crop_faces: {self.cropped_faces_dir}")

        df = pd.read_csv(self.processed_annotations, dtype={'subject': str})

        # ── 初始化人脸特征提取器（与 casme3_processor 相同）──────────────
        try:
            from models.feature_extractor import FeatureExtractorWrapper
            import torch
            model_path = 'weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl'
            device = 'cuda' if Path('/dev/nvidia0').exists() else 'cpu'
            feature_extractor = FeatureExtractorWrapper(model_path, device=device)
            print(f"人脸特征提取器初始化完成，device={device}")
        except Exception as e:
            print(f"错误: 无法初始化特征提取器: {e}")
            raise

        # ── 初始化光流提取器（Farneback，第三通道 strain）───────────────────────
        from scripts.utils.optical_flow import OpticalFlowExtractor
        flow_extractor = OpticalFlowExtractor(method='farneback')
        print("光流提取器初始化完成（Farneback 算法，第三通道 strain）")

        time_offsets_frames = [int(s * self.FPS) for s in scales_sec]
        print(f"时间尺度: {scales_sec} 秒 → {time_offsets_frames} 帧 @ {self.FPS}fps")

        total  = len(df)
        ok     = 0
        failed = 0

        video_groups = df.groupby('video_name')
        print(f"\n开始提取特征（{total} 样本，{len(video_groups)} 个视频）...")

        for video_key, group_df in tqdm(video_groups, desc="处理视频"):
            try:
                cropped_dir   = self.cropped_faces_dir / video_key
                face_feat_dir = self.features_dir / 'face_features' / video_key
                face_feat_dir.mkdir(parents=True, exist_ok=True)

                if not cropped_dir.exists():
                    raise FileNotFoundError(f"裁剪帧目录不存在: {cropped_dir}")

                # 建立帧索引映射：frame_idx (int) -> Path
                frame_map: Dict[int, Path] = {}
                for p in cropped_dir.glob('*.jpg'):
                    try:
                        frame_map[int(p.stem)] = p
                    except ValueError:
                        continue

                if not frame_map:
                    raise FileNotFoundError(f"未找到裁剪帧: {cropped_dir}")

                # ── 确定需要提取人脸特征的帧（去重+边界处理）──────────────
                frames_to_extract: set = set()
                frame_map_keys = sorted(frame_map.keys())  # 获取所有可用帧号
                
                for _, row in group_df.iterrows():
                    ref = int(row['reference_frame'])
                    frames_to_extract.add(ref)
                    for off in time_offsets_frames:
                        prev = ref - off
                        if prev in frame_map:
                            frames_to_extract.add(prev)
                        else:
                            # 如果prev帧不存在，找最近的可用帧
                            if frame_map_keys:
                                closest = min(frame_map_keys, key=lambda x: abs(x - prev))
                                frames_to_extract.add(closest)
                                # print(f"  帧{prev}不存在，使用最近帧{closest} (video={video_key})")

                # ── 提取人脸特征（按帧去重，调用方式与 casme3_processor 一致）
                for frame_idx in frames_to_extract:
                    feat_path = face_feat_dir / f"{frame_idx}_feature.pt"
                    if feat_path.exists():
                        continue
                    if frame_idx not in frame_map:
                        continue
                    img_path = str(frame_map[frame_idx])
                    try:
                        landmarks, feature = feature_extractor.extract_from_file(img_path)
                        torch.save({
                            'feature':   feature,
                            'landmarks': landmarks,
                            'frame_idx': frame_idx,
                        }, feat_path)
                    except Exception as fe:
                        print(f"\n  帧特征提取失败 [{video_key}/{frame_idx}]: {fe}")

                # ── 提取光流（按样本，Farneback + strain，与 casme3_processor 一致）
                frame_map_keys = sorted(frame_map.keys())  # 获取所有可用帧号
                
                for _, row in group_df.iterrows():
                    sample_id = str(row['id'])
                    ref       = int(row['reference_frame'])

                    flow_dir = self.features_dir / 'optical_flow' / sample_id
                    flow_dir.mkdir(parents=True, exist_ok=True)

                    # 参考帧不存在时，找最近的可用帧（漏帧处理）
                    if ref not in frame_map:
                        if frame_map_keys:
                            ref = min(frame_map_keys, key=lambda x: abs(x - ref))
                        else:
                            continue
                    ref_path = str(frame_map[ref])

                    for off in time_offsets_frames:
                        prev = ref - off
                        flow_path = flow_dir / f"flow_{prev}_to_{ref}.pt"
                        if flow_path.exists():
                            continue
                        
                        # 边界处理：如果prev帧不存在，找最近的可用帧
                        if prev not in frame_map:
                            if frame_map_keys:
                                closest_prev = min(frame_map_keys, key=lambda x: abs(x - prev))
                                prev_path = str(frame_map[closest_prev])
                                # print(f"  帧{prev}不存在，使用最近帧{closest_prev}提取光流 (video={video_key})")
                            else:
                                continue
                        else:
                            prev_path = str(frame_map[prev])
                        
                        try:
                            flow_extractor.extract_and_save(
                                onset_frame_path=prev_path,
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
                print(f"\n处理视频 {video_key} 失败: {e}")
                traceback.print_exc()
                failed += len(group_df)

        print(f"\n{'='*60}")
        print(f"特征提取完成: ok={ok}, failed={failed}")
        print(f"{'='*60}")

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _build_video_frame_ranges(self) -> Dict[str, Dict[str, int]]:
        """
        扫描 casme3lv_root/{subject}/{video_id}/color/ 目录，
        返回 {video_key: {'first_frame': int, 'last_frame': int}}
        其中 video_key = "{subject}_{video_id}"，例如 "spNO.1_a"
        """
        ranges: Dict[str, Dict[str, int]] = {}

        for subject_dir in sorted(self.casme3lv_root.iterdir()):
            if not subject_dir.is_dir():
                continue
            subject = subject_dir.name  # e.g. spNO.1

            for video_dir in sorted(subject_dir.iterdir()):
                if not video_dir.is_dir():
                    continue
                video_id = video_dir.name  # e.g. a, b, e

                color_dir = video_dir / 'color'
                if not color_dir.exists():
                    continue

                frame_files = list(color_dir.glob('*.jpg'))
                frame_indices = []
                for f in frame_files:
                    try:
                        frame_indices.append(int(f.stem))
                    except ValueError:
                        continue

                if frame_indices:
                    video_key = f"{subject}_{video_id}"
                    ranges[video_key] = {
                        'first_frame': min(frame_indices),
                        'last_frame':  max(frame_indices),
                    }

        return ranges

    def _parse_interval_row(self, row: pd.Series, row_idx: int, emotion_map: Dict) -> Dict:
        """解析区间标注行，返回含内部字段 _type, _onset_frame 等的 dict。"""
        subject  = str(row.get('Subject', '')).strip()
        video_id = str(row.get('Filename', '')).strip().lower()  # 统一转小写，对齐磁盘目录（e.g. 'J'→'j'）
        video_key = f"{subject}_{video_id}"              # e.g. 'spNO.1_a'

        onset  = int(float(row.get('Onset',  0)))
        apex   = int(float(row.get('Apex',   0)))
        offset = int(float(row.get('Offset', 0)))

        expr_type = str(row.get('Expression type', '')).strip()

        # 查情绪标签：key 的 video_id 同样小写，与 emotion_map 构建时保持一致
        emo_key = (subject, video_id, onset)
        emotion = emotion_map.get(emo_key, 'NoLabel')
        label   = self.LABEL_SET_3.get(emotion, -1)

        return {
            'id':           f'casme3lv_{row_idx:04d}',
            'subject':      subject,
            'video_name':   video_key,
            'emotion':      emotion,
            'label_3class': label,
            'is_neutral':   False,
            # 内部字段（不落 CSV）
            '_type':         expr_type,
            '_video_id':     video_id,
            '_onset_frame':  onset,
            '_apex_frame':   apex,
            '_offset_frame': offset,
        }

    def _validate_annotation(self, ann: Dict) -> Dict:
        """验证标注有效性（帧号合理 + 视频路径存在）。"""
        onset  = ann.get('_onset_frame',  0)
        apex   = ann.get('_apex_frame',   0)
        offset = ann.get('_offset_frame', 0)

        # onset 允许为 0（CASME3 帧号从 0 起）
        if onset < 0:
            return {'valid': False, 'reason': f'onset={onset} < 0'}
        # apex 可以等于 onset（此时只保留 apex→offset 参考帧）
        if apex < onset:
            return {'valid': False, 'reason': f'apex={apex} < onset={onset}'}
        if offset < apex:
            return {'valid': False, 'reason': f'offset={offset} < apex={apex}'}

        # 检查 color 帧目录
        subject, video_id = ann['video_name'].split('_', 1)
        color_dir = self.casme3lv_root / subject / video_id / 'color'
        if not color_dir.exists():
            return {'valid': False, 'reason': f'color 目录不存在: {color_dir}'}

        return {'valid': True, 'reason': ''}

    def _expand_to_reference_frame_samples(
        self,
        annotation: Dict,
        video_frame_ranges: Dict[str, Dict[str, int]],
        max_scale_sec: float = 1.0,
    ) -> List[Dict]:
        """
        将一个微表情区间扩展为 5 个参考帧样本（与 SAMM-LV 相同策略）：
          1. apex             → micro_probability = 1.0
          2. onset+1/3*(apex-onset) → 0.4
          3. onset+2/3*(apex-onset) → 0.8
          4. apex+1/3*(offset-apex) → 0.8
          5. apex+2/3*(offset-apex) → 0.4
        """
        onset  = annotation['_onset_frame']
        apex   = annotation['_apex_frame']
        offset = annotation['_offset_frame']
        vname  = annotation['video_name']

        if vname not in video_frame_ranges:
            return []

        first_frame = video_frame_ranges[vname]['first_frame']
        last_frame  = video_frame_ranges[vname]['last_frame']

        # 最大偏移帧数（由调用方传入的 max_scale_sec 决定）
        max_offset_frames = int(max_scale_sec * self.FPS)

        # apex==onset 时跳过 onset→apex 段的参考帧，只保留 apex→offset 段
        onset_apex_refs = [] if apex == onset else [
            ('onset_apex_1_3',   onset + int((apex - onset) * 1 / 3),  0.4),
            ('onset_apex_2_3',   onset + int((apex - onset) * 2 / 3),  0.8),
        ]

        ref_frames = [
            ('apex',             apex,                                   1.0),
            *onset_apex_refs,
            ('apex_offset_1_3',  apex  + int((offset - apex) * 1 / 3),  0.8),
            ('apex_offset_2_3',  apex  + int((offset - apex) * 2 / 3),  0.4),
        ]

        samples = []
        for ref_name, ref_frame, micro_prob in ref_frames:
            if ref_frame < first_frame or ref_frame > last_frame:
                continue
            if ref_frame - max_offset_frames < first_frame:
                continue

            samples.append({
                'id':               f"{annotation['id']}_{ref_name}",
                'subject':          annotation['subject'],
                'video_name':       vname,
                'reference_frame':  ref_frame,
                'reference_name':   ref_name,
                'micro_probability':micro_prob,
                'emotion':          annotation['emotion'],
                'label_3class':     annotation['label_3class'],
                'is_neutral':       False,
            })

        return samples

    def _extract_all_expression_intervals(
        self, df_intervals: pd.DataFrame
    ) -> Dict[str, List[Tuple[int, int]]]:
        """提取所有（Micro + Macro）表情区间，用于中性采样时避让。"""
        intervals: Dict[str, List[Tuple[int, int]]] = {}
        for _, row in df_intervals.iterrows():
            try:
                subject  = str(row.get('Subject', '')).strip()
                video_id = str(row.get('Filename', '')).strip()
                video_key = f"{subject}_{video_id}"
                onset  = int(float(row.get('Onset',  0)))
                offset = int(float(row.get('Offset', 0)))
                if video_key not in intervals:
                    intervals[video_key] = []
                intervals[video_key].append((onset, offset))
            except Exception:
                continue
        for v in intervals:
            intervals[v].sort()
        return intervals

    def _sample_neutral_frames(
        self,
        all_expression_intervals: Dict[str, List[Tuple[int, int]]],
        num_target: int,
        sampling_window_sec: float = 1.0,
        video_frame_ranges: Dict[str, Dict[str, int]] = None,
    ) -> List[Dict]:
        """采样中性帧（整个采样窗口不与任何表情区间重叠）。"""
        window_frames     = int(sampling_window_sec * self.FPS)
        max_offset_frames = window_frames  # 等于最大尺度窗口长度，确保候选帧能向前回溯整个窗口

        print(f"  采样窗口: {sampling_window_sec}s = {window_frames} 帧 @ {self.FPS}fps")

        # ── 为每个视频生成候选帧 ──────────────────────────────────────
        video_candidates: Dict[str, List[int]] = {}
        subject_videos:   Dict[str, List[str]] = {}
        step = max(1, window_frames // 2)

        for video_key, expr_itvs in tqdm(all_expression_intervals.items(), desc="生成候选中性帧"):
            if video_frame_ranges is None or video_key not in video_frame_ranges:
                continue
            first = video_frame_ranges[video_key]['first_frame']
            last  = video_frame_ranges[video_key]['last_frame']

            subject = video_key.split('_')[0]  # spNO.1
            subject_videos.setdefault(subject, []).append(video_key)

            candidates = []
            for frame in range(first + max_offset_frames, last + 1, step):
                win_start = frame - window_frames
                win_end   = frame
                overlap   = any(win_start <= offset and win_end >= onset for onset, offset in expr_itvs)
                if not overlap:
                    candidates.append(frame)

            video_candidates[video_key] = candidates

        # ── 按被试均匀分配 ────────────────────────────────────────────
        num_subjects = len(subject_videos)
        if num_subjects == 0:
            return []

        per_subj  = num_target // num_subjects
        neutral   = []
        counter   = 0

        for subject, videos in tqdm(subject_videos.items(), desc="采样中性帧"):
            cands = []
            for v in videos:
                for f in video_candidates.get(v, []):
                    cands.append({'video_name': v, 'frame_idx': f})
            if not cands:
                continue
            np.random.shuffle(cands)
            for c in cands[:per_subj]:
                neutral.append({
                    'id':                f'casme3lv_neutral_{counter:04d}',
                    'subject':           subject,
                    'video_name':        c['video_name'],
                    'reference_frame':   c['frame_idx'],
                    'reference_name':    'neutral',
                    'micro_probability': 0.0,
                    'emotion':           'Neutral',
                    'label_3class':      -1,
                    'is_neutral':        True,
                })
                counter += 1

        # 补充不足的部分
        if len(neutral) < num_target:
            all_cands = [
                {'subject': vk.split('_')[0], 'video_name': vk, 'frame_idx': f}
                for vk, flist in video_candidates.items()
                for f in flist
            ]
            np.random.shuffle(all_cands)
            for c in all_cands[:num_target - len(neutral)]:
                neutral.append({
                    'id':                f'casme3lv_neutral_{counter:04d}',
                    'subject':           c['subject'],
                    'video_name':        c['video_name'],
                    'reference_frame':   c['frame_idx'],
                    'reference_name':    'neutral',
                    'micro_probability': 0.0,
                    'emotion':           'Neutral',
                    'label_3class':      -1,
                    'is_neutral':        True,
                })
                counter += 1

        np.random.shuffle(neutral)
        print(f"  最终采样中性帧: {len(neutral)} (目标: {num_target})")
        return neutral[:num_target]

    def _print_class_distribution(self, annotations: List[Dict]) -> None:
        """打印类别分布统计。"""
        micro   = [a for a in annotations if not a['is_neutral']]
        neutral = [a for a in annotations if     a['is_neutral']]
        print(f"\n样本分布:")
        print(f"  - 微表情: {len(micro)}")
        print(f"  - 中性:   {len(neutral)}")

        if micro:
            label_names = {0: 'positive', 1: 'negative', 2: 'surprise', 3: 'others'}
            counts = Counter(a['label_3class'] for a in micro)
            print(f"\n微表情 4 分类分布:")
            for lbl in sorted(counts):
                print(f"  - {label_names.get(lbl, lbl)}: {counts[lbl]}")

            emo_counts = Counter(a['emotion'] for a in micro)
            print(f"\n微表情情绪分布:")
            for emo, cnt in sorted(emo_counts.items(), key=lambda x: -x[1]):
                print(f"  - {emo}: {cnt}")
