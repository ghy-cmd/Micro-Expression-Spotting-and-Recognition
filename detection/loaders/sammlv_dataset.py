"""
SAMM-LV检测数据集
基于预处理的CSV标注和特征
"""

import torch
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
from .base_dataset import BaseDetectionDataset


class SAMMLVDataset(BaseDetectionDataset):
    """
    SAMM-LV微表情检测数据集
    
    数据格式：
    - CSV标注: data/processed/sammlv_annotations.csv
      字段: id, subject, video_name, reference_frame, reference_name,
           micro_probability, emotion, label_3class, is_neutral
    - 人脸特征: data/processed/sammlv_features/face_features/{video_name}/{frame_idx}_feature.pt
    - 光流特征: data/processed/sammlv_features/optical_flow/{sample_id}/flow_{from}_{to}.pt
    
    特征尺度：
    - 由 scales_sec 参数决定（默认 [0.025, 0.1, 0.2, 0.4]）
    - 人脸特征: len(scales_sec)+1 个时间点（参考帧 + 各偏移帧）
    - 光流特征: len(scales_sec) 个尺度（各偏移帧 → 参考帧）
    
    scales_sec 必须与预处理时传入 extract_features(scales_sec=...) 的值一致。
    """
    
    def __init__(self,
                 processed_root: str = 'data/processed',
                 test_subjects: List[str] = None,
                 mode: str = 'train',
                 fps: int = 200,
                 scales_sec: List[float] = None,
                 precomputed_scales: List[float] = None,
                 verbose: bool = True):
        """
        Args:
            processed_root: 预处理数据根目录
            test_subjects: 测试被试ID列表（用于LOSO）
            mode: 'train' 或 'test'
            fps: 视频帧率（SAMM-LV为200fps）
            scales_sec: 本次训练使用的尺度子集（秒），与 config.model.scales 一致。
                        默认为 [0.025, 0.1, 0.2, 0.4]。
                        每个值对应磁盘上 {frame}_feature.pt 和 flow_{prev}_to_{ref}.pt 文件。
            precomputed_scales: 预处理时提取的尺度超集（秒），与 config.model.precomputed_scales 一致。
                        用于启动时校验 scales_sec ⊆ precomputed_scales，提前发现配置错误。
                        为 None 时跳过校验。
            verbose: 是否打印统计信息
        """
        self.processed_root = Path(processed_root)
        self.fps = fps

        # 时间偏移配置（秒 -> 帧数）
        self.time_offsets_sec = list(scales_sec) if scales_sec is not None else [0.025, 0.1, 0.2, 0.4]
        self.time_offsets_frames = [int(t * fps) for t in self.time_offsets_sec]
        self.num_scales = len(self.time_offsets_sec)

        # 校验 scales_sec ⊆ precomputed_scales（容忍浮点误差 1e-6）
        if precomputed_scales is not None:
            def _close(a, b): return abs(a - b) < 1e-6
            missing = [
                s for s in self.time_offsets_sec
                if not any(_close(s, p) for p in precomputed_scales)
            ]
            if missing:
                raise ValueError(
                    f"scales_sec 中有尺度未被预处理：{missing}\n"
                    f"  训练 scales : {self.time_offsets_sec}\n"
                    f"  预处理超集  : {precomputed_scales}\n"
                    f"请先用 --scales {' '.join(str(s) for s in sorted(set(precomputed_scales) | set(self.time_offsets_sec)))} "
                    f"重新运行 preprocess_dataset.py --stage extract_features"
                )

        # 打印 scales 配置
        if verbose:
            precomputed_str = f" (超集: {precomputed_scales})" if precomputed_scales else ""
            print(f"  Scales: {self.time_offsets_sec} s → {self.time_offsets_frames} frames{precomputed_str}")
        
        # 初始化基类
        annotation_file = str(self.processed_root / 'sammlv_annotations.csv')
        super().__init__(
            annotation_file=annotation_file,
            test_subjects=test_subjects or [],
            mode=mode,
            verbose=verbose
        )
    
    def _load_annotations(self) -> pd.DataFrame:
        """加载SAMM-LV CSV标注"""
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"标注文件不存在: {self.annotation_file}")
        
        df = pd.read_csv(self.annotation_file, dtype={'subject': str})
        
        # 验证必要字段
        required_cols = ['id', 'subject', 'video_name', 'reference_frame',
                        'reference_name', 'micro_probability', 'emotion',
                        'label_3class', 'is_neutral']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"标注文件缺少必要的列: {missing_cols}")
        
        return df
    
    def _print_statistics(self):
        """打印SAMM-LV特定的统计信息"""
        super()._print_statistics()
        
        # 微表情 vs 中性样本
        micro_samples = [s for s in self.samples if not s['is_neutral']]
        neutral_samples = [s for s in self.samples if s['is_neutral']]
        
        print(f"{'='*60}")
        print(f"样本类型:")
        print(f"  微表情样本: {len(micro_samples)}")
        print(f"  中性样本: {len(neutral_samples)}")
        
        # micro_probability分布
        if len(micro_samples) > 0:
            from collections import Counter
            probs = [s['micro_probability'] for s in micro_samples]
            prob_counts = Counter(probs)
            print(f"\nmicro_probability分布:")
            for prob in sorted(prob_counts.keys(), reverse=True):
                print(f"  {prob}: {prob_counts[prob]} samples")
        
        # 情绪分布
        if len(micro_samples) > 0:
            from collections import Counter
            labels = [s['label_3class'] for s in micro_samples]
            label_counts = Counter(labels)
            label_names = {0: 'Positive', 1: 'Negative', 2: 'Surprise'}
            print(f"\n情绪分布:")
            for label in sorted(label_counts.keys()):
                name = label_names.get(label, f'Label_{label}')
                print(f"  {name}: {label_counts[label]} samples")
        
        print(f"{'='*60}\n")
    
    def _load_face_features(self, video_name: str, reference_frame: int) -> torch.Tensor:
        """
        加载多尺度人脸特征
        
        Args:
            video_name: 视频名称
            reference_frame: 参考帧索引
            
        Returns:
            features: (num_scales+1, C, H, W) — 参考帧 + num_scales 个偏移帧
        """
        video_feature_dir = self.processed_root / 'sammlv_features' / 'face_features' / video_name
        
        if not video_feature_dir.exists():
            raise FileNotFoundError(f"人脸特征目录不存在: {video_feature_dir}")
        
        features = []
        
        # 加载5个时间点：当前帧 + 往前4个时间偏移
        frame_indices = [reference_frame] + [reference_frame - offset for offset in self.time_offsets_frames]
        
        for frame_idx in frame_indices:
            feature_path = video_feature_dir / f"{frame_idx}_feature.pt"
            
            if not feature_path.exists():
                raise FileNotFoundError(
                    f"特征文件不存在: {feature_path}\n"
                    f"视频: {video_name}, 参考帧: {reference_frame}, 需要的帧: {frame_idx}\n"
                    f"这说明预处理数据不完整，请重新运行特征提取阶段：\n"
                    f"python scripts/run_preprocessing.py --dataset sammlv --stage extract_features"
                )
            
            data = torch.load(feature_path, map_location='cpu', weights_only=False)
            # 兼容不同存储格式
            if isinstance(data, dict):
                feature = data.get('feature', data.get('features', data))
            else:
                feature = data
            features.append(feature)
        
        # 堆叠为 (5, C, H, W)
        return torch.stack(features, dim=0)
    
    def _load_optical_flow(self, subject: str, video_name: str,
                          reference_frame: int, reference_name: str) -> torch.Tensor:
        """
        加载多尺度光流特征
        
        Args:
            subject: 被试ID
            video_name: 视频名称
            reference_frame: 参考帧索引
            reference_name: 参考帧名称
            
        Returns:
            flows: (num_scales, 3, H, W) — num_scales 个时间尺度的光流特征
        """
        # 光流目录命名：{subject}_{video_name}_{reference_name}_{reference_frame}
        sample_id = f"{subject}_{video_name}_{reference_name}_{reference_frame}"
        optical_flow_dir = self.processed_root / 'sammlv_features' / 'optical_flow' / sample_id
        
        if not optical_flow_dir.exists():
            raise FileNotFoundError(f"光流特征目录不存在: {optical_flow_dir}")
        
        flows = []
        
        # 加载4个时间尺度的光流
        for offset_frames in self.time_offsets_frames:
            prev_frame = reference_frame - offset_frames
            flow_path = optical_flow_dir / f"flow_{prev_frame}_to_{reference_frame}.pt"
            
            if not flow_path.exists():
                raise FileNotFoundError(
                    f"光流文件不存在: {flow_path}\n"
                    f"样本ID: {sample_id}\n"
                    f"参考帧: {reference_frame}, 偏移: {offset_frames}, 目标帧: {prev_frame}\n"
                    f"这说明预处理数据不完整，请重新运行特征提取阶段：\n"
                    f"python scripts/run_preprocessing.py --dataset sammlv --stage extract_features"
                )
            
            flow_data = torch.load(flow_path, map_location='cpu', weights_only=False)
            # 兼容不同存储格式
            if isinstance(flow_data, dict):
                flow = flow_data.get('flow', flow_data.get('optical_flow', flow_data))
            else:
                flow = flow_data
            flows.append(flow)
        
        # 堆叠为 (4, 3, H, W)
        return torch.stack(flows, dim=0)
    
    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        获取单个样本
        
        Returns:
            features: {
                'face_features': (5, 256, 64, 64) - 多尺度人脸特征
                'optical_flows': (4, 3, H, W) - 多尺度光流特征
            }
            target: {
                'label': int - 情绪标签 (0: Positive, 1: Negative, 2: Surprise)
                'micro_probability': float - 微表情概率
                'is_neutral': bool - 是否为中性样本
                'sample_id': str - 样本ID
            }
        """
        sample = self.samples[idx]
        
        # 加载人脸特征
        face_features = self._load_face_features(
            video_name=sample['video_name'],
            reference_frame=int(sample['reference_frame'])
        )
        
        # 加载光流特征
        optical_flows = self._load_optical_flow(
            subject=sample['subject'],
            video_name=sample['video_name'],
            reference_frame=int(sample['reference_frame']),
            reference_name=sample['reference_name']
        )
        
        features = {
            'face_features': face_features,   # (num_scales+1, C, H, W)
            'optical_flows': optical_flows,    # (num_scales, 3, H, W)
        }
        
        target = {
            'label': int(sample['label_3class']),
            'micro_probability': float(sample['micro_probability']),
            'is_neutral': bool(sample['is_neutral']),
            'sample_id': sample['id']
        }
        
        return features, target


# 便捷函数
def create_sammlv_dataloaders(
    test_subjects: List[str],
    processed_root: str = 'data/processed',
    batch_size: int = 32,
    num_workers: int = 4,
    scales_sec: List[float] = None,
    precomputed_scales: List[float] = None,
    verbose: bool = True
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    创建SAMM-LV的训练和测试数据加载器（LOSO）
    
    Args:
        test_subjects: 测试被试ID列表
        processed_root: 预处理数据根目录
        batch_size: 批大小
        num_workers: 数据加载线程数
        scales_sec: 本次训练使用的尺度子集（秒），与 config.model.scales 一致。
                    默认 [0.025, 0.1, 0.2, 0.4]。
        precomputed_scales: 预处理时提取的全部尺度超集，用于启动时校验。
                    来自 config.model.precomputed_scales。为 None 时跳过校验。
        verbose: 是否打印统计信息
        
    Returns:
        train_loader, test_loader
    """
    common_kwargs = dict(
        processed_root=processed_root,
        test_subjects=test_subjects,
        scales_sec=scales_sec,
        precomputed_scales=precomputed_scales,
        verbose=verbose,
    )
    train_dataset = SAMMLVDataset(mode='train', **common_kwargs)
    test_dataset  = SAMMLVDataset(mode='test',  verbose=False, **{k: v for k, v in common_kwargs.items() if k != 'verbose'})
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    return train_loader, test_loader
