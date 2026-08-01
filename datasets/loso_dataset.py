"""
LOSO (Leave-One-Subject-Out) 数据集加载模块
支持两个数据集组:
1. Composite: CASME2 + SMIC + SAMM
2. CASME3: CASME3单独
"""

import os
import warnings
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from typing import List, Tuple, Dict, Optional
from pathlib import Path

# 关闭 torch.load 触发的 FutureWarning（PyTorch 未来会把 weights_only 默认值改为 True）
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"You are using `torch\.load` with `weights_only=False`.*",
)


class LOSOMicroExpressionDataset(Dataset):
    """基于LOSO的微表情数据集"""
    
    def __init__(
        self,
        dataset_group: str,  # 'composite' 或 'casme3'
        test_subjects: List[str],  # 测试被试列表
        processed_root: str = 'data/processed',
        mode: str = 'train',  # 'train' 或 'test'
        transform=None,
        verbose: bool = True,  # 是否打印统计信息
        casme3_num_classes: int = 3,  # 仅对CASME3生效: 3/4/7分类
    ):
        """
        Args:
            dataset_group: 数据集组名 ('composite' 表示 CASME2+SMIC+SAMM, 'casme3' 表示CASME3)
            test_subjects: 测试被试ID列表，用于LOSO划分
            processed_root: 预处理数据根目录
            mode: 'train' 或 'test'
            transform: 数据变换
            verbose: 是否打印统计信息（DDP模式下建议只在rank 0打印）
        """
        self.dataset_group = dataset_group.lower()
        self.test_subjects = test_subjects
        self.processed_root = Path(processed_root)
        self.mode = mode
        self.transform = transform
        self.casme3_num_classes = int(casme3_num_classes)

        if self.dataset_group == 'casme3' and self.casme3_num_classes not in (3, 4, 7):
            raise ValueError(f"casme3_num_classes 只支持 3/4/7，当前={self.casme3_num_classes}")
        
        # 定义数据集组
        if self.dataset_group == 'composite':
            self.datasets = ['CASME2', 'SMIC_HS', 'SAMM']
        elif self.dataset_group == 'casme3':
            self.datasets = ['CASME3']
        else:
            raise ValueError(f"不支持的数据集组: {dataset_group}. 请使用 'composite' 或 'casme3'")
        
        # 加载数据
        self.samples = self._load_samples()
        
        # 打印统计信息（可选）
        if verbose:
            print(f"\n{'='*60}")
            print(f"数据集组: {self.dataset_group.upper()}")
            print(f"模式: {self.mode.upper()}")
            print(f"测试被试: {test_subjects}")
            print(f"样本数量: {len(self.samples)}")
            self._print_statistics()
            print(f"{'='*60}\n")
    
    def _load_samples(self) -> List[Dict]:
        """加载样本数据"""
        all_samples = []
        
        for dataset_name in self.datasets:
            # 读取标注文件
            if dataset_name == 'CASME2':
                annotation_file = self.processed_root / 'casme2_annotations.csv'
            elif dataset_name == 'SMIC_HS':
                annotation_file = self.processed_root / 'smic_hs_annotations.csv'
            elif dataset_name == 'SAMM':
                annotation_file = self.processed_root / 'samm_annotations.csv'
            elif dataset_name == 'CASME3':
                annotation_file = self.processed_root / 'casme3_annotations.csv'
            else:
                continue
            
            if not annotation_file.exists():
                print(f"警告: 标注文件不存在 {annotation_file}")
                continue
            
            df = pd.read_csv(annotation_file)
            
            # 根据LOSO划分过滤样本
            for _, row in df.iterrows():
                subject = str(row['subject'])
                is_test_subject = subject in self.test_subjects
                
                # 根据mode选择样本
                if self.mode == 'train' and is_test_subject:
                    continue  # 训练集排除测试被试
                elif self.mode == 'test' and not is_test_subject:
                    continue  # 测试集只包含测试被试
                
                # 构建样本信息（CASME3支持按emotion字段动态映射到3/4/7分类）
                raw_emotion = str(row.get('emotion', '')).strip()
                emotion = raw_emotion.lower()

                label = int(row.get('label', -1))

                if dataset_name == 'CASME3':
                    if self.casme3_num_classes == 7:
                        # 7-class: Positive/Happiness + Negative emotions + Surprise + Others
                        # 为了和 3/4-class 的前两类顺序保持一致，这里把 Happiness 放到 label=0
                        # Label order:
                        #   0: Happiness
                        #   1: Anger
                        #   2: Disgust
                        #   3: Fear
                        #   4: Sadness
                        #   5: Surprise
                        #   6: Others
                        map7 = {
                            'happy': 0,
                            'happiness': 0,
                            'anger': 1,
                            'disgust': 2,
                            'fear': 3,
                            'sad': 4,
                            'sadness': 4,
                            'surprise': 5,
                            'others': 6,
                            'other': 6,
                        }
                        label = map7.get(emotion, 6)  # 未知情绪统一归到Others
                    elif self.casme3_num_classes == 4:
                        # 4-class: Positive/Negative/Surprise/Others
                        # Positive(55) Negative(457) Surprise(187) Others(161)
                        if emotion in ('happy', 'happiness'):
                            label = 0  # Positive
                        elif emotion in ('anger', 'disgust', 'fear', 'sad', 'sadness'):
                            label = 1  # Negative
                        elif emotion == 'surprise':
                            label = 2  # Surprise
                        elif emotion in ('others', 'other'):
                            label = 3  # Others
                        else:
                            label = 3  # 未知情绪归到Others
                    else:
                        # 3-class: Positive/Negative/Surprise（不含Others）
                        # Positive(55) Negative(457) Surprise(187) = 699
                        if emotion in ('happy', 'happiness'):
                            label = 0  # Positive
                        elif emotion in ('anger', 'disgust', 'fear', 'sad', 'sadness'):
                            label = 1  # Negative
                        elif emotion == 'surprise':
                            label = 2  # Surprise
                        else:
                            # Others/未知：按你的口径，3-class不包含Others
                            continue

                sample = {
                    'id': row['id'],
                    'dataset': row['dataset'],
                    'subject': subject,
                    'video_name': row['video_name'],
                    'label': label,
                    'emotion': raw_emotion,
                    'onset_frame': int(row['onset_frame']),
                    'apex_frame': int(row['apex_frame']),
                    'offset_frame': int(row['offset_frame']),
                    'face_feature_path': str(row['face_feature_path']),
                    'optical_flow_path': str(row['optical_flow_path'])
                }

                all_samples.append(sample)
        
        return all_samples
    
    def _print_statistics(self):
        """打印数据集统计信息"""
        # 统计标签分布
        labels = [s['label'] for s in self.samples]
        label_counts = {}
        for label in labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        
        print(f"标签分布:")
        if self.dataset_group == 'casme3':
            if self.casme3_num_classes == 7:
                # IMPORTANT: 必须与第130-141行的map7映射保持一致
                # 0: Happiness, 1: Anger, 2: Disgust, 3: Fear, 4: Sadness, 5: Surprise, 6: Others
                emotion_names = {0: 'Happiness', 1: 'Anger', 2: 'Disgust', 3: 'Fear', 4: 'Sadness', 5: 'Surprise', 6: 'Others'}
            elif self.casme3_num_classes == 4:
                emotion_names = {0: 'Positive', 1: 'Negative', 2: 'Surprise', 3: 'Others'}
            else:
                emotion_names = {0: 'Positive', 1: 'Negative', 2: 'Surprise'}
        else:
            emotion_names = {0: 'Positive/Happiness', 1: 'Negative/Others', 2: 'Surprise'}
        for label, count in sorted(label_counts.items()):
            emotion = emotion_names.get(label, f'Label_{label}')
            print(f"  {emotion} (label={label}): {count} samples")
        
        # 统计数据集分布
        dataset_counts = {}
        for s in self.samples:
            dataset = s['dataset']
            dataset_counts[dataset] = dataset_counts.get(dataset, 0) + 1
        
        if len(dataset_counts) > 1:
            print(f"数据集分布:")
            for dataset, count in sorted(dataset_counts.items()):
                print(f"  {dataset}: {count} samples")
        
        # 统计被试数量
        subjects = set(s['subject'] for s in self.samples)
        print(f"被试数量: {len(subjects)}")
    
    def _load_face_features(self, face_feature_path: str) -> torch.Tensor:
        """加载人脸特征图
        
        特征文件包含字典:
        - 'feature': 人脸特征图 (256, 64, 64) - HRNet提取的特征图
        - 'landmarks': 人脸关键点 (98, 2)
        - 'frame_idx': 帧索引
        
        返回形状: (2, 256, 64, 64) - onset和apex帧的特征图，堆叠在第0维
        """
        face_feature_dir = Path(face_feature_path)
        
        # 获取样本的onset和apex帧号
        sample_idx = None
        for idx, s in enumerate(self.samples):
            if s['face_feature_path'] == face_feature_path:
                sample_idx = idx
                break
        
        if sample_idx is None:
            raise ValueError(f"无法找到样本: {face_feature_path}")
        
        sample = self.samples[sample_idx]
        onset_frame = sample['onset_frame']
        apex_frame = sample['apex_frame']
        
        # 加载onset和apex帧的特征
        onset_feature_file = face_feature_dir / f"onset_frame_{onset_frame}_feature.pt"
        apex_feature_file = face_feature_dir / f"apex_frame_{apex_frame}_feature.pt"
        
        if not onset_feature_file.exists():
            raise FileNotFoundError(f"Onset特征文件不存在: {onset_feature_file}")
        if not apex_feature_file.exists():
            raise FileNotFoundError(f"Apex特征文件不存在: {apex_feature_file}")
        
        # 加载特征字典
        onset_data = torch.load(onset_feature_file, map_location='cpu')
        apex_data = torch.load(apex_feature_file, map_location='cpu')
        
        # 提取特征图 (256, 64, 64)
        onset_feature = onset_data['feature']  # (256, 64, 64)
        apex_feature = apex_data['feature']    # (256, 64, 64)
        
        # 堆叠为 (2, 256, 64, 64) 形状
        face_features = torch.stack([onset_feature, apex_feature], dim=0)
        
        return face_features
    
    def _load_optical_flow(self, optical_flow_path: str) -> torch.Tensor:
        """加载光流特征
        
        光流特征存储格式: flow_{onset}_{apex}.pt
        包含3通道光流: [flow_u, flow_v, channel3]
        - flow_u: x方向(水平)光流分量
        - flow_v: y方向(竖直)光流分量  
        - channel3: strain(应变) 或 magnitude(幅值)
        
        返回形状: (3, H, W) - 3通道光流特征
        """
        optical_flow_dir = Path(optical_flow_path)
        
        # 获取样本的onset和apex帧号
        sample_idx = None
        for idx, s in enumerate(self.samples):
            if s['optical_flow_path'] == optical_flow_path:
                sample_idx = idx
                break
        
        if sample_idx is None:
            raise ValueError(f"无法找到样本: {optical_flow_path}")
        
        sample = self.samples[sample_idx]
        onset_frame = sample['onset_frame']
        apex_frame = sample['apex_frame']
        
        # 光流文件命名格式: flow_{onset}_to_{apex}.pt
        flow_file = optical_flow_dir / f"flow_{onset_frame}_to_{apex_frame}.pt"
        
        if not flow_file.exists():
            raise FileNotFoundError(f"光流文件不存在: {flow_file}")
        
        # 加载光流 (3, H, W) - [u, v, strain/magnitude]
        optical_flow = torch.load(flow_file, map_location='cpu')
        
        return optical_flow
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], int]:
        """获取单个样本
        
        Returns:
            features: 字典包含
                - 'face_features': (2, 256, 64, 64) HRNet特征图 [onset_feature, apex_feature]
                - 'optical_flow': (3, H, W) 光流特征 [flow_u, flow_v, strain/magnitude]
            label: 情绪标签 (0: Positive/Happiness, 1: Negative/Others, 2: Surprise)
        """
        sample = self.samples[idx]
        
        # 加载特征
        face_features = self._load_face_features(sample['face_feature_path'])
        optical_flow = self._load_optical_flow(sample['optical_flow_path'])
        
        features = {
            'face_features': face_features,
            'optical_flow': optical_flow
        }
        
        label = sample['label']
        
        # 应用变换
        if self.transform:
            features = self.transform(features)
        
        return features, label
    
    def get_sample_info(self, idx: int) -> Dict:
        """获取样本的元信息"""
        return self.samples[idx].copy()


def create_loso_dataloaders(
    dataset_group: str,
    test_subjects: List[str],
    processed_root: str = 'data/processed',
    batch_size: int = 32,
    num_workers: int = 4,
    transform=None
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """创建LOSO训练和测试数据加载器
    
    Args:
        dataset_group: 数据集组 ('composite' 或 'casme3')
        test_subjects: 测试被试列表
        processed_root: 预处理数据根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        transform: 数据变换
    
    Returns:
        train_loader, test_loader
    """
    # 创建训练集
    train_dataset = LOSOMicroExpressionDataset(
        dataset_group=dataset_group,
        test_subjects=test_subjects,
        processed_root=processed_root,
        mode='train',
        transform=transform
    )
    
    # 创建测试集
    test_dataset = LOSOMicroExpressionDataset(
        dataset_group=dataset_group,
        test_subjects=test_subjects,
        processed_root=processed_root,
        mode='test',
        transform=transform
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_all_subjects(dataset_group: str, processed_root: str = 'data/processed',
                     casme3_num_classes: int = 3) -> List[str]:
    """获取数据集组中所有被试ID
    
    Args:
        dataset_group: 'composite' 或 'casme3'
        processed_root: 预处理数据根目录
        casme3_num_classes: CASME3的分类数（3/4/7），3分类时会过滤掉只有others的被试
    
    Returns:
        所有被试ID的列表
    """
    processed_root = Path(processed_root)
    all_subjects = set()
    
    if dataset_group.lower() == 'composite':
        datasets = ['casme2', 'smic_hs', 'samm']
    elif dataset_group.lower() == 'casme3':
        datasets = ['casme3']
    else:
        raise ValueError(f"不支持的数据集组: {dataset_group}")
    
    # CASME3 3分类时有效的情绪列表（不含others）
    casme3_3class_valid = {'happy', 'happiness', 'anger', 'disgust', 'fear', 'sad', 'sadness', 'surprise'}
    
    for dataset_name in datasets:
        annotation_file = processed_root / f'{dataset_name}_annotations.csv'
        if annotation_file.exists():
            df = pd.read_csv(annotation_file)
            
            if dataset_group.lower() == 'casme3' and casme3_num_classes == 3:
                # 3分类时，只保留至少有一个非others样本的被试
                for subject in df['subject'].astype(str).unique():
                    subject_df = df[df['subject'].astype(str) == subject]
                    emotions = subject_df['emotion'].str.lower().str.strip()
                    if emotions.isin(casme3_3class_valid).any():
                        all_subjects.add(subject)
            else:
                subjects = df['subject'].astype(str).unique()
                all_subjects.update(subjects)
    
    return sorted(list(all_subjects))


def get_subject_dataset_mapping(dataset_group: str, processed_root: str = 'data/processed') -> Dict[str, str]:
    """获取被试ID到数据集名称的映射
    
    Args:
        dataset_group: 'composite' 或 'casme3'
        processed_root: 预处理数据根目录
    
    Returns:
        字典: {subject_id: dataset_name}
    """
    processed_root = Path(processed_root)
    subject_dataset_map = {}
    
    if dataset_group.lower() == 'composite':
        datasets = [('casme2', 'CASME2'), ('smic_hs', 'SMIC_HS'), ('samm', 'SAMM')]
    elif dataset_group.lower() == 'casme3':
        datasets = [('casme3', 'CASME3')]
    else:
        raise ValueError(f"不支持的数据集组: {dataset_group}")
    
    for dataset_file, dataset_name in datasets:
        annotation_file = processed_root / f'{dataset_file}_annotations.csv'
        if annotation_file.exists():
            df = pd.read_csv(annotation_file)
            subjects = df['subject'].astype(str).unique()
            for subject in subjects:
                subject_dataset_map[subject] = dataset_name
    
    return subject_dataset_map

