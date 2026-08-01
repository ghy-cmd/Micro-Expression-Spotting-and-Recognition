"""
基础数据集类
提供LOSO交叉验证的通用功能
"""

import torch
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod


class BaseDetectionDataset(Dataset, ABC):
    """
    检测数据集基类
    
    提供LOSO交叉验证的通用功能
    子类需要实现具体的特征加载逻辑
    """
    
    def __init__(self,
                 annotation_file: str,
                 test_subjects: List[str],
                 mode: str = 'train',
                 verbose: bool = True):
        """
        Args:
            annotation_file: 标注文件路径
            test_subjects: 测试被试ID列表（用于LOSO）
            mode: 'train' 或 'test'
            verbose: 是否打印统计信息
        """
        self.annotation_file = Path(annotation_file)
        self.test_subjects = [str(s) for s in test_subjects]
        self.mode = mode
        
        # 加载标注
        self.df = self._load_annotations()
        
        # 过滤样本（LOSO）
        self.samples = self._filter_samples()
        
        if verbose:
            self._print_statistics()
    
    @abstractmethod
    def _load_annotations(self) -> pd.DataFrame:
        """加载标注文件（子类实现）"""
        pass
    
    def _filter_samples(self) -> List[Dict]:
        """根据LOSO划分过滤样本"""
        samples = []
        
        for _, row in self.df.iterrows():
            subject = str(row['subject'])
            is_test_subject = subject in self.test_subjects
            
            # 根据mode选择样本
            if self.mode == 'train' and is_test_subject:
                continue
            elif self.mode == 'test' and not is_test_subject:
                continue
            
            samples.append(row.to_dict())
        
        return samples
    
    def _print_statistics(self):
        """打印数据集统计信息"""
        print(f"\n{'='*60}")
        print(f"Dataset: {self.__class__.__name__} [{self.mode.upper()}]")
        print(f"测试被试: {self.test_subjects}")
        print(f"样本数量: {len(self.samples)}")
        
        # 被试统计
        subjects = set([s['subject'] for s in self.samples])
        print(f"被试数量: {len(subjects)}")
        
        # 视频统计
        if 'video_name' in self.samples[0]:
            videos = set([s['video_name'] for s in self.samples])
            print(f"视频数量: {len(videos)}")
        
        print(f"{'='*60}\n")
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """获取单个样本（子类实现）"""
        pass
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def get_sample_info(self, idx: int) -> Dict:
        """获取样本元信息"""
        return self.samples[idx].copy()


def get_all_subjects(annotation_file: str, subject_col: str = 'subject') -> List[str]:
    """
    从标注文件获取所有被试ID
    
    Args:
        annotation_file: 标注文件路径
        subject_col: 被试ID列名
        
    Returns:
        所有被试ID的排序列表
    """
    df = pd.read_csv(annotation_file, dtype={subject_col: str})
    subjects = df[subject_col].unique().tolist()
    return sorted(subjects)
