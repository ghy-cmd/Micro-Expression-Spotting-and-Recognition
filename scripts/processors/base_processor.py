"""
数据集处理器基类
定义统一的预处理接口
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple


class BaseProcessor(ABC):
    """数据集处理器基类"""
    
    def __init__(self, data_root: str, output_root: str, num_workers: int = 4):
        """
        Args:
            data_root: 原始数据根目录
            output_root: 输出数据根目录
            num_workers: 并行处理的worker数量
        """
        self.data_root = Path(data_root)
        self.output_root = Path(output_root)
        self.num_workers = num_workers
        
        # 创建输出目录
        self.output_root.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def process_annotations(self) -> None:
        """
        处理标注文件
        读取原始标注，提取关键信息，生成统一格式的标注文件
        """
        pass
    
    @abstractmethod
    def crop_faces(self) -> None:
        """
        裁剪人脸
        检测并裁剪人脸区域，保存裁剪后的图像
        """
        pass
    
    @abstractmethod
    def extract_features(self) -> None:
        """
        提取特征
        提取光流特征和人脸特征
        """
        pass
    
    def _get_annotation_path(self) -> Path:
        """获取标注文件路径"""
        raise NotImplementedError
    
    def _get_video_dirs(self) -> List[Path]:
        """获取所有视频序列目录"""
        raise NotImplementedError
