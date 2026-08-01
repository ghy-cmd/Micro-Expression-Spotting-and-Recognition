"""
人脸特征提取模型
基于StackedHGNet的人脸关键点检测模型
"""

import torch
import torch.nn as nn
from pathlib import Path


class FeatureExtractorWrapper:
    """
    人脸特征提取器包装类
    
    使用预训练的StackedHGNet模型提取人脸特征
    """
    
    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化特征提取器
        
        Args:
            model_path: 预训练模型权重路径
            device: 运行设备 ('cuda' 或 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型权重文件不存在: {model_path}")
        
        # 延迟导入，避免循环依赖
        from models.stacked_hgnet import StackedHGNet
        
        # 模型配置
        cfg = {
            'width': 256,
            'height': 256,
            'use_AAM': True,
            'classes_num': [98, 9, 98],
            'edge_info': (
                (False, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)),  # FaceContour
                (True, (33, 34, 35, 36, 37, 38, 39, 40, 41)),  # RightEyebrow
                (True, (42, 43, 44, 45, 46, 47, 48, 49, 50)),  # LeftEyebrow
                (False, (51, 52, 53, 54)),  # NoseLine
                (False, (55, 56, 57, 58, 59)),  # Nose
                (True, (60, 61, 62, 63, 64, 65, 66, 67)),  # RightEye
                (True, (68, 69, 70, 71, 72, 73, 74, 75)),  # LeftEye
                (True, (76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87)),  # OuterLip
                (True, (88, 89, 90, 91, 92, 93, 94, 95)),  # InnerLip
            )
        }
        
        # 初始化模型
        self.model = StackedHGNet(
            width=cfg['width'],
            height=cfg['height'],
            use_AAM=cfg['use_AAM'],
            classes_num=cfg['classes_num'],
            edge_info=cfg['edge_info']
        )
        
        # 加载预训练权重
        print(f"加载预训练模型: {model_path}")
        pretrained_dict = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(pretrained_dict["net"])
        
        # 设置为评估模式
        self.model.to(self.device)
        self.model.eval()
        
        print(f"模型加载完成，运行设备: {self.device}")
    
    @torch.no_grad()
    def extract_features(self, image: torch.Tensor):
        """
        提取图像特征
        
        Args:
            image: 输入图像张量 (B, C, H, W) 或 (C, H, W)
            
        Returns:
            landmarks: 关键点坐标 (B, 98, 2)
            feature: 特征向量 (B, 256, 64, 64)
        """
        # 确保输入是4D张量
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # 移动到设备
        image = image.to(self.device)
        
        # 前向传播
        y, fusionmaps, landmarks, feature = self.model(image)
        
        return landmarks.cpu(), feature.cpu()
    
    def extract_from_file(self, image_path: str):
        """
        从文件提取特征
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            landmarks: 关键点坐标
            feature: 特征向量
        """
        import cv2
        import numpy as np
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # BGR to RGB (重要：OpenCV读取为BGR，模型需要RGB)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 归一化到 [-1, 1] (匹配WFLW预训练模型的输入要求)
        image = image.astype(np.float32) / 255.0 * 2.0 - 1.0
        
        # HWC to CHW (PyTorch格式)
        image = np.transpose(image, (2, 0, 1))
        
        # 转换为张量
        image_tensor = torch.from_numpy(image)
        
        # 提取特征
        landmarks, feature = self.extract_features(image_tensor)
        
        return landmarks[0], feature[0]  # 返回单个样本的结果
