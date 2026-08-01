"""
多尺度时间窗口微表情检测器

核心思想：
    对每一帧，同时提取多个时间尺度的运动特征（1帧、3帧、5帧、10帧），
    然后融合这些多尺度特征进行检测。

架构：
    - 多尺度特征提取：对每个尺度使用ProgressiveGuidedCrossAttentionNet
    - 特征融合：拼接或注意力加权
    - 检测头：逐帧预测微表情置信度

优势：
    - 同时捕捉短期和长期运动
    - 自适应不同长度的微表情
    - 无需固定窗口大小
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.guided_cross_attention import ProgressiveGuidedCrossAttentionNet


class MultiScaleFusionModule(nn.Module):
    """
    多尺度特征融合模块
    
    支持两种融合方式：
    1. concat: 简单拼接
    2. attention: 注意力加权
    """
    
    def __init__(self, 
                 feature_dim: int = 512, 
                 num_scales: int = 4,
                 fusion_type: str = 'attention',
                 hidden_dim: int = 512):
        super().__init__()
        
        self.fusion_type = fusion_type
        self.num_scales = num_scales
        
        if fusion_type == 'concat':
            # 简单拼接
            self.fusion = nn.Sequential(
                nn.Linear(feature_dim * num_scales, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, feature_dim)
            )
        
        elif fusion_type == 'attention':
            # 注意力加权融合
            self.scale_attention = nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 4),
                nn.ReLU(),
                nn.Linear(feature_dim // 4, 1)
            )
            
            self.fusion = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, feature_dim)
            )
        
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")
    
    def forward(self, scale_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            scale_features: List of (B, feature_dim) for each scale
            
        Returns:
            fused: (B, feature_dim)
        """
        # 一致性检查：运行时传入的尺度数必须与初始化时一致
        if len(scale_features) != self.num_scales:
            raise ValueError(
                f"MultiScaleFusionModule 初始化时 num_scales={self.num_scales}，"
                f"但 forward() 收到了 {len(scale_features)} 个尺度特征。\n"
                f"请确保 config.model.scales 的尺度数量与模型初始化时一致。"
                + (
                    f"\n（concat 模式下线性层输入维度已固定为 feature_dim × {self.num_scales}，"
                    f"无法在运行时动态适配不同尺度数）"
                    if self.fusion_type == 'concat' else ""
                )
            )

        # (B, num_scales, feature_dim)
        stacked = torch.stack(scale_features, dim=1)
        
        if self.fusion_type == 'concat':
            # 拼接所有尺度
            B = stacked.size(0)
            concatenated = stacked.view(B, -1)  # (B, num_scales * feature_dim)
            fused = self.fusion(concatenated)
            
        elif self.fusion_type == 'attention':
            # 计算每个尺度的注意力权重
            B, S, D = stacked.shape
            
            # (B, S, 1)
            attention_scores = self.scale_attention(
                stacked.view(B * S, D)
            ).view(B, S, 1)
            
            # Softmax归一化
            attention_weights = F.softmax(attention_scores, dim=1)  # (B, S, 1)
            
            # 加权求和
            weighted = (stacked * attention_weights).sum(dim=1)  # (B, D)
            
            # 通过融合网络
            fused = self.fusion(weighted)
        
        return fused


class MultiScaleTemporalDetector(nn.Module):
    """
    多尺度时间窗口微表情检测器
    
    使用ProgressiveGuidedCrossAttentionNet作为基础网络
    对每一帧，提取多个时间尺度的特征并融合，进行逐帧检测
    
    支持双任务学习：
    1. 检测任务：是否是微表情（二分类）
    2. 识别任务：微表情类别（4分类：positive/negative/surprise/others，含中性则5分类）
    
    设计理念：
    - 尺度参数使用秒级（而非帧数），与帧率无关
    - 数据集适配时根据fps转换为帧数
    """
    
    def __init__(self,
                 # 基础网络参数
                 num_classes: int = 4,  # 基础分类数：positive/negative/surprise/others（不含中性）
                                       # 含中性时由外部传入 num_classes+1（即5分类）
                 guided_net_config: Optional[Dict] = None,
                 # 多尺度参数（秒级）
                 scales: List[float] = [0.025, 0.1, 0.2, 0.4],  # 秒级尺度，与帧率无关
                 share_weights: bool = True,  # 是否共享权重
                 # 融合参数
                 fusion_type: str = 'attention',
                 fusion_hidden_dim: int = 512,
                 # 检测头参数
                 detector_hidden_dim: int = 256,
                 detector_dropout: float = 0.3,
                 # 识别头参数
                 classifier_hidden_dim: int = 256,
                 classifier_dropout: float = 0.3,
                 # 多任务参数
                 use_dual_task: bool = True):  # 是否使用双任务
        super().__init__()
        
        self.scales = scales  # 秒级尺度
        self.num_scales = len(scales)
        self.share_weights = share_weights
        self.num_classes = num_classes
        self.use_dual_task = use_dual_task
        
        # 默认配置
        if guided_net_config is None:
            guided_net_config = {
                'num_classes': num_classes,
                'stage_channels': [128, 128, 256, 256],
                'stage_blocks': [2, 2, 2, 2],
                'guidance_layers': [1, 1, 1, 1],
                'num_heads': 4,
                'sr_ratios': [4, 2, 2, 1]
            }
        
        # ProgressiveGuidedCrossAttentionNet的fused特征维度
        # stage_channels[-1]是最后一个stage的通道数
        # 人脸特征和光流特征各占stage_channels[-1]，拼接后是2倍
        last_stage_channels = guided_net_config.get('stage_channels', [128, 128, 256, 256])[-1]
        feature_dim = last_stage_channels * 2
        
        # 1. 创建ProgressiveGuidedCrossAttentionNet（共享权重或独立权重）
        if share_weights:
            # 所有尺度共享一个网络
            self.guided_net = ProgressiveGuidedCrossAttentionNet(**guided_net_config)
            self.guided_nets = None
        else:
            # 每个尺度独立的网络
            self.guided_nets = nn.ModuleList([
                ProgressiveGuidedCrossAttentionNet(**guided_net_config)
                for _ in range(self.num_scales)
            ])
            self.guided_net = None
        
        # 2. 多尺度融合模块
        self.fusion = MultiScaleFusionModule(
            feature_dim=feature_dim,
            num_scales=self.num_scales,
            fusion_type=fusion_type,
            hidden_dim=fusion_hidden_dim
        )
        
        # 3. 检测头（二分类：是否是微表情 vs 中性）
        self.detector = nn.Sequential(
            nn.Linear(feature_dim, detector_hidden_dim),
            nn.ReLU(),
            nn.Dropout(detector_dropout),
            nn.Linear(detector_hidden_dim, 1)
            # 注意：不加 Sigmoid，训练时用 BCEWithLogitsLoss（数值更稳定）
            # 推理时手动 sigmoid：det_scores = torch.sigmoid(logits)
        )
        
        # 4. 识别头（分类：positive/negative/surprise/others，含中性则多一类）
        if use_dual_task:
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim, classifier_hidden_dim),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(classifier_hidden_dim, num_classes)
            )
        else:
            self.classifier = None
    
    def extract_scale_feature(self, 
                             face_features: torch.Tensor,
                             optical_flow: torch.Tensor,
                             scale_idx: int) -> torch.Tensor:
        """
        提取单个尺度的特征
        
        Args:
            face_features: (B, 2, 256, 64, 64)
            optical_flow: (B, 3, H, W)
            scale_idx: 尺度索引
            
        Returns:
            feature: (B, 512) - 分类头之前的fused特征
        """
        if self.share_weights:
            # 共享权重
            _, _, features = self.guided_net(
                face_features, 
                optical_flow, 
                return_features=True
            )
        else:
            # 独立权重
            _, _, features = self.guided_nets[scale_idx](
                face_features, 
                optical_flow, 
                return_features=True
            )
        
        # 返回分类头之前的融合特征
        # 特征维度: 256(人脸) + 256(光流) = 512
        return features['fused_feature']  # (B, 512)
    
    def forward(self, 
                multiscale_face_features: List[torch.Tensor],
                multiscale_optical_flows: List[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor]]:
        """
        前向传播
        
        Args:
            multiscale_face_features: List of (B, 2, 256, 64, 64) for each scale
            multiscale_optical_flows: List of (B, 3, H, W) for each scale
            
        Returns:
            detection_scores: (B,) 检测置信度（是否是微表情）
            classification_logits: (B, num_classes) 分类logits（如果use_dual_task=True）
            scale_features: List of (B, 512) 每个尺度的特征（用于分析）
        """
        scale_features = []
        
        # 提取每个尺度的特征
        for scale_idx, (face_feat, optical_flow) in enumerate(
            zip(multiscale_face_features, multiscale_optical_flows)
        ):
            feat = self.extract_scale_feature(face_feat, optical_flow, scale_idx)
            scale_features.append(feat)
        
        # 融合多尺度特征
        fused_feature = self.fusion(scale_features)  # (B, 512)
        
        # 1. 检测头（输出直接回归 micro_probability，SmoothL1 会把输出压到 [0,1]）
        detection_scores = self.detector(fused_feature).squeeze(-1)  # (B,)
        
        # 2. 识别头（分类：positive/negative/surprise/others，含中性则多一类）
        if self.use_dual_task and self.classifier is not None:
            classification_logits = self.classifier(fused_feature)  # (B, 4)
        else:
            classification_logits = None
        
        return detection_scores, classification_logits, scale_features


class MultiScaleDetectorInference:
    """
    多尺度检测器推理接口
    
    用于实际检测视频中的微表情
    
    设计理念：
    - 模型的scales是秒级参数（与帧率无关）
    - 推理时根据数据集fps转换为帧数
    """
    
    def __init__(self,
                 model: MultiScaleTemporalDetector,
                 hrnet_extractor,  # HRNet特征提取器
                 optical_flow_extractor,  # 光流提取器
                 fps: float = 200,  # 数据集帧率（SAMM-LV: 200fps）
                 device: str = 'cuda',
                 threshold: float = 0.5):
        """
        Args:
            model: 训练好的MultiScaleTemporalDetector
            hrnet_extractor: HRNet特征提取器
            optical_flow_extractor: 光流提取器
            fps: 数据集帧率，用于将秒级尺度转换为帧数
            device: 'cuda' or 'cpu'
            threshold: 检测阈值
        """
        self.model = model.to(device)
        self.model.eval()
        
        self.hrnet_extractor = hrnet_extractor
        self.optical_flow_extractor = optical_flow_extractor
        
        self.device = device
        self.threshold = threshold
        
        # 秒级尺度（模型参数）
        self.scales_sec = model.scales
        
        # 帧率
        self.fps = fps
        
        # 转换为帧数尺度
        self.scales_frames = [int(scale_sec * fps) for scale_sec in self.scales_sec]
        
        print(f"MultiScaleDetectorInference initialized:")
        print(f"  - FPS: {fps}")
        print(f"  - Scales (seconds): {self.scales_sec}")
        print(f"  - Scales (frames): {self.scales_frames}")
    
    def detect_video(self, 
                     frame_paths: List[str],
                     batch_size: int = 8) -> Dict:
        """
        检测视频中的微表情
        
        Args:
            frame_paths: 预处理后的帧路径列表
            batch_size: 批处理大小
            
        Returns:
            results: {
                'scores': (T,) 每帧的置信度
                'detections': List[Dict] 检测到的微表情区间
                'scale_scores': (T, num_scales) 每个尺度的得分
            }
        """
        n_frames = len(frame_paths)
        max_scale = max(self.scales_frames)  # 使用帧数尺度
        
        # 初始化结果
        all_scores = np.zeros(n_frames)
        all_scale_scores = np.zeros((n_frames, len(self.scales_frames)))
        
        print(f"Detecting {n_frames} frames with multi-scale detector...")
        print(f"Scales (seconds): {self.scales_sec}")
        print(f"Scales (frames @ {self.fps}fps): {self.scales_frames}")
        
        # 逐帧检测（可以批处理）
        for start_idx in tqdm(range(max_scale, n_frames, batch_size)):
            end_idx = min(start_idx + batch_size, n_frames)
            batch_indices = range(start_idx, end_idx)
            
            # 准备batch的多尺度输入
            batch_face_features = [[] for _ in self.scales_frames]
            batch_optical_flows = [[] for _ in self.scales_frames]
            
            for frame_idx in batch_indices:
                # 对每一帧，提取所有尺度的特征
                for scale_idx, scale_frames in enumerate(self.scales_frames):
                    onset_idx = frame_idx - scale_frames  # 使用帧数
                    apex_idx = frame_idx
                    
                    # 提取HRNet特征
                    onset_feat = self.hrnet_extractor.extract_from_file(
                        frame_paths[onset_idx]
                    )
                    apex_feat = self.hrnet_extractor.extract_from_file(
                        frame_paths[apex_idx]
                    )
                    
                    # (2, 256, 64, 64)
                    face_feat = torch.stack([onset_feat, apex_feat], dim=0)
                    batch_face_features[scale_idx].append(face_feat)
                    
                    # 提取光流
                    optical_flow = self.optical_flow_extractor.compute_flow(
                        frame_paths[onset_idx],
                        frame_paths[apex_idx]
                    )
                    batch_optical_flows[scale_idx].append(optical_flow)
            
            # 转换为tensor并移到device
            for scale_idx in range(len(self.scales_frames)):
                batch_face_features[scale_idx] = torch.stack(
                    batch_face_features[scale_idx]
                ).to(self.device)
                
                batch_optical_flows[scale_idx] = torch.stack(
                    batch_optical_flows[scale_idx]
                ).to(self.device)
            
            # 模型推理
            with torch.no_grad():
                batch_scores, batch_scale_features = self.model(
                    batch_face_features,
                    batch_optical_flows
                )
            
            # 保存结果
            batch_scores = batch_scores.cpu().numpy()
            all_scores[start_idx:end_idx] = batch_scores
            
            # 保存每个尺度的得分（用于分析）
            for scale_idx, scale_feat in enumerate(batch_scale_features):
                # 使用特征的L2范数作为该尺度的得分
                scale_score = torch.norm(scale_feat, dim=1).cpu().numpy()
                all_scale_scores[start_idx:end_idx, scale_idx] = scale_score
        
        # 提取检测结果
        detections = self._extract_detections(all_scores)
        
        return {
            'scores': all_scores,
            'detections': detections,
            'scale_scores': all_scale_scores
        }
    
    def _extract_detections(self, scores: np.ndarray) -> List[Dict]:
        """
        从得分曲线提取检测结果
        
        Args:
            scores: (T,) 每帧的置信度
            
        Returns:
            detections: List of {onset, apex, offset, confidence}
        """
        # 找到超过阈值的区间
        binary_mask = (scores > self.threshold).astype(int)
        
        # 找连续区域
        detections = []
        in_detection = False
        onset = 0
        
        for i in range(len(binary_mask)):
            if binary_mask[i] == 1 and not in_detection:
                # 检测开始
                onset = i
                in_detection = True
            
            elif binary_mask[i] == 0 and in_detection:
                # 检测结束
                offset = i - 1
                
                # 找到区间内的apex（最高分）
                region_scores = scores[onset:offset+1]
                apex = onset + np.argmax(region_scores)
                confidence = scores[apex]
                
                detections.append({
                    'onset': onset,
                    'apex': apex,
                    'offset': offset,
                    'duration': offset - onset + 1,
                    'confidence': float(confidence)
                })
                
                in_detection = False
        
        # 处理最后一个区间
        if in_detection:
            offset = len(binary_mask) - 1
            region_scores = scores[onset:offset+1]
            apex = onset + np.argmax(region_scores)
            confidence = scores[apex]
            
            detections.append({
                'onset': onset,
                'apex': apex,
                'offset': offset,
                'duration': offset - onset + 1,
                'confidence': float(confidence)
            })
        
        return detections


# ==================== 测试代码 ====================

if __name__ == '__main__':
    print("="*80)
    print("MultiScaleTemporalDetector Test")
    print("Using ProgressiveGuidedCrossAttentionNet")
    print("="*80)
    
    # 创建模型（秒级尺度参数）
    model = MultiScaleTemporalDetector(
        num_classes=4,  # 4分类
        scales=[0.025, 0.1, 0.2, 0.4],  # 秒级尺度，与帧率无关
        share_weights=True,
        fusion_type='attention',
        use_dual_task=True  # 启用双任务
    )
    
    # 模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params / 1e6:.2f}M")
    print(f"  Trainable: {trainable_params / 1e6:.2f}M")
    
    # 测试前向传播
    model.eval()
    batch_size = 2
    num_scales = len(model.scales)
    
    # 准备多尺度输入
    multiscale_face_features = []
    multiscale_optical_flows = []
    
    for scale_sec in model.scales:
        face_feat = torch.randn(batch_size, 2, 256, 64, 64)
        optical_flow = torch.randn(batch_size, 3, 224, 224)
        
        multiscale_face_features.append(face_feat)
        multiscale_optical_flows.append(optical_flow)
    
    print(f"\nInput shapes:")
    print(f"  Scales (seconds): {model.scales}")
    print(f"  Scales (frames @ 200fps): {[int(s*200) for s in model.scales]}")
    print(f"  Face features: {multiscale_face_features[0].shape} x {num_scales}")
    print(f"  Optical flows: {multiscale_optical_flows[0].shape} x {num_scales}")
    
    # 前向传播
    with torch.no_grad():
        detection_scores, classification_logits, scale_features = model(
            multiscale_face_features,
            multiscale_optical_flows
        )
    
    print(f"\nOutput shapes:")
    print(f"  Detection scores: {detection_scores.shape}")
    print(f"  Classification logits: {classification_logits.shape if classification_logits is not None else None}  (num_classes={model.num_classes})")
    print(f"  Scale features: {len(scale_features)} scales, each {scale_features[0].shape}")
    
    print(f"\nSample detection scores: {detection_scores.numpy()}")
    if classification_logits is not None:
        print(f"Sample classification logits shape: {classification_logits.shape}")
    
    print(f"\n{'='*80}")
    print("Test completed!")
    print("="*80)
