"""
Progressive Guided Cross Attention Network for Micro-Expression Recognition

核心设计：
1. 边提取边引导：每个stage后立即进行双向引导
2. 双向Transformer引导：点位↔光流相互引导
3. 统一分辨率：每层人脸和光流特征保持相同分辨率
4. 可配置引导层数：每个stage的引导层数可自定义
5. 初始层降维：避免seqlen过长

输入:
    face_features: (B, 2, 256, 64, 64) - onset和apex的HRNet特征图
    optical_flow: (B, 3, H, W) - 3通道光流特征

输出:
    logits: (B, num_classes) - 分类预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
from typing import Dict, Optional


# ==================== 基础CNN模块 ====================

class ConvBlock(nn.Module):
    """基础卷积块"""
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout)
        )
        
        # Shortcut
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


# ==================== Transformer模块（带空间降维） ====================

class SpatialReductionCrossAttention(nn.Module):
    """
    空间降维的Cross-Attention
    用于引导时减少计算量
    """
    def __init__(self, dim, num_heads=4, dropout=0.1, sr_ratio=2):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.sr_ratio = sr_ratio
        
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)  # 只保留一个dropout，在projection后
        
        # 空间降维（对key和value）
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
    
    def forward(self, x_q, x_kv, H_q, W_q, H_kv, W_kv):
        """
        x_q: query序列 (B, N_q, C)
        x_kv: key/value序列 (B, N_kv, C)
        H_q, W_q: query的空间尺寸
        H_kv, W_kv: key/value的空间尺寸
        """
        B, N_q, C = x_q.shape
        
        # Query投影
        q = self.q(x_q).reshape(B, N_q, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        # Key/Value投影（可能带空间降维）
        if self.sr_ratio > 1:
            # 空间降维
            x_kv_ = x_kv.permute(0, 2, 1).reshape(B, C, H_kv, W_kv)
            x_kv_ = self.sr(x_kv_).reshape(B, C, -1).permute(0, 2, 1)
            x_kv_ = self.norm(x_kv_)
            kv = self.kv(x_kv_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x_kv).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        
        k, v = kv[0], kv[1]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C)
        x = self.proj(x)
        x = self.dropout(x)  # 只在最终输出时dropout
        
        return x


class BidirectionalGuidanceBlock(nn.Module):
    """
    双向引导模块（PreNorm结构）

    支持消融：
    - full: 双向引导（face->of + of->face）
    - face_to_of_only: 仅执行 face->of
    - of_to_face_only: 仅执行 of->face
    """

    def __init__(self, dim, num_heads=4, dropout=0.1, sr_ratio=2, mode: str = 'full'):
        super().__init__()

        self.mode = mode

        # 人脸引导光流（光流作为query从人脸获取信息，光流被增强）
        self.norm_of_q = nn.LayerNorm(dim)  # query的norm
        self.norm_face_kv = nn.LayerNorm(dim)  # key/value的norm
        self.face_to_of = SpatialReductionCrossAttention(dim, num_heads, dropout, sr_ratio)
        self.norm_of_ffn = nn.LayerNorm(dim)
        self.ffn_of = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

        # 光流引导人脸（人脸作为query从光流获取信息，人脸被增强）
        self.norm_face_q = nn.LayerNorm(dim)  # query的norm
        self.norm_of_kv = nn.LayerNorm(dim)  # key/value的norm
        self.of_to_face = SpatialReductionCrossAttention(dim, num_heads, dropout, sr_ratio)
        self.norm_face_ffn = nn.LayerNorm(dim)
        self.ffn_face = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, face_feat, of_feat, H, W):
        """
        face_feat: 人脸特征 (B, C, H, W)
        of_feat: 光流特征 (B, C, H, W)
        返回: (guided_face_feat, guided_of_feat)
        """
        B, C, H, W = face_feat.shape

        # 转换为序列
        face_seq = face_feat.flatten(2).permute(0, 2, 1)  # (B, H*W, C)
        of_seq = of_feat.flatten(2).permute(0, 2, 1)      # (B, H*W, C)

        if self.mode in ('full', 'face_to_of_only'):
            # 1. face->of
            of_seq = of_seq + self.face_to_of(
                self.norm_of_q(of_seq),
                self.norm_face_kv(face_seq),
                H, W, H, W
            )
            of_seq = of_seq + self.ffn_of(self.norm_of_ffn(of_seq))

        if self.mode in ('full', 'of_to_face_only'):
            # 2. of->face
            face_seq = face_seq + self.of_to_face(
                self.norm_face_q(face_seq),
                self.norm_of_kv(of_seq),
                H, W, H, W
            )
            face_seq = face_seq + self.ffn_face(self.norm_face_ffn(face_seq))

        # 转换回feature map
        face_feat_out = face_seq.permute(0, 2, 1).reshape(B, C, H, W)
        of_feat_out = of_seq.permute(0, 2, 1).reshape(B, C, H, W)

        return face_feat_out, of_feat_out


class MultiLayerGuidance(nn.Module):
    """
    多层双向引导模块

    ablation_mode:
    - full
    - face_to_of_only
    - of_to_face_only
    """

    def __init__(self, dim, num_layers=2, num_heads=4, dropout=0.1, sr_ratio=2, ablation_mode: str = 'full'):
        super().__init__()
        self.layers = nn.ModuleList([
            BidirectionalGuidanceBlock(dim, num_heads, dropout, sr_ratio, mode=ablation_mode)
            for _ in range(num_layers)
        ])
    
    def forward(self, face_feat, of_feat):
        """
        face_feat: (B, C, H, W)
        of_feat: (B, C, H, W)
        """
        _, _, H, W = face_feat.shape
        
        for layer in self.layers:
            face_feat, of_feat = layer(face_feat, of_feat, H, W)
        
        return face_feat, of_feat


# ==================== 单个Stage模块 ====================

class FaceStage(nn.Module):
    """人脸特征编码Stage"""
    def __init__(self, in_channels, out_channels, stride=2, num_blocks=2, dropout=0.15):
        super().__init__()
        layers = []
        layers.append(ConvBlock(in_channels, out_channels, stride, dropout))
        for _ in range(1, num_blocks):
            layers.append(ConvBlock(out_channels, out_channels, 1, dropout))
        self.blocks = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.blocks(x)


class OpticalFlowStage(nn.Module):
    """光流特征编码Stage"""
    def __init__(self, in_channels, out_channels, stride=2, num_blocks=2, dropout=0.15):
        super().__init__()
        layers = []
        layers.append(ConvBlock(in_channels, out_channels, stride, dropout))
        for _ in range(1, num_blocks):
            layers.append(ConvBlock(out_channels, out_channels, 1, dropout))
        self.blocks = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.blocks(x)


# ==================== 主网络 ====================

class ProgressiveGuidedCrossAttentionNet(nn.Module):
    """
    渐进式引导交叉注意力网络
    
    设计原则：
    1. 边提取边引导：每个stage后立即双向引导
    2. 统一分辨率：每层人脸和光流特征分辨率相同
    3. Transformer引导：使用空间降维的Cross-Attention
    4. 可配置引导层数
    
    输入:
        face_features: (B, 2, 256, 64, 64)
        optical_flow: (B, 3, H, W)
    
    输出:
        logits: (B, num_classes)
        aux_logits: (B, num_classes)
    """
    def __init__(
        self,
        num_classes=3,
        # Stage配置（通道数）
        stage_channels=[128, 128, 256, 256],
        # Stage配置（每个stage的卷积块数）
        stage_blocks=[2, 2, 2, 2],
        # 引导配置（每个stage的引导层数）
        guidance_layers=[1, 2, 2, 2],
        # Transformer参数
        num_heads=4,
        transformer_dropout=0.1,
        sr_ratios=[4, 2, 2, 1],  # 每个stage的空间降维比例
        # CNN dropout
        cnn_dropout=0.15,
        # 分类器参数
        classifier_dropout=0.5,
        # 消融配置
        ablation: Optional[Dict] = None
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_stages = len(stage_channels)

        ablation = ablation or {}
        # guidance_mode: full | face_to_of_only | of_to_face_only
        # use_guidance: bool
        # face_input: diff | apex | onset
        # modality: both | face | of
        self.ablation = {
            'use_guidance': bool(ablation.get('use_guidance', True)),
            'guidance_mode': str(ablation.get('guidance_mode', 'full')),
            'face_input': str(ablation.get('face_input', 'diff')),
            'modality': str(ablation.get('modality', 'both')),
        }
        
        # ===== 初始层 =====
        # 人脸：256x64x64 -> 128x32x32
        self.face_stem = nn.Sequential(
            nn.Conv2d(256, stage_channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage_channels[0]),
            nn.GELU(),
            nn.Dropout2d(cnn_dropout)
        )
        
        # 光流：3x224x224 -> 128x32x32（匹配人脸特征尺寸）
        self.of_stem = nn.Sequential(
            # 224 -> 112
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            # 112 -> 56
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            # 56 -> 56
            nn.Conv2d(64, stage_channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stage_channels[0]),
            nn.GELU(),
            nn.Dropout2d(cnn_dropout),
            # 56 -> 32 (自适应池化对齐到人脸特征尺寸)
            nn.AdaptiveAvgPool2d(32)
        )
        
        # ===== 各个Stage =====
        self.face_stages = nn.ModuleList()
        self.of_stages = nn.ModuleList()
        self.guidances = nn.ModuleList()
        
        for i in range(self.num_stages):
            # 输入通道
            in_ch = stage_channels[i-1] if i > 0 else stage_channels[0]
            out_ch = stage_channels[i]
            stride = 2  # 每个stage都下采样
            
            # 引导模块（在stage之前）
            # 引导的维度是stage的输入维度
            if guidance_layers[i] > 0:
                self.guidances.append(
                    MultiLayerGuidance(
                        dim=in_ch,
                        num_layers=guidance_layers[i],
                        num_heads=num_heads,
                        dropout=transformer_dropout,
                        sr_ratio=sr_ratios[i],
                        ablation_mode=self.ablation['guidance_mode']
                    )
                )
            else:
                self.guidances.append(None)
            
            # 人脸Stage
            self.face_stages.append(
                FaceStage(in_ch, out_ch, stride, stage_blocks[i], cnn_dropout)
            )
            
            # 光流Stage
            self.of_stages.append(
                OpticalFlowStage(in_ch, out_ch, stride, stage_blocks[i], cnn_dropout)
            )
        
        # ===== 分类器 =====
        final_dim = stage_channels[-1]

        if self.ablation['modality'] not in ('both', 'face', 'of'):
            raise ValueError(f"Unsupported modality: {self.ablation['modality']}")

        cls_in_dim = final_dim * 2 if self.ablation['modality'] == 'both' else final_dim

        self.classifier = nn.Sequential(
            nn.Linear(cls_in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(classifier_dropout),
            nn.Linear(256, num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, face_features, optical_flow, return_features=False):
        """
        face_features: (B, 2, 256, 64, 64)
        optical_flow: (B, 3, H, W)
        return_features: 是否返回中间特征（用于可视化或多尺度检测）
        """
        # 1. 分离onset和apex，计算差异
        x1 = face_features[:, 0]  # (B, 256, 64, 64)
        x2 = face_features[:, 1]  # (B, 256, 64, 64)

        # 消融：人脸输入形式
        if self.ablation['face_input'] == 'diff':
            face_diff = x2 - x1
        elif self.ablation['face_input'] == 'apex':
            face_diff = x2
        elif self.ablation['face_input'] == 'onset':
            face_diff = x1
        else:
            raise ValueError(f"Unsupported face_input: {self.ablation['face_input']}")
        
        # 2. 初始层编码
        face_feat = self.face_stem(face_diff)  # (B, 128, 32, 32)
        of_feat = self.of_stem(optical_flow)   # (B, 128, 32, 32)
        
        # 3. 渐进式引导和编码
        # 引导在每个stage之前执行
        for i in range(self.num_stages):
            # 先引导
            if self.ablation['use_guidance'] and self.guidances[i] is not None:
                face_feat, of_feat = self.guidances[i](face_feat, of_feat)
            
            # 再编码
            face_feat = self.face_stages[i](face_feat)
            of_feat = self.of_stages[i](of_feat)
        
        # 4. 融合分类
        face_pool = F.adaptive_avg_pool2d(face_feat, 1).view(face_feat.size(0), -1)
        of_pool = F.adaptive_avg_pool2d(of_feat, 1).view(of_feat.size(0), -1)

        if self.ablation['modality'] == 'both':
            fused = torch.cat([face_pool, of_pool], dim=1)
        elif self.ablation['modality'] == 'face':
            fused = face_pool
        else:  # 'of'
            fused = of_pool

        logits = self.classifier(fused)
        
        if return_features:
            return logits, None, {
                'face_feat': face_feat,
                'of_feat': of_feat,
                'of_feat_guided': of_feat,  # 已经是引导后的
                'fused_feature': fused,  # 分类头之前的特征（modality=both时为(B, 2*final_dim)，否则为(B, final_dim)）
                'ablation': self.ablation
            }
        
        return logits, None


# ==================== 模型构建函数 ====================

def build_guided_cross_attention_net(num_classes=3, **kwargs):
    """
    构建渐进式引导交叉注意力网络
    
    Args:
        num_classes: 分类数量
        **kwargs: 其他参数
            - guidance_layers: 每个stage的引导层数，例如[1, 2, 2, 2]
            - sr_ratios: 每个stage的空间降维比例，例如[4, 2, 2, 1]
    
    Returns:
        model: 模型实例
    """
    model = ProgressiveGuidedCrossAttentionNet(
        num_classes=num_classes,
        **kwargs
    )
    return model


# ==================== 测试代码 ====================

if __name__ == '__main__':
    print("="*80)
    print("Progressive Guided Cross Attention Net")
    print("边提取边引导 + 双向Transformer引导 + 统一分辨率")
    print("="*80)
    
    # 创建模型
    model = build_guided_cross_attention_net(
        num_classes=3,
        stage_channels=[128, 128, 256, 256],
        stage_blocks=[2, 2, 2, 2],
        guidance_layers=[1, 1, 1, 1],  # 每个stage前各1层引导
        num_heads=4,
        sr_ratios=[4, 2, 2, 1]  # 初始层降维多一些
    )
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 各模块参数统计
    face_params = sum(p.numel() for p in model.face_stages.parameters())
    of_params = sum(p.numel() for p in model.of_stages.parameters())
    guidance_params = sum(p.numel() for p in model.guidances.parameters())
    classifier_params = sum(p.numel() for p in model.classifier.parameters())
    
    print(f"\n参数统计:")
    print(f"  人脸编码器: {face_params:,}")
    print(f"  光流编码器: {of_params:,}")
    print(f"  引导模块: {guidance_params:,}")
    print(f"  分类器: {classifier_params:,}")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练: {trainable_params:,}")
    print(f"  参数量: {total_params / 1e6:.2f}M")
    
    # 测试前向传播
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 模拟输入
    face_features = torch.randn(2, 2, 256, 64, 64).to(device)
    optical_flow = torch.randn(2, 3, 224, 224).to(device)
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        logits, aux_logits, features = model(face_features, optical_flow, return_features=True)
    
    print(f"\n输入输出形状:")
    print(f"  人脸特征: {face_features.shape}")
    print(f"  光流: {optical_flow.shape}")
    print(f"  主输出: {logits.shape}")
    print(f"  人脸特征(最终): {features['face_feat'].shape}")
    print(f"  光流特征(最终): {features['of_feat'].shape}")
    
    print(f"\n✅ 模型测试通过!")
    print("="*80)
