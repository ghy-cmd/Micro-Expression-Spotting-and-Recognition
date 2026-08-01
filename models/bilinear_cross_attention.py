"""
Bilinear Cross Attention Network for Micro-Expression Recognition

融合人脸HRNet特征和光流特征进行微表情识别
采用Stage 2和Stage 3双阶段融合策略

输入:
    face_features: (B, 2, 256, 64, 64) - onset和apex的HRNet特征图
    optical_flow: (B, 3, H, W) - 3通道光流特征

输出:
    logits: (B, num_classes) - 融合后的分类预测
    aux_logits: (B, num_classes) - 人脸分支的辅助预测（可选）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ==================== 基础模块 ====================

class SpatialReductionAttention(nn.Module):
    """空间降维注意力（PVTv2风格）"""
    def __init__(self, dim, num_heads=8, dropout=0.1, sr_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.sr_ratio = sr_ratio
        
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
    
    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class CrossAttentionSR(nn.Module):
    """交叉注意力（带空间降维）"""
    def __init__(self, dim, num_heads=8, dropout=0.1, sr_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.sr_ratio = sr_ratio
        
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
    
    def forward(self, x_q, x_kv, H_kv, W_kv):
        B, N_q, C = x_q.shape
        q = self.q(x_q).reshape(B, N_q, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        if self.sr_ratio > 1:
            x_kv_ = x_kv.permute(0, 2, 1).reshape(B, C, H_kv, W_kv)
            x_kv_ = self.sr(x_kv_).reshape(B, C, -1).permute(0, 2, 1)
            x_kv_ = self.norm(x_kv_)
            kv = self.kv(x_kv_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x_kv).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class PVTv2Block(nn.Module):
    """PVTv2 Transformer Block"""
    def __init__(self, dim, num_heads, mlp_ratio=4., dropout=0.1, sr_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpatialReductionAttention(dim, num_heads, dropout, sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """Patch嵌入层"""
    def __init__(self, in_channels=3, embed_dim=64, patch_size=4):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


# ==================== 主要网络模块 ====================

class FaceLandmarkEncoder(nn.Module):
    """
    人脸特征编码器
    处理onset和apex的差值特征
    """
    def __init__(self, in_channels=256, hidden_dim=768, n_layers=6, 
                 num_heads=8, dropout=0.1, sr_ratio=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 输入投影
        self.input_proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        self.norm_in = nn.BatchNorm2d(hidden_dim)
        
        # 下采样: 64x64 -> 16x16
        self.downsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            PVTv2Block(hidden_dim, num_heads, 4, dropout, sr_ratio)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x1, x2):
        """
        x1: onset (B, 256, 64, 64)
        x2: apex (B, 256, 64, 64)
        返回: 特征图 (B, 768, 16, 16)
        """
        # 差值特征
        diff = x2 - x1
        
        # 投影和下采样
        x = self.input_proj(diff)
        x = self.norm_in(x)
        x = self.downsample(x)  # (B, 768, 16, 16)
        
        # Transformer处理
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        for blk in self.blocks:
            x = blk(x, H, W)
        x = self.norm(x)
        
        # 重塑回feature map
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x


class PVTv2Stage(nn.Module):
    """PVTv2单个Stage"""
    def __init__(self, in_channels, embed_dim, depth, num_heads, 
                 mlp_ratio=4., dropout=0.1, sr_ratio=4, patch_size=4):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size)
        self.blocks = nn.ModuleList([
            PVTv2Block(embed_dim, num_heads, mlp_ratio, dropout, sr_ratio)
            for _ in range(depth)
        ])
    
    def forward(self, x):
        x, H, W = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x, H, W)
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        return x


class OpticalFlowEncoder(nn.Module):
    """
    光流特征编码器（PVTv2结构）
    返回4个stage的特征用于后续融合
    """
    def __init__(self, in_channels=3, 
                 embed_dims=[64, 128, 320, 512],
                 depths=[2, 2, 2, 2],
                 num_heads=[1, 2, 5, 8],
                 mlp_ratios=[4, 4, 4, 4],
                 sr_ratios=[8, 4, 2, 1],
                 dropout=0.1):
        super().__init__()
        self.num_stages = len(depths)
        
        self.stages = nn.ModuleList()
        for i in range(self.num_stages):
            in_chans = in_channels if i == 0 else embed_dims[i-1]
            patch_size = 4 if i == 0 else 2
            stage = PVTv2Stage(
                in_channels=in_chans,
                embed_dim=embed_dims[i],
                depth=depths[i],
                num_heads=num_heads[i],
                mlp_ratio=mlp_ratios[i],
                dropout=dropout,
                sr_ratio=sr_ratios[i],
                patch_size=patch_size
            )
            self.stages.append(stage)
    
    def forward(self, x):
        """返回所有stage的特征列表"""
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class BilinearCrossAttentionBlock(nn.Module):
    """
    双向交叉注意力融合模块
    人脸特征 <-> 光流特征
    """
    def __init__(self, dim_lm, dim_of, num_heads=8, dropout=0.1, 
                 sr_ratio_lm=4, sr_ratio_of=4):
        super().__init__()
        
        # 通道投影层
        self.proj_lm_to_of = nn.Conv2d(dim_lm, dim_of, 1)
        self.proj_of_to_lm = nn.Conv2d(dim_of, dim_lm, 1)
        
        # 双向交叉注意力
        self.cross_attn_lm2of = CrossAttentionSR(dim_of, num_heads, dropout, sr_ratio_of)
        self.cross_attn_of2lm = CrossAttentionSR(dim_lm, num_heads, dropout, sr_ratio_lm)
        
        # Layer Norm
        self.norm_lm = nn.LayerNorm(dim_lm)
        self.norm_of = nn.LayerNorm(dim_of)
        
        # FFN (可选的额外处理)
        self.ffn_lm = nn.Sequential(
            nn.Linear(dim_lm, dim_lm * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_lm * 4, dim_lm),
            nn.Dropout(dropout)
        )
        self.ffn_of = nn.Sequential(
            nn.Linear(dim_of, dim_of * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_of * 4, dim_of),
            nn.Dropout(dropout)
        )
        self.norm_lm2 = nn.LayerNorm(dim_lm)
        self.norm_of2 = nn.LayerNorm(dim_of)
    
    def forward(self, feat_lm, feat_of):
        """
        feat_lm: 人脸特征 (B, dim_lm, H_lm, W_lm)
        feat_of: 光流特征 (B, dim_of, H_of, W_of)
        """
        B, C_lm, H_lm, W_lm = feat_lm.shape
        _, C_of, H_of, W_of = feat_of.shape
        
        # 1. 通道投影 + 空间对齐
        feat_lm_proj = self.proj_lm_to_of(feat_lm)  # (B, dim_of, H_lm, W_lm)
        feat_lm_proj = F.interpolate(feat_lm_proj, size=(H_of, W_of), 
                                     mode='bilinear', align_corners=False)
        
        feat_of_proj = self.proj_of_to_lm(feat_of)  # (B, dim_lm, H_of, W_of)
        feat_of_proj = F.interpolate(feat_of_proj, size=(H_lm, W_lm),
                                     mode='bilinear', align_corners=False)
        
        # 2. 展平为序列
        seq_lm_proj = feat_lm_proj.flatten(2).permute(0, 2, 1)  # (B, H_of*W_of, dim_of)
        seq_of = feat_of.flatten(2).permute(0, 2, 1)  # (B, H_of*W_of, dim_of)
        
        seq_of_proj = feat_of_proj.flatten(2).permute(0, 2, 1)  # (B, H_lm*W_lm, dim_lm)
        seq_lm = feat_lm.flatten(2).permute(0, 2, 1)  # (B, H_lm*W_lm, dim_lm)
        
        # 3. 交叉注意力
        # 光流查询人脸的注意力
        attn_of = self.cross_attn_lm2of(seq_lm_proj, seq_of, H_of, W_of)
        # 人脸查询光流的注意力
        attn_lm = self.cross_attn_of2lm(seq_of_proj, seq_lm, H_lm, W_lm)
        
        # 4. 残差连接 + LayerNorm
        seq_of = seq_of + attn_of
        seq_of = self.norm_of(seq_of)
        
        seq_lm = seq_lm + attn_lm
        seq_lm = self.norm_lm(seq_lm)
        
        # 5. FFN
        seq_of = seq_of + self.ffn_of(seq_of)
        seq_of = self.norm_of2(seq_of)
        
        seq_lm = seq_lm + self.ffn_lm(seq_lm)
        seq_lm = self.norm_lm2(seq_lm)
        
        # 6. 重塑回feature map
        feat_of_out = seq_of.permute(0, 2, 1).reshape(B, C_of, H_of, W_of)
        feat_lm_out = seq_lm.permute(0, 2, 1).reshape(B, C_lm, H_lm, W_lm)
        
        return feat_lm_out, feat_of_out


class FusionClassifier(nn.Module):
    """融合分类器（动态加权）"""
    def __init__(self, dim_lm, dim_of, num_classes=3, hidden_dim=512, dropout=0.5):
        super().__init__()
        
        # 门控网络
        self.gate = nn.Sequential(
            nn.Linear(dim_lm + dim_of, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 2)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(dim_lm + dim_of, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, feat_lm, feat_of):
        B = feat_lm.size(0)
        
        # 全局池化
        lm_pool = F.adaptive_avg_pool2d(feat_lm, 1).view(B, -1)
        of_pool = F.adaptive_avg_pool2d(feat_of, 1).view(B, -1)
        
        # 拼接
        feat = torch.cat([lm_pool, of_pool], dim=1)
        
        # 计算分支权重
        weights = torch.softmax(self.gate(feat), dim=1)  # (B, 2)
        
        # 加权
        lm_weighted = lm_pool * weights[:, 0:1]
        of_weighted = of_pool * weights[:, 1:2]
        fused = torch.cat([lm_weighted, of_weighted], dim=1)
        
        # 分类
        logits = self.classifier(fused)
        return logits


# ==================== 主网络 ====================

class BilinearCrossAttentionNet(nn.Module):
    """
    双向交叉注意力网络 - 微表情识别
    
    采用Stage 2和Stage 3双阶段融合策略
    
    输入:
        face_features: (B, 2, 256, 64, 64)
        optical_flow: (B, 3, H, W)
    
    输出:
        logits: (B, num_classes) - 主要预测
        aux_logits: (B, num_classes) - 辅助预测（用于训练）
    """
    def __init__(
        self,
        # 基础参数
        num_classes=3,
        # 人脸编码器参数
        face_in_channels=256,
        face_hidden_dim=768,
        face_n_layers=6,
        face_num_heads=8,
        face_dropout=0.1,
        face_sr_ratio=4,
        # 光流编码器参数
        of_in_channels=3,
        of_embed_dims=[64, 128, 320, 512],
        of_depths=[2, 2, 2, 2],
        of_num_heads=[1, 2, 5, 8],
        of_sr_ratios=[8, 4, 2, 1],
        of_dropout=0.1,
        # 融合参数
        fusion_dropout=0.1,
        fusion_num_heads=8,
        # 分类器参数
        classifier_hidden_dim=512,
        classifier_dropout=0.5,
        # 训练参数
        use_aux_loss=True
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.use_aux_loss = use_aux_loss
        
        # 1. 人脸特征编码器
        self.face_encoder = FaceLandmarkEncoder(
            in_channels=face_in_channels,
            hidden_dim=face_hidden_dim,
            n_layers=face_n_layers,
            num_heads=face_num_heads,
            dropout=face_dropout,
            sr_ratio=face_sr_ratio
        )
        
        # 2. 光流特征编码器（PVTv2）
        self.optical_flow_encoder = OpticalFlowEncoder(
            in_channels=of_in_channels,
            embed_dims=of_embed_dims,
            depths=of_depths,
            num_heads=of_num_heads,
            sr_ratios=of_sr_ratios,
            dropout=of_dropout
        )
        
        # 3. Stage 2融合模块
        self.fusion_stage2 = BilinearCrossAttentionBlock(
            dim_lm=face_hidden_dim,
            dim_of=of_embed_dims[2],  # 320
            num_heads=fusion_num_heads,
            dropout=fusion_dropout,
            sr_ratio_lm=4,
            sr_ratio_of=of_sr_ratios[2]
        )
        
        # 4. Stage 3融合模块
        self.fusion_stage3 = BilinearCrossAttentionBlock(
            dim_lm=face_hidden_dim,
            dim_of=of_embed_dims[3],  # 512
            num_heads=fusion_num_heads,
            dropout=fusion_dropout,
            sr_ratio_lm=4,
            sr_ratio_of=of_sr_ratios[3]
        )
        
        # 5. 分类器
        # 主分类器（融合后）
        self.fusion_classifier = FusionClassifier(
            dim_lm=face_hidden_dim,
            dim_of=of_embed_dims[3],
            num_classes=num_classes,
            hidden_dim=classifier_hidden_dim,
            dropout=classifier_dropout
        )
        
        # 辅助分类器（仅人脸分支）
        if use_aux_loss:
            self.aux_classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(face_hidden_dim, classifier_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(classifier_dropout),
                nn.Linear(classifier_hidden_dim, num_classes)
            )
    
    def forward(self, face_features, optical_flow, return_features=False):
        """
        face_features: (B, 2, 256, 64, 64)
        optical_flow: (B, 3, H, W)
        return_features: 是否返回中间特征（用于可视化）
        """
        # 1. 分离onset和apex
        x1 = face_features[:, 0]  # (B, 256, 64, 64)
        x2 = face_features[:, 1]  # (B, 256, 64, 64)
        
        # 2. 人脸特征编码
        feat_lm = self.face_encoder(x1, x2)  # (B, 768, 16, 16)
        
        # 3. 光流特征编码（多stage）
        feat_of_list = self.optical_flow_encoder(optical_flow)
        # feat_of_list[0]: (B, 64, H/4, W/4)
        # feat_of_list[1]: (B, 128, H/8, W/8)
        # feat_of_list[2]: (B, 320, H/16, W/16)
        # feat_of_list[3]: (B, 512, H/32, W/32)
        
        # 4. Stage 2融合
        feat_lm_stage2, feat_of_stage2 = self.fusion_stage2(
            feat_lm, feat_of_list[2]
        )
        # feat_lm_stage2: (B, 768, 16, 16)
        # feat_of_stage2: (B, 320, H/16, W/16)
        
        # 5. Stage 3融合
        feat_lm_stage3, feat_of_stage3 = self.fusion_stage3(
            feat_lm_stage2, feat_of_list[3]
        )
        # feat_lm_stage3: (B, 768, 16, 16)
        # feat_of_stage3: (B, 512, H/32, W/32)
        
        # 6. 分类
        # 主分类（融合特征）
        logits = self.fusion_classifier(feat_lm_stage3, feat_of_stage3)
        
        # 辅助分类（仅人脸，用于训练）
        if self.use_aux_loss and self.training:
            aux_logits = self.aux_classifier(feat_lm)
        else:
            aux_logits = None
        
        if return_features:
            features = {
                'face_feat': feat_lm,
                'of_feat_stage2': feat_of_list[2],
                'of_feat_stage3': feat_of_list[3],
                'fused_lm_stage2': feat_lm_stage2,
                'fused_of_stage2': feat_of_stage2,
                'fused_lm_stage3': feat_lm_stage3,
                'fused_of_stage3': feat_of_stage3
            }
            return logits, aux_logits, features
        
        return logits, aux_logits


# ==================== 模型构建函数 ====================

def build_bilinear_cross_attention_net(num_classes=3, use_aux_loss=True, **kwargs):
    """
    构建双向交叉注意力网络
    
    Args:
        num_classes: 分类数量
        use_aux_loss: 是否使用辅助损失
        **kwargs: 其他参数
    
    Returns:
        model: 模型实例
    """
    model = BilinearCrossAttentionNet(
        num_classes=num_classes,
        use_aux_loss=use_aux_loss,
        **kwargs
    )
    return model


# ==================== 测试代码 ====================

if __name__ == '__main__':
    print("="*80)
    print("BilinearCrossAttentionNet - Stage 2&3 Fusion")
    print("="*80)
    
    # 创建模型
    model = build_bilinear_cross_attention_net(
        num_classes=3,
        use_aux_loss=True
    )
    
    # 模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型参数:")
    print(f"  总参数: {total_params / 1e6:.2f}M")
    print(f"  可训练参数: {trainable_params / 1e6:.2f}M")
    
    # 测试前向传播
    model.eval()
    batch_size = 4
    face_features = torch.randn(batch_size, 2, 256, 64, 64)
    optical_flow = torch.randn(batch_size, 3, 256, 256)
    
    print(f"\n输入形状:")
    print(f"  Face features: {face_features.shape}")
    print(f"  Optical flow: {optical_flow.shape}")
    
    with torch.no_grad():
        logits, aux_logits = model(face_features, optical_flow)
    
    print(f"\n输出形状:")
    print(f"  主预测 (logits): {logits.shape}")
    print(f"  辅助预测 (aux_logits): {aux_logits.shape if aux_logits is not None else None}")
    
    # 测试返回特征
    print(f"\n测试特征返回:")
    with torch.no_grad():
        logits, aux_logits, features = model(face_features, optical_flow, return_features=True)
    
    print(f"  特征字典包含 {len(features)} 个特征:")
    for k, v in features.items():
        print(f"    {k}: {v.shape}")
    
    print(f"\n{'='*80}")
    print("测试完成！")
    print("="*80)
