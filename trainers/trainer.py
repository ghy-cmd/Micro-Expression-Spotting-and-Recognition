"""
训练器模块 - 支持DDP和LOSO训练
"""

import os
import time
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

from utils.metrics import MetricsCalculator


class Trainer:
    """
    训练器类
    支持DDP训练和完整的训练流程
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        criterion,
        config,
        device,
        rank=0,
        world_size=1,
        use_ddp=False,
        writer=None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.config = config
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.use_ddp = use_ddp
        self.writer = writer
        
        # DDP包装
        if use_ddp:
            self.model = DDP(
                model,
                device_ids=[rank],
                output_device=rank,
                find_unused_parameters=config['ddp'].get('find_unused_parameters', False)
            )
        
        # 指标计算器
        self.metrics_calculator = MetricsCalculator(num_classes=config['model']['num_classes'])
        
        # 训练状态
        self.current_epoch = 0
        self.best_f1 = 0.0
        self.best_epoch = 0
        self.early_stopping_counter = 0
        
        # 梯度裁剪
        self.grad_clip = config['training'].get('grad_clip', 1.0)
        
        # 早停
        self.early_stopping_patience = config['training'].get('early_stopping_patience', 15)
        
        # 日志间隔
        self.log_interval = config['logging'].get('log_interval', 10)
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        
        all_preds = []
        all_labels = []
        
        # 用于可视化的激活（只保存第一个batch）
        vis_features = None
        
        # 进度条（只在主进程显示）
        if self.rank == 0:
            pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        else:
            pbar = self.train_loader
        
        for batch_idx, (features, labels) in enumerate(pbar):
            # 数据转移到设备
            face_features = features['face_features'].to(self.device)
            optical_flow = features['optical_flow'].to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播（保存第一个batch的特征用于可视化）
            if batch_idx == 0 and self.rank == 0:
                # 返回中间特征
                if hasattr(self.model, 'module'):  # DDP
                    logits, _, intermediate = self.model.module(
                        face_features, optical_flow, return_features=True
                    )
                else:
                    logits, _, intermediate = self.model(
                        face_features, optical_flow, return_features=True
                    )
                vis_features = intermediate
            else:
                logits, _ = self.model(face_features, optical_flow)
            
            # 计算损失
            loss = self.criterion(logits, labels)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            
            # 预测
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            
            # 更新进度条
            if self.rank == 0 and batch_idx % self.log_interval == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}'
                })
        
        # 聚合预测和标签
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        
        # 计算指标
        metrics = self.metrics_calculator.calculate(all_preds, all_labels)
        
        # 平均损失
        avg_loss = total_loss / len(self.train_loader)
        
        return {
            'loss': avg_loss,
            'metrics': metrics,
            'vis_features': vis_features
        }
    
    @torch.no_grad()
    def validate(self):
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for features, labels in self.val_loader:
            # 数据转移
            face_features = features['face_features'].to(self.device)
            optical_flow = features['optical_flow'].to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            logits, _ = self.model(face_features, optical_flow)
            
            # 损失
            loss = self.criterion(logits, labels)
            total_loss += loss.item()
            
            # 预测
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
        
        # 聚合
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        
        # 打印预测和真实标签（仅主进程）
        if self.rank == 0:
            print(f"\n{'='*60}")
            print(f"Validation Results - Epoch {self.current_epoch}")
            print(f"{'='*60}")
            print(f"真实标签: {all_labels.numpy()}")
            print(f"预测标签: {all_preds.numpy()}")
            print(f"{'='*60}\n")
        
        # 计算指标
        metrics = self.metrics_calculator.calculate(all_preds, all_labels)
        
        avg_loss = total_loss / len(self.val_loader)
        
        return {
            'loss': avg_loss,
            'metrics': metrics
        }
    
    def train(self, num_epochs, save_dir=None):
        """
        完整训练流程
        
        Args:
            num_epochs: 训练轮数
            save_dir: 模型保存目录
        
        Returns:
            best_metrics: 最佳验证指标
        """
        if save_dir and self.rank == 0:
            os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch + 1
            
            # DDP同步
            if self.use_ddp:
                self.train_loader.sampler.set_epoch(epoch)
            
            # 训练
            train_results = self.train_epoch()
            
            # 验证
            val_results = self.validate()
            
            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()
            
            # 主进程记录
            if self.rank == 0:
                # TensorBoard
                if self.writer:
                    # 标量指标
                    self.writer.add_scalar('Loss/train', train_results['loss'], epoch)
                    self.writer.add_scalar('Loss/val', val_results['loss'], epoch)
                    self.writer.add_scalar('Metrics/train_f1', train_results['metrics']['f1'], epoch)
                    self.writer.add_scalar('Metrics/val_f1', val_results['metrics']['f1'], epoch)
                    self.writer.add_scalar('Metrics/val_accuracy', val_results['metrics']['accuracy'], epoch)
                    
                    # 学习率
                    current_lr = self.optimizer.param_groups[0]['lr']
                    self.writer.add_scalar('LR', current_lr, epoch)
                    
                    # 可视化激活特征（每5个epoch一次）
                    if epoch % 5 == 0 and train_results.get('vis_features') is not None:
                        self._visualize_activations(train_results['vis_features'], epoch)
                
                # 打印
                print(f"\nEpoch {epoch+1}/{num_epochs}")
                print(f"Train Loss: {train_results['loss']:.4f}, F1: {train_results['metrics']['f1']:.4f}")
                print(f"Val Loss: {val_results['loss']:.4f}, F1: {val_results['metrics']['f1']:.4f}, "
                      f"Acc: {val_results['metrics']['accuracy']:.4f}")
                
                # 保存最佳模型
                val_f1 = val_results['metrics']['f1']
                if val_f1 > self.best_f1:
                    self.best_f1 = val_f1
                    self.best_epoch = epoch + 1
                    self.early_stopping_counter = 0
                    
                    if save_dir:
                        self.save_checkpoint(
                            os.path.join(save_dir, 'best_model.pth'),
                            val_results['metrics']
                        )
                    
                    print(f"✅ New best F1: {val_f1:.4f}")
                else:
                    self.early_stopping_counter += 1
                
                # 早停检查
                if self.early_stopping_counter >= self.early_stopping_patience:
                    print(f"\n⚠️ Early stopping triggered at epoch {epoch+1}")
                    print(f"Best F1: {self.best_f1:.4f} at epoch {self.best_epoch}")
                    break
        
        # 返回最佳验证指标
        if self.rank == 0:
            return {
                'best_f1': self.best_f1,
                'best_epoch': self.best_epoch
            }
        
        return None
    
    def save_checkpoint(self, path, metrics=None):
        """保存checkpoint"""
        # 获取模型（DDP需要unwrap）
        model_to_save = self.model.module if self.use_ddp else self.model
        
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_f1': self.best_f1,
            'metrics': metrics
        }
        
        torch.save(checkpoint, path)
        print(f"💾 Checkpoint saved to {path}")
    
    def load_checkpoint(self, path):
        """加载checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        
        # 加载模型
        model_to_load = self.model.module if self.use_ddp else self.model
        model_to_load.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载优化器
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 加载调度器
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_f1 = checkpoint.get('best_f1', 0.0)
        
        print(f"📂 Checkpoint loaded from {path}")
    
    def _visualize_activations(self, features_dict, epoch):
        """
        可视化重要的激活特征到TensorBoard
        
        Args:
            features_dict: 包含中间特征的字典
            epoch: 当前epoch
        
        Note:
            在PreNorm架构中，face_feat和of_feat都是经过多次双向引导后的最终特征
        """
        if not self.writer:
            return
        
        with torch.no_grad():
            # 1. 人脸特征 (经过引导和编码后)
            if 'face_feat' in features_dict:
                face_feat = features_dict['face_feat']  # (B, C, H, W)
                face_feat_sample = face_feat[0]  # (C, H, W)
                
                # 计算通道均值作为单张激活图
                face_activation = face_feat_sample.mean(dim=0, keepdim=True)  # (1, H, W)
                face_activation = F.interpolate(
                    face_activation.unsqueeze(0), 
                    size=(64, 64), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
                
                # 归一化到[0, 1]
                face_activation = (face_activation - face_activation.min()) / \
                                 (face_activation.max() - face_activation.min() + 1e-8)
                
                self.writer.add_image(
                    'Activations/face_features', 
                    face_activation, 
                    epoch, 
                    dataformats='CHW'
                )
            
            # 2. 光流特征 (经过引导和编码后)
            if 'of_feat' in features_dict:
                of_feat = features_dict['of_feat']  # (B, C, H, W)
                of_feat_sample = of_feat[0]  # (C, H, W)
                
                # 通道均值激活图
                of_activation = of_feat_sample.mean(dim=0, keepdim=True)  # (1, H, W)
                of_activation = F.interpolate(
                    of_activation.unsqueeze(0), 
                    size=(64, 64), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
                
                # 归一化
                of_activation = (of_activation - of_activation.min()) / \
                               (of_activation.max() - of_activation.min() + 1e-8)
                
                self.writer.add_image(
                    'Activations/optical_flow_features', 
                    of_activation, 
                    epoch, 
                    dataformats='CHW'
                )
            
            # 3. 特征融合效果 (可视化两个模态的响应差异)
            if 'face_feat' in features_dict and 'of_feat' in features_dict:
                face_feat_sample = features_dict['face_feat'][0]
                of_feat_sample = features_dict['of_feat'][0]
                
                # 计算两个模态激活的差异（了解哪个模态更活跃）
                face_response = face_feat_sample.mean(dim=0, keepdim=True)  # (1, H, W)
                of_response = of_feat_sample.mean(dim=0, keepdim=True)  # (1, H, W)
                
                # 归一化到相同范围后比较
                face_norm = (face_response - face_response.min()) / \
                           (face_response.max() - face_response.min() + 1e-8)
                of_norm = (of_response - of_response.min()) / \
                         (of_response.max() - of_response.min() + 1e-8)
                
                # 计算差异（正值表示人脸特征更强，负值表示光流特征更强）
                modality_diff = face_norm - of_norm
                modality_diff = F.interpolate(
                    modality_diff.unsqueeze(0), 
                    size=(64, 64), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
                
                # 归一化到[0, 1]用于可视化
                modality_diff = (modality_diff - modality_diff.min()) / \
                               (modality_diff.max() - modality_diff.min() + 1e-8)
                
                self.writer.add_image(
                    'Activations/modality_difference', 
                    modality_diff, 
                    epoch, 
                    dataformats='CHW'
                )
    