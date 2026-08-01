"""
光流特征提取工具
用于微表情识别中的运动特征提取
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


class OpticalFlowExtractor:
    """
    光流提取器
    
    使用Farneback密集光流算法提取起始帧到顶点帧的运动信息
    输出3通道特征: u(水平), v(竖直), magnitude(幅值)
    """
    
    def __init__(self, method='farneback'):
        """
        初始化光流提取器
        
        Args:
            method: 光流算法类型 ('farneback' 或 'tvl1')
        """
        self.method = method
    
    def compute_optical_flow(self, frame1_path: str, frame2_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算两帧之间的光流
        
        Args:
            frame1_path: 起始帧路径
            frame2_path: 顶点帧路径
            
        Returns:
            flow_u: 水平光流分量
            flow_v: 竖直光流分量
        """
        # 读取图像
        frame1 = cv2.imread(frame1_path)
        frame2 = cv2.imread(frame2_path)
        
        if frame1 is None or frame2 is None:
            raise ValueError(f"无法读取图像: {frame1_path} 或 {frame2_path}")
        
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        if self.method == 'farneback':
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2,
                flow=None,
                pyr_scale=0.5,      # 金字塔缩放比例
                levels=3,            # 金字塔层数
                winsize=15,          # 窗口大小
                iterations=3,        # 迭代次数
                poly_n=5,            # 多项式扩展的邻域大小
                poly_sigma=1.2,      # 高斯标准差
                flags=0
            )
        elif self.method == 'tvl1':
            # TV-L1算法需要opencv-contrib-python
            # 尝试不同的导入方式以兼容不同版本
            try:
                # 方式1: cv2.optflow (需要opencv-contrib-python)
                optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()
            except AttributeError:
                try:
                    # 方式2: cv2.DualTVL1OpticalFlow_create (某些版本)
                    optical_flow = cv2.DualTVL1OpticalFlow_create()
                except AttributeError:
                    # 如果都失败，提示用户安装opencv-contrib-python
                    raise ImportError(
                        "TV-L1光流算法需要opencv-contrib-python包。\n"
                        "请安装: pip uninstall opencv-python && pip install opencv-contrib-python\n"
                        "或者使用Farneback算法: method='farneback'"
                    )
            flow = optical_flow.calc(gray1, gray2, None)
        else:
            raise ValueError(f"不支持的光流算法: {self.method}")
        
        # 分离u和v分量
        flow_u = flow[..., 0]  # x方向（水平）
        flow_v = flow[..., 1]  # y方向（竖直）
        
        return flow_u, flow_v
    
    def compute_magnitude(self, flow_u: np.ndarray, flow_v: np.ndarray) -> np.ndarray:
        """
        计算光流幅值
        
        Args:
            flow_u: 水平光流分量
            flow_v: 竖直光流分量
            
        Returns:
            magnitude: 光流幅值 sqrt(u^2 + v^2)
        """
        magnitude = np.sqrt(flow_u**2 + flow_v**2)
        return magnitude
    
    def compute_strain(self, flow_u: np.ndarray, flow_v: np.ndarray) -> np.ndarray:
        """
        计算光流应变（散度）
        
        应变 = du/dx + dv/dy （光流场的散度）
        
        Args:
            flow_u: 水平光流分量
            flow_v: 竖直光流分量
            
        Returns:
            strain: 光流应变
        """
        # 计算梯度
        du_dx = cv2.Sobel(flow_u, cv2.CV_64F, 1, 0, ksize=3)
        dv_dy = cv2.Sobel(flow_v, cv2.CV_64F, 0, 1, ksize=3)
        
        # 散度（应变）
        strain = du_dx + dv_dy
        
        return strain
    
    def normalize_flow_channel(self, channel: np.ndarray, clip_percentile: float = 99) -> np.ndarray:
        """
        归一化光流通道到[0, 255]
        
        Args:
            channel: 输入通道
            clip_percentile: 裁剪百分位（避免极值影响）
            
        Returns:
            归一化后的通道 (uint8)
        """
        # 使用百分位裁剪，避免极值影响
        low = np.percentile(channel, 100 - clip_percentile)
        high = np.percentile(channel, clip_percentile)
        
        # 裁剪
        channel_clipped = np.clip(channel, low, high)
        
        # 归一化到[0, 1]
        if high > low:
            channel_norm = (channel_clipped - low) / (high - low)
        else:
            channel_norm = np.zeros_like(channel_clipped)
        
        # 缩放到[0, 255]
        channel_uint8 = (channel_norm * 255).astype(np.uint8)
        
        return channel_uint8
    
    def extract_and_save(self, onset_frame_path: str, apex_frame_path: str,
                        output_dir: str, onset_idx: int, apex_idx: int,
                        third_channel: str = 'strain',
                        save_visualization: bool = True):
        """
        提取并保存光流特征（一站式处理）
        
        Args:
            onset_frame_path: 起始帧路径
            apex_frame_path: 顶点帧路径
            output_dir: 输出目录
            onset_idx: 起始帧索引
            apex_idx: 顶点帧索引
            third_channel: 第三通道类型 ('magnitude' 或 'strain')
            save_visualization: 是否保存可视化版本
        
        Returns:
            flow_3channel_raw: 原始3通道光流 (3, H, W)
        """
        import torch
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. 计算光流（只计算一次）
        flow_u, flow_v = self.compute_optical_flow(onset_frame_path, apex_frame_path)
        
        # 2. 计算第三通道
        if third_channel == 'magnitude':
            channel3 = self.compute_magnitude(flow_u, flow_v)
        elif third_channel == 'strain':
            channel3 = self.compute_strain(flow_u, flow_v)
        else:
            raise ValueError(f"不支持的第三通道类型: {third_channel}")
        
        # 3. 保存原始浮点数据 (3, H, W) 格式
        flow_3channel_raw = np.stack([flow_u, flow_v, channel3], axis=0)
        pt_path = output_dir / f"flow_{onset_idx}_to_{apex_idx}.pt"
        torch.save(torch.from_numpy(flow_3channel_raw.astype(np.float32)), pt_path)
        
        # 4. 保存可视化版本（归一化3通道图像）
        if save_visualization:
            u_norm = self.normalize_flow_channel(flow_u)
            v_norm = self.normalize_flow_channel(flow_v)
            c3_norm = self.normalize_flow_channel(channel3)
            
            flow_vis_normalized = np.stack([u_norm, v_norm, c3_norm], axis=-1)  # (H, W, 3)
            vis_norm_path = output_dir / f"flow_{onset_idx}_to_{apex_idx}_3ch.jpg"
            cv2.imwrite(str(vis_norm_path), flow_vis_normalized)
        
        return flow_3channel_raw
    
    
    def visualize_flow(self, flow_u: np.ndarray, flow_v: np.ndarray, 
                       output_path: Optional[str] = None) -> np.ndarray:
        """
        可视化光流（使用HSV颜色空间）
        
        Args:
            flow_u: 水平光流分量
            flow_v: 竖直光流分量
            output_path: 输出路径（可选）
            
        Returns:
            可视化图像
        """
        # 计算幅值和角度
        magnitude = np.sqrt(flow_u**2 + flow_v**2)
        angle = np.arctan2(flow_v, flow_u)
        
        # 创建HSV图像
        hsv = np.zeros((flow_u.shape[0], flow_u.shape[1], 3), dtype=np.uint8)
        
        # H: 角度（方向）
        hsv[..., 0] = (angle + np.pi) / (2 * np.pi) * 180
        
        # S: 饱和度（固定为最大）
        hsv[..., 1] = 255
        
        # V: 幅值
        hsv[..., 2] = np.clip(magnitude * 255 / magnitude.max(), 0, 255).astype(np.uint8)
        
        # 转换为BGR
        flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # 保存（如果指定了输出路径）
        if output_path:
            cv2.imwrite(str(output_path), flow_vis)
        
        return flow_vis


def extract_optical_flow_features(onset_frame: str, apex_frame: str, 
                                  output_dir: str,
                                  onset_idx: int, apex_idx: int,
                                  third_channel: str = 'strain',
                                  method: str = 'farneback') -> np.ndarray:
    """
    提取光流特征的便捷函数
    
    Args:
        onset_frame: 起始帧路径
        apex_frame: 顶点帧路径
        output_dir: 输出目录
        onset_idx: 起始帧索引
        apex_idx: 顶点帧索引
        third_channel: 第三通道类型 ('magnitude' 或 'strain')
        method: 光流算法 ('farneback' 或 'tvl1')
        
    Returns:
        原始3通道光流数据 (3, H, W)
    """
    extractor = OpticalFlowExtractor(method=method)
    flow_3channel = extractor.extract_and_save(
        onset_frame, apex_frame,
        output_dir=output_dir,
        onset_idx=onset_idx,
        apex_idx=apex_idx,
        third_channel=third_channel,
        save_visualization=True
    )
    return flow_3channel
