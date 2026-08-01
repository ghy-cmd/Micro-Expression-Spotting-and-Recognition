"""
可视化人脸特征和关键点
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def visualize_landmarks(image_path, landmarks_pt_path, output_path=None):
    """
    在图像上可视化98个关键点
    
    Args:
        image_path: 原始图像路径
        landmarks_pt_path: landmarks保存的.pt文件路径
        output_path: 输出图像路径（可选）
    """
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 加载landmarks
    data = torch.load(landmarks_pt_path)
    landmarks = data['landmarks']  # (98, 2)
    
    # 将归一化坐标转换为像素坐标
    # landmarks的坐标范围是[-1, 1]，需要转换到[0, width/height]
    h, w = image.shape[:2]
    landmarks_pixel = landmarks.clone()
    landmarks_pixel[:, 0] = (landmarks[:, 0] + 1) * (w - 1) / 2  # x坐标
    landmarks_pixel[:, 1] = (landmarks[:, 1] + 1) * (h - 1) / 2  # y坐标
    
    # 在图像上绘制关键点
    image_vis = image.copy()
    for i, (x, y) in enumerate(landmarks_pixel):
        x, y = int(x), int(y)
        # 不同区域用不同颜色
        if i < 33:  # FaceContour
            color = (0, 255, 0)  # 绿色
        elif i < 42:  # RightEyebrow
            color = (255, 0, 0)  # 蓝色
        elif i < 51:  # LeftEyebrow
            color = (255, 0, 0)  # 蓝色
        elif i < 55:  # NoseLine
            color = (0, 255, 255)  # 黄色
        elif i < 60:  # Nose
            color = (0, 255, 255)  # 黄色
        elif i < 68:  # RightEye
            color = (255, 255, 0)  # 青色
        elif i < 76:  # LeftEye
            color = (255, 255, 0)  # 青色
        elif i < 88:  # OuterLip
            color = (0, 0, 255)  # 红色
        else:  # InnerLip
            color = (128, 0, 255)  # 紫色
        
        cv2.circle(image_vis, (x, y), 2, color, -1)
        # 可选：添加点的索引
        # cv2.putText(image_vis, str(i), (x+2, y-2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    
    # 保存或显示
    if output_path:
        cv2.imwrite(str(output_path), image_vis)
        print(f"关键点可视化已保存到: {output_path}")
    
    return image_vis


def visualize_features(feature_pt_path, output_dir=None, num_channels=16):
    """
    可视化特征图的部分通道
    
    Args:
        feature_pt_path: feature保存的.pt文件路径
        output_dir: 输出目录（可选）
        num_channels: 显示多少个通道
    """
    # 加载特征
    data = torch.load(feature_pt_path)
    feature = data['feature']  # (256, 64, 64)
    
    # 选择前num_channels个通道进行可视化
    num_channels = min(num_channels, feature.shape[0])
    
    # 创建子图
    rows = int(np.sqrt(num_channels))
    cols = (num_channels + rows - 1) // rows
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1 or cols == 1:
        axes = axes.reshape(rows, cols)
    
    for i in range(num_channels):
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        
        # 显示特征图
        feat_map = feature[i].numpy()
        im = ax.imshow(feat_map, cmap='hot', interpolation='bilinear')
        ax.set_title(f'Channel {i}')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # 隐藏多余的子图
    for i in range(num_channels, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'Feature Maps Visualization (showing {num_channels}/{feature.shape[0]} channels)')
    plt.tight_layout()
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{Path(feature_pt_path).stem}_features.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"特征图可视化已保存到: {output_path}")
        plt.close()
    else:
        plt.show()
    
    return fig


def visualize_feature_summary(feature_pt_path, output_path=None):
    """
    可视化特征的统计摘要（平均激活、最大激活等）
    
    Args:
        feature_pt_path: feature保存的.pt文件路径
        output_path: 输出路径（可选）
    """
    # 加载特征
    data = torch.load(feature_pt_path)
    feature = data['feature']  # (256, 64, 64)
    
    # 计算统计量
    mean_activation = feature.mean(dim=0)  # (64, 64)
    max_activation = feature.max(dim=0)[0]  # (64, 64)
    std_activation = feature.std(dim=0)  # (64, 64)
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 平均激活
    im1 = axes[0].imshow(mean_activation.numpy(), cmap='hot', interpolation='bilinear')
    axes[0].set_title('Mean Activation across all channels')
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 最大激活
    im2 = axes[1].imshow(max_activation.numpy(), cmap='hot', interpolation='bilinear')
    axes[1].set_title('Max Activation across all channels')
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 标准差
    im3 = axes[2].imshow(std_activation.numpy(), cmap='hot', interpolation='bilinear')
    axes[2].set_title('Std Activation across all channels')
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"特征摘要可视化已保存到: {output_path}")
        plt.close()
    else:
        plt.show()
    
    return fig


def visualize_sample(cropped_face_path, feature_path, output_dir):
    """
    可视化一个完整的样本（图像+关键点+特征）
    
    Args:
        cropped_face_path: 裁剪后的人脸图像路径
        feature_path: 特征.pt文件路径
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 可视化关键点
    landmarks_output = output_dir / f"{Path(feature_path).stem}_landmarks.jpg"
    visualize_landmarks(cropped_face_path, feature_path, landmarks_output)
    
    # 2. 可视化特征图
    visualize_features(feature_path, output_dir, num_channels=16)
    
    # 3. 可视化特征摘要
    summary_output = output_dir / f"{Path(feature_path).stem}_summary.png"
    visualize_feature_summary(feature_path, summary_output)
    
    print(f"\n完整可视化已保存到: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='可视化人脸特征和关键点')
    parser.add_argument('--image', type=str, help='裁剪后的人脸图像路径')
    parser.add_argument('--feature', type=str, help='特征.pt文件路径')
    parser.add_argument('--output', type=str, help='输出目录')
    parser.add_argument('--type', type=str, choices=['landmarks', 'features', 'summary', 'all'],
                       default='all', help='可视化类型')
    
    args = parser.parse_args()
    
    if not args.image or not args.feature:
        # 默认示例：可视化第一个样本
        print("未指定参数，使用示例数据...")
        data_root = Path('data/processed')
        
        # 查找第一个可用样本
        cropped_faces_dir = data_root / 'casme2_cropped_faces'
        features_dir = data_root / 'casme2_features/face_features'
        
        # 找到第一个特征文件
        feature_files = list(features_dir.rglob('*_feature.pt'))
        if not feature_files:
            print("错误: 未找到任何特征文件")
            return
        
        feature_path = feature_files[0]
        print(f"使用示例文件: {feature_path}")
        
        # 推断对应的图像路径
        parts = feature_path.parts
        subject = parts[-3]
        video_name = parts[-2]
        frame_name = feature_path.stem.replace('_feature', '.jpg')
        
        cropped_face_path = cropped_faces_dir / subject / video_name / frame_name
        
        if not cropped_face_path.exists():
            print(f"错误: 图像文件不存在: {cropped_face_path}")
            return
        
        output_dir = Path('visualizations') / subject / video_name
        
    else:
        cropped_face_path = Path(args.image)
        feature_path = Path(args.feature)
        output_dir = Path(args.output) if args.output else Path('visualizations')
    
    # 执行可视化
    if args.type == 'landmarks':
        output_path = output_dir / f"{feature_path.stem}_landmarks.jpg"
        output_dir.mkdir(parents=True, exist_ok=True)
        visualize_landmarks(cropped_face_path, feature_path, output_path)
    elif args.type == 'features':
        visualize_features(feature_path, output_dir, num_channels=16)
    elif args.type == 'summary':
        output_path = output_dir / f"{feature_path.stem}_summary.png"
        output_dir.mkdir(parents=True, exist_ok=True)
        visualize_feature_summary(feature_path, output_path)
    else:  # all
        visualize_sample(cropped_face_path, feature_path, output_dir)


if __name__ == '__main__':
    main()
