"""
人脸裁剪工具类
使用dlib进行人脸检测和对齐裁剪
支持多种数据集的统一人脸裁剪
"""

import math
import cv2
import numpy as np
import dlib
from pathlib import Path
from typing import Tuple, Optional


class FaceCropper:
    """
    人脸裁剪器
    
    使用dlib检测人脸，提取68个关键点，进行对齐和裁剪
    输出固定尺寸（默认256x256）的人脸图像
    """
    
    def __init__(self, predictor_path: str = 'weights/dlib/shape_predictor_68_face_landmarks.dat',
                 output_size: int = 256, align_corners: bool = True):
        """
        初始化人脸裁剪器
        
        Args:
            predictor_path: dlib人脸关键点预测器模型路径
            output_size: 输出图像尺寸（正方形）
            align_corners: 是否对齐角点
        """
        if not Path(predictor_path).exists():
            raise FileNotFoundError(
                f"dlib模型文件不存在: {predictor_path}\n"
                f"请从 http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 下载"
            )
        
        self.predictor_path = predictor_path
        self.output_size = output_size
        self.align_corners = align_corners
        
        # 初始化dlib检测器和预测器
        self.detector = dlib.get_frontal_face_detector()
        self.shape_predictor = dlib.shape_predictor(predictor_path)
    
    def detect_face_params(self, image_path: str) -> Tuple[float, float, float]:
        """
        检测人脸并计算变换参数
        
        Args:
            image_path: 图像路径
            
        Returns:
            (scale, center_w, center_h): 缩放比例和中心点坐标
            
        Raises:
            ValueError: 图像读取失败
        """
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        assert len(image.shape) == 3 and image.shape[2] == 3, "图像必须是3通道RGB/BGR格式"
        
        # 检测人脸
        dets = self.detector(image, 1)
        num_faces = len(dets)
        
        # 处理未检测到人脸的情况：直接缩放到输出大小
        # 这里用“特殊返回值”约定，告知后续流程跳过透视变换，直接 resize。
        # 注意：center_w/center_h 在这种情况下无意义，这里返回 0.0。
        if num_faces == 0:
            print(f"警告: 未检测到人脸，直接 resize 到输出大小 - '{image_path}'")
            return -1.0, 0.0, 0.0
        
        # 处理多个人脸的情况
        if num_faces > 1:
            # 按面积从大到小排序，选择最大的人脸
            dets = sorted(dets, key=lambda r: (r.right()-r.left())*(r.bottom()-r.top()), reverse=True)
            print(f"警告: 检测到{num_faces}个人脸，使用面积最大的 - '{image_path}'")
        
        # 获取68个人脸关键点
        face = self.shape_predictor(image, dets[0])
        shape = []
        for i in range(68):
            x = face.part(i).x
            y = face.part(i).y
            shape.append((x, y))
        shape = np.array(shape)
        
        # 计算人脸边界框
        x1, x2 = shape[:, 0].min(), shape[:, 0].max()
        y1, y2 = shape[:, 1].min(), shape[:, 1].max()
        
        # 计算缩放比例和中心点
        scale = min(x2 - x1, y2 - y1) / 200 * 1.15  # 缩放因子1.15
        center_w = (x2 + x1) / 2
        center_h = (y2 + y1) / 2
        
        return float(scale), float(center_w), float(center_h)
    
    def get_transform_matrix(self, scale: float, center_w: float, center_h: float) -> np.ndarray:
        """
        计算图像裁剪变换矩阵
        
        Args:
            scale: 缩放比例
            center_w: 中心点x坐标
            center_h: 中心点y坐标
            
        Returns:
            3x3变换矩阵
        """
        # 确定目标图像尺寸
        if self.align_corners:
            to_w, to_h = self.output_size - 1, self.output_size - 1
        else:
            to_w, to_h = self.output_size, self.output_size
        
        # 计算变换参数
        rot_angle = 0  # 不旋转
        scale_factor = self.output_size / (scale * 200.0)
        shift_xy = (0, 0)  # 不平移
        
        # 构建变换矩阵
        matrix = self._compose_rotate_and_scale(
            angle=rot_angle,
            scale=scale_factor,
            shift_xy=shift_xy,
            from_center=[center_w, center_h],
            to_center=[to_w / 2.0, to_h / 2.0]
        )
        
        return matrix
    
    def crop_face(self, image_path: str, matrix: np.ndarray) -> np.ndarray:
        """
        使用给定的变换矩阵裁剪人脸
        
        Args:
            image_path: 图像路径
            matrix: 变换矩阵
            
        Returns:
            裁剪后的图像 (output_size x output_size)
            
        Raises:
            ValueError: 图像读取失败
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 应用透视变换
        cropped = cv2.warpPerspective(
            image, matrix,
            dsize=(self.output_size, self.output_size),
            flags=cv2.INTER_LINEAR,
            borderValue=0
        )
        
        return cropped
    
    def process_image(self, image_path: str, output_path: Optional[str] = None) -> np.ndarray:
        """
        完整的人脸裁剪流程：检测 -> 计算变换 -> 裁剪
        
        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径（可选，如果提供则保存）
            
        Returns:
            裁剪后的图像
        """
        # 检测人脸参数
        scale, center_w, center_h = self.detect_face_params(image_path)
        
        # 未检测到人脸：直接 resize 到输出大小
        if scale < 0:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"无法读取图像: {image_path}")
            cropped = cv2.resize(image, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)
        else:
            # 计算变换矩阵
            matrix = self.get_transform_matrix(scale, center_w, center_h)
            
            # 裁剪人脸
            cropped = self.crop_face(image_path, matrix)
        
        # 保存（如果指定了输出路径）
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), cropped)
        
        return cropped
    
    def process_frame_pair(self, onset_frame_path: str, apex_frame_path: str,
                          onset_output_path: str, apex_output_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        处理起始帧和顶点帧对（使用起始帧的变换矩阵）
        
        这是微表情数据集常用的处理方式：
        - 使用起始帧计算变换矩阵
        - 将相同的变换应用到顶点帧，确保两帧的一致性
        
        Args:
            onset_frame_path: 起始帧路径
            apex_frame_path: 顶点帧路径
            onset_output_path: 起始帧输出路径
            apex_output_path: 顶点帧输出路径
            
        Returns:
            (onset_cropped, apex_cropped): 裁剪后的起始帧和顶点帧
        """
        # 使用起始帧计算变换矩阵
        scale, center_w, center_h = self.detect_face_params(onset_frame_path)

        # 未检测到人脸：两帧都直接 resize 到输出大小（保证两帧尺寸一致）
        if scale < 0:
            onset_img = cv2.imread(onset_frame_path)
            if onset_img is None:
                raise ValueError(f"无法读取图像: {onset_frame_path}")
            onset_cropped = cv2.resize(onset_img, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)

            apex_img = cv2.imread(apex_frame_path)
            if apex_img is None:
                raise ValueError(f"无法读取图像: {apex_frame_path}")
            apex_cropped = cv2.resize(apex_img, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)
        else:
            matrix = self.get_transform_matrix(scale, center_w, center_h)

            # 裁剪起始帧
            onset_cropped = self.crop_face(onset_frame_path, matrix)

            # 裁剪顶点帧（使用相同的变换矩阵）
            apex_cropped = self.crop_face(apex_frame_path, matrix)

        onset_output_path = Path(onset_output_path)
        onset_output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(onset_output_path), onset_cropped)

        apex_output_path = Path(apex_output_path)
        apex_output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(apex_output_path), apex_cropped)
        
        return onset_cropped, apex_cropped
    
    def _compose_rotate_and_scale(self, angle: float, scale: float, shift_xy: Tuple[float, float],
                                   from_center: list, to_center: list) -> np.ndarray:
        """
        构建旋转和缩放变换矩阵
        
        Args:
            angle: 旋转角度（弧度）
            scale: 缩放比例
            shift_xy: x和y方向的平移量
            from_center: 原图中心点坐标 [x, y]
            to_center: 目标中心点坐标 [x, y]
            
        Returns:
            3x3变换矩阵
        """
        cosv = math.cos(angle)
        sinv = math.sin(angle)
        
        fx, fy = from_center
        tx, ty = to_center
        
        acos = scale * cosv
        asin = scale * sinv
        
        # 构建变换矩阵
        a0 = acos
        a1 = -asin
        a2 = tx - acos * fx + asin * fy + shift_xy[0]
        
        b0 = asin
        b1 = acos
        b2 = ty - asin * fx - acos * fy + shift_xy[1]
        
        rot_scale_m = np.array([
            [a0, a1, a2],
            [b0, b1, b2],
            [0.0, 0.0, 1.0]
        ], np.float32)
        
        return rot_scale_m
