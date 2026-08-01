"""
SMIC_HS数据集处理器
"""

import pandas as pd
import json
import re
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm
from natsort import natsorted

from scripts.processors.base_processor import BaseProcessor
from scripts.utils.face_cropper import FaceCropper
from scripts.utils.apex_detector import ApexDetector


class SMICHSProcessor(BaseProcessor):
    """SMIC_HS数据集处理器
    
    特点：
    1. 没有标注文件，从路径结构解析标签
    2. 没有顶点帧标注，使用光流+应变方法检测
    3. 目录结构：{subject}/micro/{emotion}/{video}/
    """
    
    # 3分类标签映射（从路径中的情绪文件夹名映射）
    LABEL_SET_3 = {
        'positive': 0,    # happiness
        'negative': 1,    # negative emotions
        'surprise': 2,    # surprise
    }
    
    def __init__(self, data_root: str, output_root: str, num_workers: int = 4):
        super().__init__(data_root, output_root, num_workers)
        
        # SMIC_HS特定路径
        self.smic_root = self.data_root / 'SMIC_HS'
        
        # 输出路径
        self.processed_annotations = self.output_root / 'smic_hs_annotations.csv'
        self.cropped_faces_dir = self.output_root / 'smic_hs_cropped_faces'
        self.features_dir = self.output_root / 'smic_hs_features'
        
        # 创建输出目录
        self.cropped_faces_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)
    
    def process_annotations(self) -> None:
        """处理SMIC_HS数据集（第一阶段：扫描数据集结构，生成初步标注）"""
        print("\n[1/4] 扫描SMIC_HS数据集结构...")
        
        # 检查数据集根目录
        if not self.smic_root.exists():
            raise FileNotFoundError(f"SMIC_HS数据集不存在: {self.smic_root}")
        
        annotations = []
        skipped_samples = []
        error_samples = []
        
        # 遍历所有被试
        subject_dirs = [d for d in self.smic_root.iterdir() if d.is_dir()]
        subject_dirs = natsorted(subject_dirs)
        
        print(f"找到 {len(subject_dirs)} 个被试目录")
        
        for subject_dir in tqdm(subject_dirs, desc="扫描数据集"):
            # 提取被试ID（s1, s2, ...）
            match = re.search(r's(\d+)', subject_dir.name)
            if not match:
                skipped_samples.append({
                    'path': str(subject_dir),
                    'reason': '无法解析被试ID'
                })
                continue
            
            subject_id = match.group(1)
            subject = f's{subject_id}'
            
            # 检查micro目录
            micro_dir = subject_dir / 'micro'
            if not micro_dir.exists():
                skipped_samples.append({
                    'path': str(subject_dir),
                    'reason': 'micro目录不存在'
                })
                continue
            
            # 遍历情绪类别目录
            for emotion_dir in micro_dir.iterdir():
                if not emotion_dir.is_dir():
                    continue
                
                emotion = emotion_dir.name  # positive, negative, surprise
                
                # 检查是否在标签映射中
                if emotion not in self.LABEL_SET_3:
                    skipped_samples.append({
                        'path': str(emotion_dir),
                        'reason': f'未知情绪类别: {emotion}'
                    })
                    continue
                
                label = self.LABEL_SET_3[emotion]
                
                # 遍历视频序列目录
                for video_dir in emotion_dir.iterdir():
                    if not video_dir.is_dir():
                        continue
                    
                    video_name = video_dir.name  # s1_po_01, s1_ne_01, etc.
                    
                    try:
                        # 获取所有帧文件
                        frame_files = list(video_dir.glob('*.bmp'))
                        if len(frame_files) == 0:
                            skipped_samples.append({
                                'path': str(video_dir),
                                'reason': '没有找到BMP帧文件'
                            })
                            continue
                        
                        # 按帧编号自然排序（确保数字按大小而非字符串排序）
                        # 例如：image1.bmp < image2.bmp < image10.bmp
                        frame_files = natsorted(frame_files, key=lambda x: x.name)
                        
                        # 提取起始帧编号（从第一个帧文件名中提取）
                        first_frame_name = frame_files[0].name
                        match = re.search(r'image(\d+)\.bmp', first_frame_name)
                        if not match:
                            skipped_samples.append({
                                'path': str(video_dir),
                                'reason': f'无法解析帧编号: {first_frame_name}'
                            })
                            continue
                        
                        onset_frame = int(match.group(1))
                        
                        # 构建标注记录（apex暂时设为-1，后续阶段检测）
                        video_path = video_dir
                        cropped_face_path = self.cropped_faces_dir / subject / video_name
                        optical_flow_path = self.features_dir / 'optical_flow' / subject / video_name
                        face_feature_path = self.features_dir / 'face_features' / subject / video_name
                        
                        annotation = {
                            'id': f'smic_hs_{subject}_{video_name}',
                            'dataset': 'SMIC_HS',
                            'subject': subject,
                            'video_name': video_name,
                            'onset_frame': onset_frame,
                            'apex_frame': -1,  # 待检测
                            'offset_frame': onset_frame + len(frame_files) - 1,
                            'emotion': emotion,
                            'label': label,
                            'num_frames': len(frame_files),
                            'video_path': str(video_path),
                            'cropped_face_path': str(cropped_face_path),
                            'optical_flow_path': str(optical_flow_path),
                            'face_feature_path': str(face_feature_path),
                        }
                        
                        annotations.append(annotation)
                        
                    except Exception as e:
                        error_samples.append({
                            'path': str(video_dir),
                            'error': str(e)
                        })
                        continue
        
        # 转换为DataFrame
        df_annotations = pd.DataFrame(annotations)
        
        # 保存为CSV文件
        print(f"\n保存初步标注到: {self.processed_annotations}")
        df_annotations.to_csv(self.processed_annotations, index=False, encoding='utf-8')
        
        # 保存更新后的标注文件（可能包含更新的apex_frame）
        print(f"\n保存更新后的标注到: {self.processed_annotations}")
        df_annotations.to_csv(self.processed_annotations, index=False, encoding='utf-8')
        
        # 打印统计信息
        print(f"\n{'='*60}")
        print(f"数据集扫描完成:")
        print(f"  - 有效样本: {len(annotations)}")
        print(f"  - 跳过样本: {len(skipped_samples)}")
        print(f"  - 错误样本: {len(error_samples)}")
        print(f"  - 保存路径: {self.processed_annotations}")
        print(f"{'='*60}")
        
        # 详细列出跳过的样本
        if skipped_samples:
            print(f"\n跳过样本详情 (共{len(skipped_samples)}个):")
            for item in skipped_samples[:10]:  # 只显示前10个
                print(f"  {item['path']}")
                print(f"    原因: {item['reason']}")
            if len(skipped_samples) > 10:
                print(f"  ... 还有 {len(skipped_samples) - 10} 个")
        
        # 详细列出错误样本
        if error_samples:
            print(f"\n错误样本详情 (共{len(error_samples)}个):")
            for item in error_samples:
                print(f"  {item['path']}: {item['error']}")
        
        # 统计类别分布
        self._print_class_distribution(annotations)
    
    def detect_apex_frames(self) -> None:
        """检测顶点帧（第二阶段：使用光流+应变方法检测apex）"""
        print("\n[2/4] 检测顶点帧...")
        
        # 检查标注文件是否存在
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行annotations阶段: {self.processed_annotations}")
        
        # 读取标注文件
        print(f"读取标注文件: {self.processed_annotations}")
        df_annotations = pd.read_csv(self.processed_annotations)
        
        # 初始化顶点帧检测器
        try:
            apex_detector = ApexDetector(
                predictor_path='weights/dlib/shape_predictor_68_face_landmarks.dat',
                optical_flow_method='tvl1'  # 使用TV-L1算法（精确）
            )
            print("顶点帧检测器初始化完成 (光流+应变+RoI方法, TV-L1算法)")
        except FileNotFoundError as e:
            print(f"\n错误: {e}")
            print("请从以下地址下载模型文件:")
            print("  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            raise
        
        # 统计信息
        total_samples = len(df_annotations)
        success_count = 0
        failed_count = 0
        failed_samples = []
        
        print(f"\n开始检测顶点帧 (共{total_samples}个视频)...")
        
        for idx, row in tqdm(df_annotations.iterrows(), total=total_samples, desc="检测顶点帧"):
            try:
                video_path = Path(row['video_path'])
                onset_frame = int(row['onset_frame'])
                subject = row['subject']
                video_name = row['video_name']
                
                # 获取所有帧文件（按顺序）
                frame_files = list(video_path.glob('*.bmp'))
                frame_files = natsorted(frame_files, key=lambda x: x.name)
                frame_paths = [str(f) for f in frame_files]
                
                if len(frame_paths) < 2:
                    raise ValueError(f"帧数不足: {len(frame_paths)}")
                
                # 创建可视化输出目录
                viz_output_dir = self.output_root / 'apex_detection_viz' / subject
                viz_output_dir.mkdir(parents=True, exist_ok=True)
                
                # 检测顶点帧（带可视化）
                apex_idx = apex_detector.detect_apex(
                    frame_paths,
                    save_visualization=True,
                    output_dir=str(viz_output_dir),
                    video_name=video_name,
                    lambda_param=0.4  # UPC宽度限制的超参数λ (默认0.4)
                )
                
                if apex_idx is None:
                    raise ValueError("顶点帧检测失败")
                
                # 计算实际的帧编号
                apex_frame_num = onset_frame + apex_idx
                
                # 验证该帧编号对应的文件是否存在（因为有些帧可能不连续）
                import re
                apex_frame_file = None
                for frame_file in frame_files:
                    match = re.search(r'image(\d+)\.bmp', frame_file.name)
                    if match and int(match.group(1)) == apex_frame_num:
                        apex_frame_file = frame_file
                        break
                
                # 如果检测到的apex帧文件不存在，尝试查找最近的相邻帧
                if apex_frame_file is None:
                    print(f"\n警告 [{subject}/{video_name}]: 检测到的顶点帧 image{apex_frame_num}.bmp 不存在，查找相邻帧...")
                    
                    # 尝试范围：±1, ±2, ±3帧
                    for offset in [1, -1, 2, -2, 3, -3]:
                        alternative_num = apex_frame_num + offset
                        for frame_file in frame_files:
                            match = re.search(r'image(\d+)\.bmp', frame_file.name)
                            if match and int(match.group(1)) == alternative_num:
                                apex_frame_file = frame_file
                                old_apex_num = apex_frame_num
                                apex_frame_num = alternative_num
                                apex_idx = apex_frame_num - onset_frame  # 更新apex_idx
                                print(f"  使用相邻帧: image{apex_frame_num}.bmp (偏移: {offset:+d})")
                                break
                        if apex_frame_file is not None:
                            break
                    
                    if apex_frame_file is None:
                        raise ValueError(f"检测到的顶点帧及相邻帧均不存在: image{apex_frame_num}.bmp")
                
                # 更新DataFrame
                df_annotations.at[idx, 'apex_frame'] = apex_frame_num
                
                success_count += 1
                
            except Exception as e:
                failed_count += 1
                failed_samples.append({
                    'id': row['id'],
                    'subject': row['subject'],
                    'video_name': row['video_name'],
                    'error': str(e)
                })
                print(f"\n检测失败 [{row['subject']}/{row['video_name']}]: {e}")
                # 设置为中间帧作为备选
                num_frames = int(row['num_frames'])
                apex_frame = int(row['onset_frame']) + num_frames // 2
                df_annotations.at[idx, 'apex_frame'] = apex_frame
                continue
        
        # 保存更新后的标注文件
        print(f"\n保存更新后的标注到: {self.processed_annotations}")
        df_annotations.to_csv(self.processed_annotations, index=False, encoding='utf-8')
        
        # 打印统计信息
        print(f"\n{'='*60}")
        print(f"顶点帧检测完成:")
        print(f"  - 成功: {success_count}/{total_samples}")
        print(f"  - 失败: {failed_count}/{total_samples} (已使用中间帧作为备选)")
        print(f"  - 更新文件: {self.processed_annotations}")
        print(f"{'='*60}")
        
        # 详细列出失败样本
        if failed_samples:
            print(f"\n失败样本详情 (共{len(failed_samples)}个):")
            for item in failed_samples:
                print(f"  {item['id']}: {item['subject']}/{item['video_name']}")
                print(f"    错误: {item['error']}")
    
    def crop_faces(self) -> None:
        """裁剪人脸 - 只裁剪保存起始帧和顶点帧"""
        print("\n[3/4] 裁剪人脸...")
        
        # 检查标注文件是否存在
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行detect_apex阶段: {self.processed_annotations}")
        
        # 读取标注文件
        print(f"读取标注文件: {self.processed_annotations}")
        df_annotations = pd.read_csv(self.processed_annotations)
        
        # 检查是否已检测apex
        if (df_annotations['apex_frame'] == -1).any():
            raise ValueError("存在未检测apex的样本，请先运行detect_apex阶段")
        
        # 初始化人脸裁剪器
        try:
            face_cropper = FaceCropper(
                predictor_path='weights/dlib/shape_predictor_68_face_landmarks.dat',
                output_size=256,
                align_corners=True
            )
        except FileNotFoundError as e:
            print(f"\n错误: {e}")
            print("请从以下地址下载模型文件:")
            print("  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            raise
        
        # 统计信息
        total_samples = len(df_annotations)
        success_count = 0
        failed_count = 0
        failed_samples = []
        
        print(f"\n开始裁剪人脸 (共{total_samples}个视频)...")
        
        for idx, row in tqdm(df_annotations.iterrows(), total=total_samples, desc="裁剪人脸"):
            try:
                video_path = Path(row['video_path'])
                onset_frame_idx = int(row['onset_frame'])
                apex_frame_idx = int(row['apex_frame'])
                cropped_face_dir = Path(row['cropped_face_path'])
                
                # 创建输出目录
                cropped_face_dir.mkdir(parents=True, exist_ok=True)
                
                # 获取所有帧文件
                frame_files = list(video_path.glob('*.bmp'))
                frame_files = natsorted(frame_files)
                
                # 找到onset和apex帧文件
                onset_frame_file = None
                apex_frame_file = None
                
                for frame_file in frame_files:
                    match = re.search(r'image(\d+)\.bmp', frame_file.name)
                    if match:
                        frame_num = int(match.group(1))
                        if frame_num == onset_frame_idx:
                            onset_frame_file = frame_file
                        elif frame_num == apex_frame_idx:
                            apex_frame_file = frame_file
                
                if onset_frame_file is None:
                    raise FileNotFoundError(f"起始帧文件不存在: image{onset_frame_idx}.bmp")
                
                # 如果顶点帧文件不存在，尝试使用相邻帧
                if apex_frame_file is None:
                    print(f"\n警告 [{row['subject']}/{row['video_name']}]: 顶点帧文件不存在 image{apex_frame_idx}.bmp，尝试使用相邻帧...")
                    
                    # 尝试范围：±1, ±2, ±3帧
                    for offset in [1, -1, 2, -2, 3, -3]:
                        alternative_apex_idx = apex_frame_idx + offset
                        for frame_file in frame_files:
                            match = re.search(r'image(\d+)\.bmp', frame_file.name)
                            if match and int(match.group(1)) == alternative_apex_idx:
                                apex_frame_file = frame_file
                                old_apex_idx = apex_frame_idx
                                apex_frame_idx = alternative_apex_idx
                                print(f"  使用相邻帧作为替代: image{apex_frame_idx}.bmp (偏移: {offset:+d})")
                                # 更新DataFrame中的apex_frame
                                df_annotations.at[idx, 'apex_frame'] = apex_frame_idx
                                break
                        if apex_frame_file is not None:
                            break
                    
                    # 如果仍然找不到，抛出异常
                    if apex_frame_file is None:
                        raise FileNotFoundError(f"顶点帧及相邻帧均不存在: image{apex_frame_idx}.bmp (尝试了±3帧范围)")
                
                # 定义输出路径
                onset_output_path = cropped_face_dir / f"onset_frame_{onset_frame_idx}.jpg"
                apex_output_path = cropped_face_dir / f"apex_frame_{apex_frame_idx}.jpg"
                
                # 使用FaceCropper处理帧对（如果裁剪失败，尝试相邻帧）
                try:
                    face_cropper.process_frame_pair(
                        onset_frame_path=str(onset_frame_file),
                        apex_frame_path=str(apex_frame_file),
                        onset_output_path=str(onset_output_path),
                        apex_output_path=str(apex_output_path)
                    )
                except Exception as crop_error:
                    # 裁剪失败，尝试使用相邻帧
                    print(f"\n警告 [{row['subject']}/{row['video_name']}]: 裁剪人脸失败 ({crop_error})，尝试使用相邻帧...")
                    
                    # 获取当前apex帧编号
                    current_apex_match = re.search(r'image(\d+)\.bmp', apex_frame_file.name)
                    current_apex_num = int(current_apex_match.group(1))
                    
                    fallback_success = False
                    for offset in [1, -1, 2, -2, 3, -3]:
                        alternative_apex_num = current_apex_num + offset
                        alternative_apex_file = None
                        
                        # 查找替代帧
                        for frame_file in frame_files:
                            match = re.search(r'image(\d+)\.bmp', frame_file.name)
                            if match and int(match.group(1)) == alternative_apex_num:
                                alternative_apex_file = frame_file
                                break
                        
                        if alternative_apex_file is None:
                            continue
                        
                        # 尝试用替代帧裁剪
                        try:
                            alternative_apex_output = cropped_face_dir / f"apex_frame_{alternative_apex_num}.jpg"
                            face_cropper.process_frame_pair(
                                onset_frame_path=str(onset_frame_file),
                                apex_frame_path=str(alternative_apex_file),
                                onset_output_path=str(onset_output_path),
                                apex_output_path=str(alternative_apex_output)
                            )
                            print(f"  成功使用相邻帧: image{alternative_apex_num}.bmp (偏移: {offset:+d})")
                            # 更新apex_frame_idx和输出路径
                            apex_frame_idx = alternative_apex_num
                            apex_output_path = alternative_apex_output
                            df_annotations.at[idx, 'apex_frame'] = apex_frame_idx
                            fallback_success = True
                            break
                        except Exception:
                            continue
                    
                    if not fallback_success:
                        raise Exception(f"裁剪人脸失败，且相邻帧也无法裁剪: {crop_error}")
                
                success_count += 1
                
            except Exception as e:
                failed_count += 1
                failed_samples.append({
                    'id': row['id'],
                    'subject': row['subject'],
                    'video_name': row['video_name'],
                    'error': str(e)
                })
                print(f"\n处理失败 [{row['subject']}/{row['video_name']}]: {e}")
                continue
        
        # 打印统计信息
        print(f"\n{'='*60}")
        print(f"人脸裁剪完成:")
        print(f"  - 成功: {success_count}/{total_samples}")
        print(f"  - 失败: {failed_count}/{total_samples}")
        print(f"  - 输出目录: {self.cropped_faces_dir}")
        print(f"{'='*60}")
        
        # 详细列出失败样本
        if failed_samples:
            print(f"\n失败样本详情 (共{len(failed_samples)}个):")
            for item in failed_samples:
                print(f"  {item['id']}: {item['subject']}/{item['video_name']}")
                print(f"    错误: {item['error']}")
    
    def extract_features(self) -> None:
        """提取人脸特征和光流特征"""
        print("\n[4/4] 提取人脸特征和光流特征...")
        
        # 检查标注文件
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行annotations阶段: {self.processed_annotations}")
        
        # 检查裁剪后的人脸是否存在
        if not self.cropped_faces_dir.exists():
            raise FileNotFoundError(f"请先运行crop_faces阶段: {self.cropped_faces_dir}")
        
        # 读取标注
        print(f"读取标注文件: {self.processed_annotations}")
        df_annotations = pd.read_csv(self.processed_annotations)
        
        # 初始化人脸特征提取器
        try:
            from models.feature_extractor import FeatureExtractorWrapper
            
            model_path = 'weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl'
            device = 'cuda' if Path('/dev/nvidia0').exists() else 'cpu'
            
            print(f"初始化人脸特征提取器...")
            feature_extractor = FeatureExtractorWrapper(model_path, device=device)
            
        except Exception as e:
            print(f"\n错误: 无法初始化人脸特征提取器")
            print(f"  {e}")
            raise
        
        # 初始化光流提取器
        from scripts.utils.optical_flow import OpticalFlowExtractor
        optical_flow_extractor = OpticalFlowExtractor(method='tvl1')
        print("光流提取器初始化完成 (TV-L1算法)")
        
        # 统计信息
        total_samples = len(df_annotations)
        success_count = 0
        failed_count = 0
        failed_samples = []
        
        print(f"\n开始提取特征 (共{total_samples}个视频)...")
        print("每个样本提取:")
        print("  1. 起始帧人脸特征 (landmarks + feature)")
        print("  2. 顶点帧人脸特征 (landmarks + feature)")
        print("  3. 光流特征 (u + v + strain)")
        
        for idx, row in tqdm(df_annotations.iterrows(), total=total_samples, desc="提取特征"):
            try:
                cropped_face_dir = Path(row['cropped_face_path'])
                face_feature_dir = Path(row['face_feature_path'])
                optical_flow_dir = Path(row['optical_flow_path'])
                onset_frame_idx = int(row['onset_frame'])
                apex_frame_idx = int(row['apex_frame'])
                
                # 创建特征输出目录
                face_feature_dir.mkdir(parents=True, exist_ok=True)
                optical_flow_dir.mkdir(parents=True, exist_ok=True)
                
                # 裁剪后的图像路径
                onset_cropped = cropped_face_dir / f"onset_frame_{onset_frame_idx}.jpg"
                apex_cropped = cropped_face_dir / f"apex_frame_{apex_frame_idx}.jpg"
                
                # 检查文件是否存在
                if not onset_cropped.exists():
                    raise FileNotFoundError(f"起始帧裁剪图像不存在: {onset_cropped}")
                if not apex_cropped.exists():
                    raise FileNotFoundError(f"顶点帧裁剪图像不存在: {apex_cropped}")
                
                # ========== 1. 提取起始帧人脸特征 ==========
                onset_landmarks, onset_feature = feature_extractor.extract_from_file(str(onset_cropped))
                onset_feature_path = face_feature_dir / f"onset_frame_{onset_frame_idx}_feature.pt"
                
                import torch
                torch.save({
                    'feature': onset_feature,
                    'landmarks': onset_landmarks,
                    'frame_idx': onset_frame_idx
                }, onset_feature_path)
                
                # ========== 2. 提取顶点帧人脸特征 ==========
                apex_landmarks, apex_feature = feature_extractor.extract_from_file(str(apex_cropped))
                apex_feature_path = face_feature_dir / f"apex_frame_{apex_frame_idx}_feature.pt"
                
                torch.save({
                    'feature': apex_feature,
                    'landmarks': apex_landmarks,
                    'frame_idx': apex_frame_idx
                }, apex_feature_path)
                
                # ========== 3. 提取光流特征 ==========
                # 一站式处理：计算光流、保存原始数据和可视化版本
                optical_flow_extractor.extract_and_save(
                    onset_frame_path=str(onset_cropped),
                    apex_frame_path=str(apex_cropped),
                    output_dir=str(optical_flow_dir),
                    onset_idx=onset_frame_idx,
                    apex_idx=apex_frame_idx,
                    third_channel='strain',  # 第三通道使用应变(strain = du/dx + dv/dy)
                    save_visualization=True  # 保存uint8归一化可视化版本
                )
                
                success_count += 1
                
            except Exception as e:
                failed_count += 1
                failed_samples.append({
                    'id': row['id'],
                    'subject': row['subject'],
                    'video_name': row['video_name'],
                    'error': str(e)
                })
                print(f"\n特征提取失败 [{row['subject']}/{row['video_name']}]: {e}")
                continue
        
        # 打印统计信息
        print(f"\n{'='*60}")
        print(f"特征提取完成:")
        print(f"  - 成功: {success_count}/{total_samples}")
        print(f"  - 失败: {failed_count}/{total_samples}")
        print(f"  - 人脸特征: {self.features_dir / 'face_features'}")
        print(f"  - 光流特征: {self.features_dir / 'optical_flow'}")
        print(f"{'='*60}")
        
        # 详细列出失败样本
        if failed_samples:
            print(f"\n失败样本详情 (共{len(failed_samples)}个):")
            for item in failed_samples:
                print(f"  {item['id']}: {item['subject']}/{item['video_name']}")
                print(f"    错误: {item['error']}")
    
    def _print_class_distribution(self, annotations: List[Dict]) -> None:
        """打印类别分布统计"""
        from collections import Counter
        
        # 原始情绪分布
        emotions = [ann['emotion'] for ann in annotations]
        emotion_counts = Counter(emotions)
        
        print(f"\n原始情绪分布:")
        for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  - {emotion}: {count}")
        
        # 3分类标签分布
        labels = [ann['label'] for ann in annotations]
        label_counts = Counter(labels)
        
        label_names = {0: 'positive', 1: 'negative', 2: 'surprise'}
        print(f"\n3分类标签分布:")
        for label in sorted(label_counts.keys()):
            label_name = label_names.get(label, f'unknown({label})')
            count = label_counts[label]
            print(f"  - {label_name} (label={label}): {count}")
