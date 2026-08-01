"""
SAMM数据集处理器
"""

import pandas as pd
import json
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm

from scripts.processors.base_processor import BaseProcessor
from scripts.utils.face_cropper import FaceCropper
from scripts.utils.apex_detector import ApexDetector
from natsort import natsorted


class SAMMProcessor(BaseProcessor):
    """SAMM数据集处理器"""
    
    # 3分类标签映射 (Objective Classes)
    LABEL_SET_3 = {
        'Anger': 1,        # Objective Class 3
        'Contempt': 1,     # Objective Class 4  
        'Disgust': 1,      # Objective Class 1
        'Fear': 1,         # Objective Class 6
        'Happiness': 0,    # Objective Class 7
        'Sadness': 1,      # Objective Class 5
        'Surprise': 2,     # Objective Class 2
        'Other': 1,        # 其他类别默认为negative
    }
    
    def __init__(self, data_root: str, output_root: str, num_workers: int = 4):
        super().__init__(data_root, output_root, num_workers)
        
        # SAMM特定路径
        self.samm_root = self.data_root / 'SAMM'
        self.annotation_file = Path('annotations/SAMM_Micro_FACS_Codes_v2.xlsx')
        
        # 输出路径
        self.processed_annotations = self.output_root / 'samm_annotations.csv'
        self.cropped_faces_dir = self.output_root / 'samm_cropped_faces'
        self.features_dir = self.output_root / 'samm_features'
        
        # 创建输出目录
        self.cropped_faces_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)
    
    def process_annotations(self) -> None:
        """处理SAMM标注文件"""
        print("\n[1/3] 处理SAMM标注文件...")
        
        # 检查标注文件是否存在
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"标注文件不存在: {self.annotation_file}")
        
        # 读取Excel文件（跳过前13行）
        print(f"读取标注文件: {self.annotation_file}")
        df = pd.read_excel(self.annotation_file, skiprows=13)
        
        # 打印Excel结构信息
        print(f"\n标注文件结构:")
        print(f"  - 总行数: {len(df)}")
        print(f"  - 列名: {list(df.columns)}")
        print(f"\n前3行数据:")
        print(df.head(3))
        
        # 提取关键信息
        annotations = []
        invalid_samples = []
        error_samples = []
        filtered_others = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="解析标注"):
            try:
                # 提取基本信息
                annotation = self._parse_annotation_row(row, idx)
                
                # 过滤掉 'Other' 类别（参照CASME2处理方式）
                if annotation['emotion'].lower() == 'other':
                    filtered_others.append({
                        'row': idx,
                        'subject': annotation['subject'],
                        'video_name': annotation['video_name'],
                        'emotion': annotation['emotion'],
                        'reason': '类别Other未映射到3分类'
                    })
                    continue
                
                # 验证数据有效性
                validation_result = self._validate_annotation(annotation)
                if validation_result['valid']:
                    annotations.append(annotation)
                else:
                    invalid_samples.append({
                        'row': idx,
                        'subject': annotation['subject'],
                        'video_name': annotation['video_name'],
                        'emotion': annotation['emotion'],
                        'reason': validation_result['reason']
                    })
                    
            except Exception as e:
                error_samples.append({
                    'row': idx,
                    'error': str(e)
                })
                continue
        
        # 转换为DataFrame
        df_annotations = pd.DataFrame(annotations)
        
        # 保存为CSV文件（确保subject列保持为字符串格式）
        print(f"\n保存标注到: {self.processed_annotations}")
        # 明确指定subject列为字符串类型，防止"006"被保存为数字6
        df_annotations['subject'] = df_annotations['subject'].astype(str)
        df_annotations.to_csv(self.processed_annotations, index=False, encoding='utf-8')
        
        # 打印统计信息
        print(f"\n{'='*60}")
        print(f"标注处理完成:")
        print(f"  - 有效样本: {len(annotations)}")
        print(f"  - 过滤'Other': {len(filtered_others)}")
        print(f"  - 无效样本: {len(invalid_samples)}")
        print(f"  - 解析错误: {len(error_samples)}")
        print(f"  - 保存路径: {self.processed_annotations}")
        print(f"{'='*60}")
        
        # 详细列出过滤的Other样本
        if filtered_others:
            print(f"\n过滤的'Other'样本详情 (共{len(filtered_others)}个):")
            for item in filtered_others[:5]:  # 只显示前5个
                print(f"  行{item['row']}: {item['subject']}/{item['video_name']} - {item['reason']}")
            if len(filtered_others) > 5:
                print(f"  ... 还有 {len(filtered_others) - 5} 个")
        
        # 详细列出无效样本
        if invalid_samples:
            print(f"\n无效样本详情 (共{len(invalid_samples)}个):")
            for item in invalid_samples:
                print(f"  行{item['row']}: {item['subject']}/{item['video_name']}")
                print(f"    原因: {item['reason']}")
        
        # 详细列出解析错误的样本
        if error_samples:
            print(f"\n解析错误样本详情 (共{len(error_samples)}个):")
            for item in error_samples:
                print(f"  行{item['row']}: {item['error']}")
        
        # 统计类别分布
        self._print_class_distribution(annotations)
    
    def _parse_annotation_row(self, row: pd.Series, row_idx: int) -> Dict:
        """
        解析SAMM标注行
        
        Args:
            row: Excel行数据
            row_idx: 行索引
            
        Returns:
            标注字典
        """
        # 提取主体ID（确保格式为3位数字）
        subject_raw = str(row['Subject']).strip()
        if subject_raw.replace('.0', '').isdigit():
            subject = f"{int(float(subject_raw)):03d}"
        else:
            subject = subject_raw
        
        # 提取视频名称
        video_name = str(row['Filename']).strip()
        
        # 提取帧索引
        onset_frame = int(row['Onset Frame'])
        apex_frame = int(row['Apex Frame'])
        offset_frame = int(row['Offset Frame'])
        
        # 提取情绪标签
        emotion = str(row['Estimated Emotion']).strip()
        
        # 映射到3分类标签
        label = self.LABEL_SET_3.get(emotion, -1)  # 如果没有映射，返回-1
        
        # 构建路径
        video_path = self.samm_root / subject / video_name
        cropped_face_path = self.cropped_faces_dir / subject / video_name
        optical_flow_path = self.features_dir / 'optical_flow' / subject / video_name
        face_feature_path = self.features_dir / 'face_features' / subject / video_name
        
        annotation = {
            'id': f'samm_{row_idx:04d}',
            'dataset': 'SAMM',
            'subject': subject,
            'video_name': video_name,
            'onset_frame': onset_frame,
            'apex_frame': apex_frame,
            'offset_frame': offset_frame,
            'emotion': emotion,
            'label': label,
            'action_units': str(row['Action Units']).strip() if pd.notna(row['Action Units']) else '',
            'objective_class': int(row['Objective Classes']) if pd.notna(row['Objective Classes']) else -1,
            'video_path': str(video_path),
            'cropped_face_path': str(cropped_face_path),
            'optical_flow_path': str(optical_flow_path),
            'face_feature_path': str(face_feature_path),
        }
        
        return annotation
    
    def _find_frame_file(self, video_path: Path, subject: str, frame_idx: int) -> Path:
        """
        查找SAMM帧文件（兼容4位和5位填充）
        
        SAMM数据集的帧文件命名不统一:
        - 有些视频: {subject}_{frame:04d}.jpg (4位填充)
        - 有些视频: {subject}_{frame:05d}.jpg (5位填充)
        
        Args:
            video_path: 视频目录路径
            subject: 主体ID
            frame_idx: 帧索引
            
        Returns:
            帧文件路径
            
        Raises:
            FileNotFoundError: 找不到帧文件
        """
        # 尝试5位填充
        frame_file_5 = video_path / f"{subject}_{frame_idx:05d}.jpg"
        if frame_file_5.exists():
            return frame_file_5
        
        # 尝试4位填充
        frame_file_4 = video_path / f"{subject}_{frame_idx:04d}.jpg"
        if frame_file_4.exists():
            return frame_file_4
        
        # 都不存在，抛出错误
        raise FileNotFoundError(
            f"帧文件不存在: {frame_file_5} 或 {frame_file_4}"
        )
    
    def _validate_annotation(self, annotation: Dict) -> Dict:
        """
        验证标注数据有效性（参照CASME2方法）
        
        Args:
            annotation: 标注字典
            
        Returns:
            包含验证结果和原因的字典
        """
        # 检查必要字段
        if not annotation['subject'] or not annotation['video_name']:
            return {'valid': False, 'reason': '缺少subject或video_name字段'}
        
        # 检查帧号的合理性
        if annotation['onset_frame'] <= 0:
            return {'valid': False, 'reason': f'onset_frame({annotation["onset_frame"]}) <= 0'}
        
        # apex必须严格大于onset（不允许相等）
        if annotation['apex_frame'] <= annotation['onset_frame']:
            return {'valid': False, 'reason': f'apex_frame({annotation["apex_frame"]}) <= onset_frame({annotation["onset_frame"]})'}
        
        # offset可以等于apex（近似认为apex正确）
        if annotation['offset_frame'] < annotation['apex_frame']:
            return {'valid': False, 'reason': f'offset_frame({annotation["offset_frame"]}) < apex_frame({annotation["apex_frame"]})'}
        
        # 检查视频路径是否存在
        video_path = Path(annotation['video_path'])
        if not video_path.exists():
            return {'valid': False, 'reason': f'视频路径不存在: {video_path}'}
        
        # 检查标签是否有效映射
        if annotation['label'] == -1:
            return {'valid': False, 'reason': f'情绪标签"{annotation["emotion"]}"未映射到3分类'}
        
        return {'valid': True, 'reason': ''}
    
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
        
        label_names = {0: 'happiness', 1: 'negative', 2: 'surprise'}
        print(f"\n3分类标签分布:")
        for label in sorted(label_counts.keys()):
            label_name = label_names.get(label, f'unknown({label})')
            count = label_counts[label]
            print(f"  - {label_name} (label={label}): {count}")
    
    def crop_faces(self) -> None:
        """裁剪人脸 - 只裁剪保存起始帧和顶点帧"""
        print("\n[2/3] 裁剪人脸...")
        
        # 检查标注文件是否存在
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行annotations阶段生成标注文件: {self.processed_annotations}")
        
        # 读取标注文件（明确指定subject列为字符串类型）
        print(f"读取标注文件: {self.processed_annotations}")
        df_annotations = pd.read_csv(
            self.processed_annotations,
            dtype={'subject': str}  # 确保subject保持为字符串格式（如"006"）
        )
        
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
                subject = str(row['subject'])  # 已在read_csv时指定为字符串，直接使用
                onset_frame_idx = int(row['onset_frame'])
                apex_frame_idx = int(row['apex_frame'])
                cropped_face_dir = Path(row['cropped_face_path'])
                
                # 创建输出目录
                cropped_face_dir.mkdir(parents=True, exist_ok=True)
                
                # SAMM数据集：帧文件命名格式 {subject}_{frame}.jpg
                # 注意：有些是4位填充，有些是5位填充，使用_find_frame_file自动查找
                onset_frame_file = self._find_frame_file(video_path, subject, onset_frame_idx)
                apex_frame_file = self._find_frame_file(video_path, subject, apex_frame_idx)
                
                # 定义输出路径
                onset_output_path = cropped_face_dir / f"onset_frame_{onset_frame_idx}.jpg"
                apex_output_path = cropped_face_dir / f"apex_frame_{apex_frame_idx}.jpg"
                
                # 使用FaceCropper处理帧对（起始帧和顶点帧）
                face_cropper.process_frame_pair(
                    onset_frame_path=str(onset_frame_file),
                    apex_frame_path=str(apex_frame_file),
                    onset_output_path=str(onset_output_path),
                    apex_output_path=str(apex_output_path)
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
    
    def validate_apex_detection(self, lambda_param: float = 0.4, max_samples: int = None) -> Dict:
        """
        验证顶点帧检测算法 - 与标注的apex对比
        
        Args:
            lambda_param: UPC宽度限制的超参数λ
            max_samples: 最多验证的样本数（None表示全部）
            
        Returns:
            验证结果字典，包含准确率、平均误差等指标
        """
        print("\n验证顶点帧检测算法 (SAMM)...")
        print(f"参数: lambda={lambda_param}, max_samples={max_samples}")
        
        # 读取标注
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行annotations阶段: {self.processed_annotations}")
        
        df_annotations = pd.read_csv(
            self.processed_annotations,
            dtype={'subject': str}  # 确保subject保持为字符串格式
        )
        
        # 限制样本数量
        if max_samples is not None:
            df_annotations = df_annotations.head(max_samples)
        
        # 初始化ApexDetector
        try:
            apex_detector = ApexDetector(
                predictor_path='weights/dlib/shape_predictor_68_face_landmarks.dat',
                optical_flow_method='tvl1'
            )
            print("顶点帧检测器初始化完成 (光流+应变+RoI方法, TV-L1算法)")
        except FileNotFoundError as e:
            print(f"\n错误: {e}")
            print("请从以下地址下载模型文件:")
            print("  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            raise
        
        # 验证结果
        results = []
        success_count = 0
        failed_count = 0
        
        # 创建可视化输出目录
        viz_output_dir = self.output_root / 'apex_detection_validation_samm'
        viz_output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n开始验证 (共{len(df_annotations)}个样本)...")
        
        for idx, row in tqdm(df_annotations.iterrows(), total=len(df_annotations), desc="验证顶点帧检测"):
            try:
                video_path = Path(row['video_path'])
                onset_frame = int(row['onset_frame'])
                apex_ground_truth = int(row['apex_frame'])
                offset_frame = int(row['offset_frame'])
                subject = row['subject']
                video_name = row['video_name']
                
                # 获取所有帧文件（SAMM: {subject}_{frame_idx:05d}.jpg或{subject}_{frame_idx:04d}.jpg）
                frame_files = []
                for frame_idx in range(onset_frame, offset_frame + 1):
                    # 尝试5位填充
                    frame_file_5 = video_path / f"{subject}_{frame_idx:05d}.jpg"
                    if frame_file_5.exists():
                        frame_files.append(str(frame_file_5))
                    else:
                        # 尝试4位填充
                        frame_file_4 = video_path / f"{subject}_{frame_idx:04d}.jpg"
                        if frame_file_4.exists():
                            frame_files.append(str(frame_file_4))
                
                if len(frame_files) < 2:
                    raise ValueError(f"帧数不足: {len(frame_files)}")
                
                # 检测顶点帧（返回相对于onset的索引）
                apex_idx_relative = apex_detector.detect_apex(
                    frame_files,
                    save_visualization=True,
                    output_dir=str(viz_output_dir / subject),
                    video_name=video_name,
                    lambda_param=lambda_param,
                    ground_truth_apex=apex_ground_truth - onset_frame  # 传递相对于onset的ground truth索引
                )
                
                if apex_idx_relative is None:
                    raise ValueError("顶点帧检测失败")
                
                # 计算绝对帧号
                apex_detected = onset_frame + apex_idx_relative
                
                # 计算误差
                error = abs(apex_detected - apex_ground_truth)
                
                results.append({
                    'id': row['id'],
                    'subject': subject,
                    'video_name': video_name,
                    'onset': onset_frame,
                    'apex_gt': apex_ground_truth,
                    'apex_detected': apex_detected,
                    'offset': offset_frame,
                    'error': error,
                    'num_frames': len(frame_files),
                    'status': 'success'
                })
                
                success_count += 1
                
            except Exception as e:
                failed_count += 1
                results.append({
                    'id': row['id'],
                    'subject': row['subject'],
                    'video_name': row['video_name'],
                    'onset': int(row['onset_frame']),
                    'apex_gt': int(row['apex_frame']),
                    'apex_detected': -1,
                    'offset': int(row['offset_frame']),
                    'error': -1,
                    'num_frames': -1,
                    'status': 'failed',
                    'error_msg': str(e)
                })
                print(f"\n验证失败 [{row['subject']}/{row['video_name']}]: {e}")
                continue
        
        # 保存验证结果
        results_df = pd.DataFrame(results)
        results_file = viz_output_dir / 'validation_results.csv'
        results_df.to_csv(results_file, index=False, encoding='utf-8')
        
        # 计算统计指标（只计算成功的样本）
        success_results = [r for r in results if r['status'] == 'success']
        
        if len(success_results) > 0:
            errors = [r['error'] for r in success_results]
            num_frames_list = [r['num_frames'] for r in success_results]
            
            mean_error = sum(errors) / len(errors)
            median_error = sorted(errors)[len(errors) // 2]
            max_error = max(errors)
            min_error = min(errors)
            
            # 计算NMAE (Normalized Mean Absolute Error)
            nmae_values = [errors[i] / num_frames_list[i] for i in range(len(errors))]
            nmae = sum(nmae_values) / len(nmae_values)
            
            # 计算在不同容错范围内的准确率
            exact_match = sum(1 for e in errors if e == 0)
            within_1 = sum(1 for e in errors if e <= 1)
            within_2 = sum(1 for e in errors if e <= 2)
            within_3 = sum(1 for e in errors if e <= 3)
            within_5 = sum(1 for e in errors if e <= 5)
            within_10 = sum(1 for e in errors if e <= 10)
            within_15 = sum(1 for e in errors if e <= 15)
            within_20 = sum(1 for e in errors if e <= 20)
            
            exact_acc = exact_match / len(success_results) * 100
            acc_1 = within_1 / len(success_results) * 100
            acc_2 = within_2 / len(success_results) * 100
            acc_3 = within_3 / len(success_results) * 100
            acc_5 = within_5 / len(success_results) * 100
            acc_10 = within_10 / len(success_results) * 100
            acc_15 = within_15 / len(success_results) * 100
            acc_20 = within_20 / len(success_results) * 100
        else:
            mean_error = median_error = max_error = min_error = nmae = -1
            exact_acc = acc_1 = acc_2 = acc_3 = acc_5 = acc_10 = acc_15 = acc_20 = 0
        
        # 打印验证报告
        print(f"\n{'='*60}")
        print(f"顶点帧检测验证报告 (SAMM):")
        print(f"  - 总样本数: {len(df_annotations)}")
        print(f"  - 成功验证: {success_count}")
        print(f"  - 验证失败: {failed_count}")
        print(f"\n误差统计 (成功样本):")
        print(f"  - 平均误差: {mean_error:.2f} 帧")
        print(f"  - 中位误差: {median_error:.2f} 帧")
        print(f"  - 最大误差: {max_error} 帧")
        print(f"  - 最小误差: {min_error} 帧")
        print(f"  - NMAE (归一化平均绝对误差): {nmae:.4f}")
        print(f"\n准确率 (不同容错范围):")
        print(f"  - 完全匹配 (error=0): {exact_acc:.2f}%")
        print(f"  - 1帧以内 (error<=1): {acc_1:.2f}%")
        print(f"  - 2帧以内 (error<=2): {acc_2:.2f}%")
        print(f"  - 3帧以内 (error<=3): {acc_3:.2f}%")
        print(f"  - 5帧以内 (error<=5): {acc_5:.2f}%")
        print(f"  - 10帧以内 (error<=10): {acc_10:.2f}%")
        print(f"  - 15帧以内 (error<=15): {acc_15:.2f}%")
        print(f"  - 20帧以内 (error<=20): {acc_20:.2f}%")
        print(f"\n结果保存:")
        print(f"  - CSV文件: {results_file}")
        print(f"  - 可视化: {viz_output_dir}")
        
        # 保存验证报告到logs目录
        from datetime import datetime
        logs_dir = Path('logs')
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = logs_dir / f'samm_validation_report_{timestamp}.txt'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(f"{'='*60}\n")
            f.write(f"顶点帧检测验证报告 (SAMM)\n")
            f.write(f"验证时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Lambda参数: {lambda_param}\n")
            f.write(f"{'='*60}\n\n")
            
            f.write(f"样本统计:\n")
            f.write(f"  - 总样本数: {len(df_annotations)}\n")
            f.write(f"  - 成功验证: {success_count}\n")
            f.write(f"  - 验证失败: {failed_count}\n\n")
            
            f.write(f"误差统计 (成功样本):\n")
            f.write(f"  - 平均误差: {mean_error:.2f} 帧\n")
            f.write(f"  - 中位误差: {median_error:.2f} 帧\n")
            f.write(f"  - 最大误差: {max_error} 帧\n")
            f.write(f"  - 最小误差: {min_error} 帧\n")
            f.write(f"  - NMAE (归一化平均绝对误差): {nmae:.4f}\n\n")
            
            f.write(f"准确率 (不同容错范围):\n")
            f.write(f"  - 完全匹配 (error=0): {exact_acc:.2f}%\n")
            f.write(f"  - 1帧以内 (error<=1): {acc_1:.2f}%\n")
            f.write(f"  - 2帧以内 (error<=2): {acc_2:.2f}%\n")
            f.write(f"  - 3帧以内 (error<=3): {acc_3:.2f}%\n")
            f.write(f"  - 5帧以内 (error<=5): {acc_5:.2f}%\n")
            f.write(f"  - 10帧以内 (error<=10): {acc_10:.2f}%\n")
            f.write(f"  - 15帧以内 (error<=15): {acc_15:.2f}%\n")
            f.write(f"  - 20帧以内 (error<=20): {acc_20:.2f}%\n\n")
            
            f.write(f"结果文件:\n")
            f.write(f"  - CSV文件: {results_file}\n")
            f.write(f"  - 可视化目录: {viz_output_dir}\n")
            f.write(f"  - 验证报告: {report_file}\n")
        
        print(f"  - 验证报告: {report_file}")
        print(f"{'='*60}")
        
        return {
            'total_samples': len(df_annotations),
            'success_count': success_count,
            'failed_count': failed_count,
            'mean_error': mean_error,
            'median_error': median_error,
            'max_error': max_error,
            'min_error': min_error,
            'nmae': nmae,
            'exact_accuracy': exact_acc,
            'accuracy_within_1': acc_1,
            'accuracy_within_2': acc_2,
            'accuracy_within_3': acc_3,
            'accuracy_within_5': acc_5,
            'accuracy_within_10': acc_10,
            'accuracy_within_15': acc_15,
            'accuracy_within_20': acc_20,
            'results_file': str(results_file),
            'viz_dir': str(viz_output_dir)
        }
    
    def extract_features(self) -> None:
        """提取人脸特征和光流特征"""
        print("\n[3/3] 提取人脸特征和光流特征...")
        
        # 检查标注文件
        if not self.processed_annotations.exists():
            raise FileNotFoundError(f"请先运行annotations阶段: {self.processed_annotations}")
        
        # 检查裁剪后的人脸是否存在
        if not self.cropped_faces_dir.exists():
            raise FileNotFoundError(f"请先运行crop_face阶段: {self.cropped_faces_dir}")
        
        # 读取标注（明确指定subject列为字符串类型）
        print(f"读取标注文件: {self.processed_annotations}")
        df_annotations = pd.read_csv(
            self.processed_annotations,
            dtype={'subject': str}  # 确保subject保持为字符串格式（如"006"）
        )
        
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
