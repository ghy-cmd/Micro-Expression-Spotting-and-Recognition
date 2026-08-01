"""
顶点帧检测工具
基于光流和光应变（Optical Strain）+ RoI策略
参考论文方法，使用头部运动补偿
"""

import cv2
import dlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, List
from tqdm import tqdm


class ApexDetector:
    """
    顶点帧检测器
    
    使用光流和光应变结合RoI策略检测微表情顶点帧
    关键特性：
    1. 只需首帧检测landmark（降低计算成本）
    2. 使用鼻子作为参考点进行头部运动补偿
    3. 计算多个RoI的光流和光应变特征
    4. 通过峰值检测找到apex帧
    """
    
    # RoI landmark索引定义（68点dlib模型）
    RIGHT_EYEBROW_INDICES = [17, 19, 21]  # 右眉（图像左侧）
    LEFT_EYEBROW_INDICES = [22, 24, 26]   # 左眉（图像右侧）
    RIGHT_EYE_INDICES = list(range(36, 42))  # 右眼
    LEFT_EYE_INDICES = list(range(42, 48))   # 左眼
    RIGHT_MOUTH_INDICES = [48, 49, 59]    # 右嘴角
    LEFT_MOUTH_INDICES = [53, 54, 55]     # 左嘴角
    NOSE_TIP_INDEX = 28                   # 鼻尖（参考点）
    
    def __init__(self, 
                 predictor_path: str = 'weights/dlib/shape_predictor_68_face_landmarks.dat',
                 optical_flow_method: str = 'tvl1'):
        """
        初始化顶点帧检测器
        
        Args:
            predictor_path: dlib人脸关键点预测器模型路径
            optical_flow_method: 光流算法 ('farneback' 快速 或 'tvl1' 精确，默认tvl1)
        """
        if not Path(predictor_path).exists():
            raise FileNotFoundError(
                f"dlib模型文件不存在: {predictor_path}\n"
                f"请从 http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 下载"
            )
        
        self.predictor_path = predictor_path
        self.optical_flow_method = optical_flow_method
        
        # 初始化dlib检测器
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
    
    def detect_landmarks(self, img: np.ndarray) -> Optional[np.ndarray]:
        """
        检测人脸68个关键点
        
        Args:
            img: 输入图像（BGR格式）
            
        Returns:
            landmarks: (68, 2) ndarray，或None（检测失败）
        """
        faces = self.detector(img, 1)
        if len(faces) == 0:
            return None
        
        # 使用第一个检测到的人脸
        rect = faces[0]
        shape = self.predictor(img, rect)
        
        coords = np.zeros((68, 2), dtype=np.int32)
        for i in range(68):
            coords[i, 0] = shape.part(i).x
            coords[i, 1] = shape.part(i).y
        
        return coords
    
    def get_landmark_with_offset(self, landmarks: np.ndarray, idx: int, 
                                 shift_x: int, shift_y: int, 
                                 limit_x: int, limit_y: int) -> Tuple[int, int]:
        """
        获取带偏移的landmark坐标（用于扩展RoI范围）
        
        Args:
            landmarks: 68个关键点
            idx: 关键点索引
            shift_x: x方向偏移
            shift_y: y方向偏移
            limit_x: x方向最大值
            limit_y: y方向最大值
            
        Returns:
            (x, y): 偏移后的坐标
        """
        x = max(min(landmarks[idx][0] + shift_x, limit_x - 1), 0)
        y = max(min(landmarks[idx][1] + shift_y, limit_y - 1), 0)
        return (int(x), int(y))
    
    def extract_roi(self, img: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        """
        提取RoI区域
        
        Args:
            img: 输入图像
            vertices: RoI顶点列表
            
        Returns:
            mask: RoI mask
        """
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(vertices)], 1)
        return mask
    
    def pol2cart(self, rho: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """将极坐标转换为笛卡尔坐标"""
        x = rho * np.cos(phi)
        y = rho * np.sin(phi)
        return x, y
    
    def compute_optical_strain(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        计算光应变（Optical Strain）
        
        公式: OS = sqrt(ux^2 + vy^2 + 0.5*(uy + vx)^2)
        其中 ux = du/dx, uy = du/dy, vx = dv/dx, vy = dv/dy
        
        Args:
            u: 水平光流分量
            v: 竖直光流分量
            
        Returns:
            strain: 光应变
        """
        # 转换为DataFrame以便计算shift
        u_df = pd.DataFrame(u)
        v_df = pd.DataFrame(v)
        
        # 计算梯度
        ux = u_df - u_df.shift(-1, axis=1)
        uy = u_df - u_df.shift(-1, axis=0)
        vx = v_df - v_df.shift(-1, axis=1)
        vy = v_df - v_df.shift(-1, axis=0)
        
        # 填充NaN值
        ux = ux.ffill(axis=1).ffill(axis=0).fillna(0).values
        uy = uy.ffill(axis=1).ffill(axis=0).fillna(0).values
        vx = vx.ffill(axis=1).ffill(axis=0).fillna(0).values
        vy = vy.ffill(axis=1).ffill(axis=0).fillna(0).values
        
        # 计算应变
        strain = np.sqrt(ux**2 + vy**2 + 0.5 * (uy + vx)**2)
        return strain
    
    def compute_optical_flow_sequence(self, 
                                      frame_paths: List[str],
                                      reference_frame: np.ndarray,
                                      roi_vertices_dict: dict,
                                      nose_point: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算整个视频序列的光流和光应变特征
        
        Args:
            frame_paths: 帧文件路径列表
            reference_frame: 参考帧（用于landmark检测）
            roi_vertices_dict: RoI顶点字典
            nose_point: 鼻尖坐标（用于头部运动补偿）
            
        Returns:
            of_features: (n_frames, n_rois) 光流特征
            os_features: (n_frames, n_rois) 光应变特征
        """
        n_frames = len(frame_paths)
        n_rois = 4  # right_eyebrow, left_eyebrow, right_mouth, left_mouth (去掉global和eye)
        
        of_features = np.zeros((n_frames, n_rois))
        os_features = np.zeros((n_frames, n_rois))
        
        # 转换参考帧为灰度
        ref_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY).astype(np.uint8)
        
        for idx in tqdm(range(n_frames), desc="计算光流/应变", leave=False):
            # 读取当前帧
            current_frame = cv2.imread(frame_paths[idx])
            if current_frame is None:
                continue
            
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            
            # 亮度归一化（对齐到参考帧）
            current_gray = current_gray - current_gray.mean() + ref_gray.mean()
            current_gray = np.array(current_gray, dtype=np.uint8)
            
            # 计算光流
            if self.optical_flow_method == 'farneback':
                flow = cv2.calcOpticalFlowFarneback(
                    ref_gray, current_gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
            elif self.optical_flow_method == 'tvl1':
                optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()
                flow = optical_flow.calc(ref_gray, current_gray, None)
            else:
                raise ValueError(f"不支持的光流算法: {self.optical_flow_method}")
            
            # 转换为笛卡尔坐标
            magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            u, v = self.pol2cart(magnitude, angle)
            
            # 计算光应变
            op_strain = self.compute_optical_strain(u, v)
            
            # 头部运动补偿（使用鼻尖区域作为参考）
            ny, nx = nose_point
            nose_u_mean = u[max(0, ny-4):ny+4, max(0, nx-4):nx+4].mean()
            nose_v_mean = v[max(0, ny-4):ny+4, max(0, nx-4):nx+4].mean()
            nose_strain_mean = op_strain[max(0, ny-4):ny+4, max(0, nx-4):nx+4].mean()
            
            u = np.abs(u - nose_u_mean)
            v = np.abs(v - nose_v_mean)
            op_flow = np.sqrt(u**2 + v**2)
            op_strain = op_strain - nose_strain_mean
            
            # 计算局部RoI特征（只保留eyebrow和mouth，去掉global和eye）
            roi_names = ['right_eyebrow', 'left_eyebrow', 'right_mouth', 'left_mouth']
            for roi_idx, roi_name in enumerate(roi_names):
                mask = roi_vertices_dict[roi_name]
                of_features[idx, roi_idx] = cv2.mean(op_flow, mask=mask)[0]
                os_features[idx, roi_idx] = cv2.mean(op_strain, mask=mask)[0]
        
        return of_features, os_features
    
    def savitzky_golay_filter(self, data: np.ndarray, window_size: int = 5, poly_order: int = 2) -> np.ndarray:
        """
        Savitzky-Golay滤波器 - 平滑光流/应变曲线
        
        参考论文方法：使用最小二乘法拟合多项式来平滑曲线
        
        Args:
            data: 输入数据序列 (1D array)
            window_size: 滑动窗口大小 (2n+1)，必须为奇数
            poly_order: 多项式阶数 k
            
        Returns:
            smoothed: 平滑后的数据
        """
        if window_size % 2 == 0:
            window_size += 1  # 确保为奇数
        
        if window_size > len(data):
            window_size = len(data) if len(data) % 2 == 1 else len(data) - 1
        
        if poly_order >= window_size:
            poly_order = window_size - 1
        
        # 使用scipy的savgol_filter
        from scipy.signal import savgol_filter
        try:
            smoothed = savgol_filter(data, window_size, poly_order, mode='nearest')
        except:
            # 如果失败，返回原始数据
            smoothed = data
        
        return smoothed
    
    def find_unimodal_interval(self, smoothed_data: np.ndarray, peak_idx: int) -> int:
        """
        找到以peak_idx为中心的最大单峰模式区间
        
        Args:
            smoothed_data: 平滑后的数据
            peak_idx: 候选峰值点索引
            
        Returns:
            delta: 单峰区间的半宽度（区间为[peak_idx-delta, peak_idx+delta]）
        """
        n = len(smoothed_data)
        delta = 0
        
        # 向前后扩展，找到最大的单调区间
        while True:
            delta += 1
            
            # 检查边界
            if peak_idx - delta < 0 or peak_idx + delta >= n:
                delta -= 1
                break
            
            # 检查左侧单调递增
            left_monotonic = True
            for j in range(peak_idx - delta, peak_idx):
                if smoothed_data[j] > smoothed_data[j + 1]:
                    left_monotonic = False
                    break
            
            # 检查右侧单调递减
            right_monotonic = True
            for j in range(peak_idx, peak_idx + delta):
                if smoothed_data[j] < smoothed_data[j + 1]:
                    right_monotonic = False
                    break
            
            # 如果不满足单峰条件，停止扩展
            if not (left_monotonic and right_monotonic):
                delta -= 1
                break
        
        return delta
    
    def find_apex_from_sequence(self, os_features: np.ndarray, of_features: np.ndarray = None,
                               lambda_param: float = 0.4,
                               os_weight: float = 0.6, of_weight: float = 0.4,
                               save_visualization: bool = False, output_dir: str = None,
                               video_name: str = "video", 
                               allow_fallback_voting: bool = True,
                               ground_truth_apex: Optional[int] = None) -> int:
        """
        从特征序列中找到apex帧 - 使用论文的UPC方法，结合光流和光应变特征
        
        方法：
        1. 对每个RoI的光应变曲线使用Savitzky-Golay滤波器平滑
        2. 找到所有局部最大值作为候选集
        3. 对每个候选点，计算其单峰模式区间宽度
        4. 应用宽度限制：w >= max{5, λL}
        5. 使用加权组合得分选择顶点：score = α×光应变 + β×光流
        
        Args:
            os_features: (n_frames, n_rois) 光应变特征矩阵
            of_features: (n_frames, n_rois) 光流特征矩阵（可选，如果为None则只用光应变）
            lambda_param: UPC宽度限制的超参数λ (默认0.4)
            os_weight: 光应变权重α (默认0.6)
            of_weight: 光流权重β (默认0.4)
            save_visualization: 是否保存可视化结果
            output_dir: 可视化结果保存目录
            video_name: 视频名称（用于文件命名）
            allow_fallback_voting: 是否允许降级（全局最大值）的RoI参与投票 (默认True)
            ground_truth_apex: 真实的顶点帧索引（用于可视化对比，可选）
            
        Returns:
            apex_idx: 顶点帧索引
        """
        import matplotlib.pyplot as plt
        import matplotlib
        import matplotlib.font_manager as fm
        matplotlib.use('Agg')  # 使用非交互式后端

        # 设置中文宋体字体
        _simsun_candidates = [
            'SimSun', 'STSong', 'Songti SC', 'AR PL UMing CN',
            'WenQuanYi Bitmap Song', 'NSimSun',
        ]
        _cn_font = None
        for _fname in _simsun_candidates:
            if any(_fname.lower() in f.name.lower() for f in fm.fontManager.ttflist):
                _cn_font = _fname
                break
        if _cn_font:
            matplotlib.rcParams['font.family'] = _cn_font
        else:
            # 回退：使用系统中第一个支持中文的字体
            matplotlib.rcParams['font.family'] = ['sans-serif']
            matplotlib.rcParams['font.sans-serif'] = ['SimSun', 'STSong', 'Songti SC',
                                                       'PingFang SC', 'Heiti TC',
                                                       'WenQuanYi Micro Hei', 'Arial Unicode MS']
        matplotlib.rcParams['axes.unicode_minus'] = False  # 负号正常显示
        
        # 使用光应变特征作为主特征
        features = os_features
        n_frames, n_rois = features.shape
        
        # 检查是否使用加权组合
        use_combined_score = (of_features is not None)
        
        # RoI名称（只保留4个：左右眉毛、左右嘴角）
        roi_names = ['右眉毛', '左眉毛', 
                    '右嘴角', '左嘴角']
        
        # 每个RoI的候选apex点和状态
        roi_apex_candidates = []
        roi_status = []  # 'valid' 或 'fallback'
        
        # 用于可视化（4个RoI需要2行2列）
        if save_visualization and output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            axes = axes.flatten()
        
        for roi_idx in range(n_rois):
            # 1. 提取当前RoI的特征序列
            roi_feature = features[:, roi_idx]
            
            # 2. Savitzky-Golay滤波平滑曲线
            # 使用更大的窗口来消除峰值附近的小波动
            # 保持poly_order=2以保留峰值特征，但通过高斯平滑消除局部抖动
            window_size = max(7, min(int(n_frames * 0.3), n_frames // 2))
            if window_size % 2 == 0:
                window_size += 1
            
            # 第一次平滑：SG滤波 (poly_order=2，保留峰值特征)
            smoothed = self.savitzky_golay_filter(roi_feature, window_size=window_size, poly_order=2)
            
            # 第二次平滑：高斯滤波，消除峰值附近的小波动
            from scipy.ndimage import gaussian_filter1d
            sigma = max(1.0, window_size / 7.0)  # 高斯核标准差，与窗口大小成正比
            smoothed = gaussian_filter1d(smoothed, sigma=sigma, mode='nearest')
            
            # 3. 找到所有局部最大值作为候选集A
            candidates = []
            for i in range(1, n_frames - 1):
                if smoothed[i - 1] <= smoothed[i] and smoothed[i] >= smoothed[i + 1]:
                    candidates.append(i)
            
            # 如果没有局部最大值，舍弃这个RoI
            if len(candidates) == 0:
                roi_status.append('excluded')
                # 添加一个占位符，保持索引一致
                roi_apex_candidates.append({
                    'idx': -1,
                    'status': 'excluded'
                })
                # 继续处理可视化，然后跳到下一个RoI
                if save_visualization and output_dir:
                    ax = axes[roi_idx]
                    ax.plot(range(n_frames), roi_feature, 'o-', 
                           color='lightblue', markersize=3, linewidth=1, 
                           label='原始曲线', alpha=0.6)
                    ax.plot(range(n_frames), smoothed, '-', 
                           color='blue', linewidth=2, label='平滑曲线（SG滤波）')
                    ax.set_title(f'{roi_names[roi_idx]} - 无局部极大值', 
                                fontsize=12, fontweight='bold', color='red')
                    ax.set_xlabel('帧编号', fontsize=10)
                    ax.set_ylabel('光应变幅值', fontsize=10)
                    ax.text(0.5, 0.5, '已排除\n（无局部极大值）', 
                           transform=ax.transAxes, fontsize=14, color='red',
                           ha='center', va='center',
                           bbox=dict(boxstyle='round', facecolor='pink', alpha=0.7))
                continue  # 跳过这个RoI
            
            # 4. 对每个候选点，计算单峰模式区间宽度
            valid_candidates = []
            all_candidates_with_width = []  # 保存所有候选点的宽度信息
            
            for candidate_idx in candidates:
                delta = self.find_unimodal_interval(smoothed, candidate_idx)
                interval_width = 2 * delta + 1
                
                cand_info = {
                    'idx': candidate_idx,
                    'amplitude': smoothed[candidate_idx],
                    'width': interval_width,
                    'delta': delta
                }
                all_candidates_with_width.append(cand_info)
                
                # 5. 应用宽度限制
                min_width = max(5, int(lambda_param * n_frames))
                
                if interval_width >= min_width:
                    valid_candidates.append(cand_info)
            
            # 6. 选择候选点
            if len(valid_candidates) > 0:
                # 有满足宽度限制的，选择幅值最大的
                best_candidate = max(valid_candidates, key=lambda x: x['amplitude'])
                apex_idx_roi = best_candidate['idx']
                roi_status.append('valid')
            else:
                # 没有满足宽度限制的，从所有局部最大值中选择幅值最大的
                best_candidate = max(all_candidates_with_width, key=lambda x: x['amplitude'])
                apex_idx_roi = best_candidate['idx']
                roi_status.append('local_max')  # 新状态：局部最大值（但不满足宽度限制）
            
            # 保存候选点（后续决定是否参与投票）
            roi_apex_candidates.append({
                'idx': apex_idx_roi,
                'status': roi_status[-1],
                'os_amplitude': best_candidate['amplitude'],  # 光应变幅值
                'roi_idx': roi_idx  # 保存RoI索引，用于后续获取光流幅值
            })
            
            # 可视化
            if save_visualization and output_dir:
                ax = axes[roi_idx]
                
                # 绘制原始曲线
                ax.plot(range(n_frames), roi_feature, 'o-', 
                       color='lightblue', markersize=3, linewidth=1, 
                       label='原始曲线', alpha=0.6)
                
                # 绘制平滑后的曲线
                ax.plot(range(n_frames), smoothed, '-', 
                       color='blue', linewidth=2, label='平滑曲线（SG滤波）')
                
                # 标记所有候选峰值
                for cand_info in all_candidates_with_width:
                    cand_idx = cand_info['idx']
                    ax.plot(cand_idx, smoothed[cand_idx], 'x', 
                           color='orange', markersize=8, markeredgewidth=2)
                
                # 标记最佳候选点的单峰区间
                # 如果是valid状态，用绿色标记最佳候选（幅值最大的那个）
                # 如果是local_max状态，用黄色标记最佳候选（幅值最大但不满足宽度限制）
                if roi_status[roi_idx] == 'valid':
                    idx = best_candidate['idx']
                    delta = best_candidate['delta']
                    ax.axvspan(idx - delta, idx + delta, 
                              alpha=0.2, color='green')
                elif roi_status[roi_idx] == 'local_max':
                    idx = best_candidate['idx']
                    delta = best_candidate['delta']
                    ax.axvspan(idx - delta, idx + delta, 
                              alpha=0.2, color='yellow')
                
                # 标记最终选择的apex
                current_status = roi_status[roi_idx]
                if current_status == 'valid':
                    marker_color = 'red'
                    marker_label = f'候选顶点帧（第{apex_idx_roi}帧）- 有效'
                elif current_status == 'local_max':
                    marker_color = 'darkorange'
                    marker_label = f'候选顶点帧（第{apex_idx_roi}帧）- 局部极大'
                else:
                    marker_color = 'gray'
                    marker_label = f'已排除'
                
                ax.plot(apex_idx_roi, smoothed[apex_idx_roi], '*', 
                       color=marker_color, markersize=15, markeredgewidth=2,
                       label=marker_label)
                
                # 标记真实的顶点帧（ground truth）
                if ground_truth_apex is not None:
                    ax.axvline(x=ground_truth_apex, color='purple', linestyle='--', 
                              linewidth=2, alpha=0.7, label=f'真实标注（第{ground_truth_apex}帧）')
                
                # 标注
                ax.set_title(f'{roi_names[roi_idx]} - 顶点帧检测', fontsize=12, fontweight='bold')
                ax.set_xlabel('帧编号', fontsize=10)
                ax.set_ylabel('光应变幅值', fontsize=10)
                ax.legend(loc='best', fontsize=8)
                ax.grid(True, alpha=0.3)
                
                # 添加参数信息
                info_text = f'窗口: {window_size}, λ: {lambda_param}\n'
                info_text += f'最小宽度: {max(5, int(lambda_param * n_frames))}\n'
                info_text += f'选中宽度: {best_candidate["width"]}\n'
                if current_status == 'valid':
                    info_text += f'状态: 有效 ✓'
                elif current_status == 'local_max':
                    info_text += f'状态: 局部极大（< 最小宽度）'
                
                # 暂存ax引用，后续更新投票状态
                roi_apex_candidates[roi_idx]['ax'] = ax
                roi_apex_candidates[roi_idx]['info_text'] = info_text
        
        # 7. 决定投票策略并计算加权组合得分
        # 优先级：valid > local_max > excluded
        valid_roi_indices = [i for i, cand in enumerate(roi_apex_candidates) 
                            if cand['status'] == 'valid']
        local_max_roi_indices = [i for i, cand in enumerate(roi_apex_candidates) 
                                if cand['status'] == 'local_max']
        
        if len(valid_roi_indices) > 0:
            # 有valid候选点
            voting_indices = valid_roi_indices
            voting_strategy = 'valid_only'
            # 更新状态：local_max被排除
            for i in local_max_roi_indices:
                roi_status[i] = 'excluded'
        elif len(local_max_roi_indices) > 0:
            # 没有valid，但有local_max
            voting_indices = local_max_roi_indices
            voting_strategy = 'local_max_only'
        else:
            # 所有RoI都被排除
            voting_indices = []
            voting_strategy = 'no_votes'
        
        # 8. 计算加权组合得分并选择最佳帧
        if len(voting_indices) == 0:
            # 没有任何候选点，降级到全局策略
            for i, cand in enumerate(roi_apex_candidates):
                if cand['status'] != 'excluded' and cand['idx'] >= 0:
                    apex_idx = cand['idx']
                    break
            else:
                apex_idx = n_frames // 2
        else:
            # 计算每个候选帧的加权组合得分
            frame_scores = {}
            
            for i in voting_indices:
                cand = roi_apex_candidates[i]
                frame_idx = cand['idx']
                roi_idx = cand['roi_idx']
                
                # 光应变幅值（已归一化到平滑后的曲线）
                os_amp = cand['os_amplitude']
                
                if use_combined_score:
                    # 获取该帧在该RoI的光流幅值
                    of_amp = of_features[frame_idx, roi_idx]
                    
                    # 收集该帧的所有RoI的os和of值（用于后续取最大值）
                    if frame_idx not in frame_scores:
                        frame_scores[frame_idx] = {'os_values': [], 'of_values': []}
                    
                    frame_scores[frame_idx]['os_values'].append(os_amp)
                    frame_scores[frame_idx]['of_values'].append(of_amp)
                else:
                    # 只使用光应变
                    if frame_idx not in frame_scores:
                        frame_scores[frame_idx] = {'os_values': []}
                    
                    frame_scores[frame_idx]['os_values'].append(os_amp)
            
            # 对每个帧计算最终得分
            final_scores = {}
            if use_combined_score:
                # 对每个帧，取所有RoI中最大的os和of值
                all_max_os = [max(s['os_values']) for s in frame_scores.values()]
                all_max_of = [max(s['of_values']) for s in frame_scores.values()]
                
                max_os = max(all_max_os) if all_max_os else 1.0
                max_of = max(all_max_of) if all_max_of else 1.0
                
                for frame_idx, scores in frame_scores.items():
                    # 取该帧所有RoI中的最大值
                    frame_max_os = max(scores['os_values'])
                    frame_max_of = max(scores['of_values'])
                    
                    # 归一化
                    norm_os = frame_max_os / max_os if max_os > 0 else 0
                    norm_of = frame_max_of / max_of if max_of > 0 else 0
                    
                    # 加权组合
                    final_scores[frame_idx] = os_weight * norm_os + of_weight * norm_of
            else:
                # 只使用光应变，取最大值
                all_max_os = [max(s['os_values']) for s in frame_scores.values()]
                max_os = max(all_max_os) if all_max_os else 1.0
                
                for frame_idx, scores in frame_scores.items():
                    frame_max_os = max(scores['os_values'])
                    final_scores[frame_idx] = frame_max_os / max_os if max_os > 0 else 0
            
            # 选择得分最高的帧
            apex_idx = max(final_scores.items(), key=lambda x: x[1])[0]
            
            # 保存投票候选信息（用于可视化）
            voting_candidates = [(frame_idx, score) for frame_idx, score in final_scores.items()]
        
        # 保存可视化
        if save_visualization and output_dir:
            # 更新图表中的投票状态标记
            for roi_idx in range(n_rois):
                if 'ax' in roi_apex_candidates[roi_idx]:
                    ax = roi_apex_candidates[roi_idx]['ax']
                    info_text = roi_apex_candidates[roi_idx]['info_text']
                    
                    # 添加投票状态
                    final_status = roi_status[roi_idx]
                    if final_status == 'excluded':
                        info_text += '\n投票：未参与 ✗'
                    elif final_status == 'valid':
                        info_text += '\n投票：参与 ✓'
                    else:  # fallback and voting
                        info_text += '\n投票：参与（降级）'
                    
                    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                           fontsize=8, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                    
                    # 在"该RoI候选帧 == 最终顶点帧"且参与了投票的子图上，标注最终结果
                    cand = roi_apex_candidates[roi_idx]
                    if (cand['idx'] == apex_idx and final_status != 'excluded'):
                        smoothed_line = ax.lines[1]  # lines[0]=原始, lines[1]=平滑曲线
                        peak_y = smoothed_line.get_ydata()[apex_idx]
                        y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
                        x_range = n_frames

                        # 决定文字偏向左还是右（峰值靠右则标在左边，反之标在右边）
                        x_offset = -x_range * 0.18 if apex_idx > n_frames * 0.6 else x_range * 0.18
                        ha = 'right' if apex_idx > n_frames * 0.6 else 'left'

                        # 带框 + 引线，文字贴近峰值旁边
                        ax.annotate(
                            f'★ 最终顶点帧\n偏移第 {apex_idx} 帧',
                            xy=(apex_idx, peak_y),
                            xytext=(apex_idx + x_offset, peak_y + y_range * 0.08),
                            fontsize=9, fontweight='bold', color='crimson',
                            ha=ha, va='bottom',
                            arrowprops=dict(
                                arrowstyle='->', color='crimson', lw=1.8,
                                connectionstyle='arc3,rad=0.0'
                            ),
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff0f0',
                                      edgecolor='crimson', linewidth=1.5, alpha=0.92)
                        )
            
            # 不需要删除子图（正好4个RoI = 4个子图）
            
            plt.tight_layout()
            output_path = Path(output_dir) / f'{video_name}_apex_detection.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            # 保存投票统计
            vote_info_path = Path(output_dir) / f'{video_name}_apex_voting.txt'
            with open(vote_info_path, 'w') as f:
                f.write(f"=== Apex Detection Results ===\n")
                f.write(f"Video: {video_name}\n")
                f.write(f"Total Frames: {n_frames}\n")
                f.write(f"Lambda: {lambda_param}\n")
                f.write(f"Min Width: {max(5, int(lambda_param * n_frames))}\n")
                f.write(f"Voting Strategy: {voting_strategy}\n")
                if use_combined_score:
                    f.write(f"Scoring Method: Weighted Combination\n")
                    f.write(f"  - Optical Strain Weight: {os_weight}\n")
                    f.write(f"  - Optical Flow Weight: {of_weight}\n")
                else:
                    f.write(f"Scoring Method: Optical Strain Only\n")
                f.write(f"\n")
                
                f.write(f"RoI Apex Candidates:\n")
                for i, roi_name in enumerate(roi_names):
                    cand = roi_apex_candidates[i]
                    status = roi_status[i]
                    
                    if cand['idx'] < 0:
                        f.write(f"  {roi_name}: EXCLUDED (No local maximum)\n")
                    elif status == 'valid':
                        f.write(f"  {roi_name}: Frame {cand['idx']} [VALID - Voting]\n")
                    elif status == 'local_max':
                        f.write(f"  {roi_name}: Frame {cand['idx']} [LOCAL MAX - Voting]\n")
                    else:  # excluded
                        orig_status = cand['status']
                        if orig_status == 'local_max':
                            f.write(f"  {roi_name}: Frame {cand['idx']} [LOCAL MAX - EXCLUDED]\n")
                        else:
                            f.write(f"  {roi_name}: Frame {cand['idx']} [EXCLUDED]\n")
                
                f.write(f"\nVoting Results:\n")
                if 'voting_candidates' in locals() and len(voting_candidates) > 0:
                    f.write(f"  Total candidates: {len(voting_candidates)}\n")
                    if use_combined_score:
                        f.write(f"  Candidates (Frame: Combined Score):\n")
                    else:
                        f.write(f"  Candidates (Frame: OS Amplitude):\n")
                    for frame_idx, score in sorted(voting_candidates, key=lambda x: -x[1]):
                        f.write(f"    Frame {frame_idx}: {score:.4f}\n")
                    max_score = max(voting_candidates, key=lambda x: x[1])[1]
                    f.write(f"  Selected: Frame {apex_idx} (Max Score: {max_score:.4f})\n")
                else:
                    f.write(f"  No votes (all RoIs excluded or no candidates)\n")
                
                f.write(f"\nFinal Apex Frame: {apex_idx}\n")
                
                if voting_strategy == 'valid_only':
                    f.write(f"\nNote: Only RoIs with valid (width-satisfied) candidates participated.\n")
                    f.write(f"      {len(valid_roi_indices)} out of {n_rois} RoIs participated.\n")
                    if use_combined_score:
                        f.write(f"      Strategy: Weighted combination of OS and OF.\n")
                    else:
                        f.write(f"      Strategy: Select frame with maximum OS amplitude.\n")
                elif voting_strategy == 'local_max_only':
                    f.write(f"\nNote: No RoI had valid candidates. Used local max.\n")
                    f.write(f"      {len(local_max_roi_indices)} out of {n_rois} RoIs participated.\n")
                    if use_combined_score:
                        f.write(f"      Strategy: Weighted combination of OS and OF.\n")
                    else:
                        f.write(f"      Strategy: Select frame with maximum OS amplitude.\n")
                elif voting_strategy == 'no_votes':
                    f.write(f"\nNote: All RoIs excluded (no local maximum or insufficient candidates).\n")
                    f.write(f"      Using fallback: middle frame.\n")
            
            print(f"  Visualization saved to: {output_path}")
            print(f"  Voting info saved to: {vote_info_path}")
        
        return int(apex_idx)
    
    def detect_apex(self, frame_paths: List[str], image_size: Tuple[int, int] = (640, 480),
                   save_visualization: bool = False, output_dir: str = None,
                   video_name: str = "video", lambda_param: float = 0.4,
                   ground_truth_apex: Optional[int] = None) -> Optional[int]:
        """
        检测顶点帧
        
        Args:
            frame_paths: 视频帧路径列表（按顺序）
            image_size: 图像尺寸 (width, height)
            save_visualization: 是否保存可视化结果
            output_dir: 可视化结果保存目录
            video_name: 视频名称（用于文件命名）
            lambda_param: UPC宽度限制的超参数λ (默认0.1)
            ground_truth_apex: 真实的顶点帧索引（用于可视化对比，可选）
            
        Returns:
            apex_frame_idx: 顶点帧在列表中的索引，或None（检测失败）
        """
        if len(frame_paths) < 2:
            print("视频帧数不足2帧")
            return None
        
        # 读取第一帧并检测landmark
        first_frame = cv2.imread(frame_paths[0])
        if first_frame is None:
            print(f"无法读取第一帧: {frame_paths[0]}")
            return None
        
        # 调整图像大小（SMIC数据集需要裁剪人脸区域）
        landmarks = self.detect_landmarks(first_frame)
        if landmarks is None:
            print(f"第一帧未检测到人脸: {frame_paths[0]}")
            return None
        
        # 计算人脸边界框（带margin）
        margin_y = first_frame.shape[0] // 10
        margin_x = first_frame.shape[1] // 10
        
        face_x_min = max(landmarks[:, 0].min() - margin_x, 0)
        face_x_max = min(landmarks[:, 0].max() + margin_x, first_frame.shape[1])
        face_y_min = max(landmarks[:, 1].min() - margin_y, 0)
        face_y_max = min(landmarks[:, 1].max() + margin_y, first_frame.shape[0])
        
        # 裁剪人脸区域
        face_crop = first_frame[face_y_min:face_y_max, face_x_min:face_x_max]
        
        # 在裁剪后的区域重新检测landmark
        landmarks = self.detect_landmarks(face_crop)
        if landmarks is None:
            print("裁剪后未检测到人脸")
            return None
        
        # 定义RoI顶点
        limit_x = face_crop.shape[1]
        limit_y = face_crop.shape[0]
        
        # 眼部偏移
        eye_shift = 10
        # 眉毛偏移
        eyebrow_shift = 6
        # 嘴部偏移
        mouth_shift = 12
        
        # 构建RoI顶点字典
        roi_vertices = {}
        
        # 右眉
        p31 = self.get_landmark_with_offset(landmarks, 17, -eyebrow_shift, 0, limit_x, limit_y)
        p32 = self.get_landmark_with_offset(landmarks, 19, 0, -eyebrow_shift, limit_x, limit_y)
        p33 = self.get_landmark_with_offset(landmarks, 21, eyebrow_shift, 0, limit_x, limit_y)
        p34 = self.get_landmark_with_offset(landmarks, 37, 0, -eye_shift, limit_x, limit_y)
        roi_vertices['right_eyebrow'] = self.extract_roi(face_crop, [p31, p32, p33, p34])
        
        # 左眉
        p41 = self.get_landmark_with_offset(landmarks, 22, -eyebrow_shift, 0, limit_x, limit_y)
        p42 = self.get_landmark_with_offset(landmarks, 24, 0, -eyebrow_shift, limit_x, limit_y)
        p43 = self.get_landmark_with_offset(landmarks, 26, eyebrow_shift, 0, limit_x, limit_y)
        p44 = self.get_landmark_with_offset(landmarks, 43, 0, -eye_shift, limit_x, limit_y)
        roi_vertices['left_eyebrow'] = self.extract_roi(face_crop, [p41, p42, p43, p44])
        
        # 右嘴角
        p51 = self.get_landmark_with_offset(landmarks, 48, -mouth_shift, 0, limit_x, limit_y)
        p52 = self.get_landmark_with_offset(landmarks, 49, 0, -mouth_shift, limit_x, limit_y)
        p53 = self.get_landmark_with_offset(landmarks, 59, 0, mouth_shift, limit_x, limit_y)
        roi_vertices['right_mouth'] = self.extract_roi(face_crop, [p51, p52, p53])
        
        # 左嘴角
        p61 = self.get_landmark_with_offset(landmarks, 53, 0, -mouth_shift, limit_x, limit_y)
        p62 = self.get_landmark_with_offset(landmarks, 54, mouth_shift, 0, limit_x, limit_y)
        p63 = self.get_landmark_with_offset(landmarks, 55, 0, mouth_shift, limit_x, limit_y)
        roi_vertices['left_mouth'] = self.extract_roi(face_crop, [p61, p62, p63])
        
        # 鼻尖坐标
        nose_point = (landmarks[self.NOSE_TIP_INDEX][1], landmarks[self.NOSE_TIP_INDEX][0])
        
        # 裁剪所有帧（使用相同的边界框）
        cropped_frame_paths = []
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path)
            if frame is not None:
                cropped = frame[face_y_min:face_y_max, face_x_min:face_x_max]
                # 临时保存裁剪后的帧
                temp_path = f"./tmp/cropped_{Path(frame_path).name}"
                cv2.imwrite(temp_path, cropped)
                cropped_frame_paths.append(temp_path)
        
        # 计算光流/应变特征序列
        of_features, os_features = self.compute_optical_flow_sequence(
            cropped_frame_paths, face_crop, roi_vertices, nose_point
        )
        
        # 从光应变和光流特征中找apex（使用加权组合）
        apex_idx = self.find_apex_from_sequence(
            os_features=os_features,
            of_features=of_features,
            lambda_param=lambda_param,
            os_weight=0.6,  # 光应变权重
            of_weight=0.4,  # 光流权重
            save_visualization=save_visualization,
            output_dir=output_dir,
            video_name=video_name,
            allow_fallback_voting=True,
            ground_truth_apex=ground_truth_apex
        )
        
        return apex_idx
