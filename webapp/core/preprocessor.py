"""
webapp/core/preprocessor.py

统一预处理模块，供功能一（短片段识别）和功能二（长视频检测）共用。

功能：
  1. extract_frames()          - 视频解帧
  2. crop_faces_sequence()     - 短片段人脸裁剪（单次检测，全帧复用变换矩阵）
  3. crop_faces_long_video()   - 长视频人脸裁剪（每 N 帧重新检测）
  4. detect_apex()             - 顶点帧检测（与 SMIC/SAMM/CASME2 预处理完全一致）
                                  · optical_flow_method='tvl1'（TV-L1 精确算法）
                                  · lambda_param=0.4（UPC 宽度约束）
                                  · save_visualization=True（输出检测过程图）
                                  · 失败时退回中间帧（num_frames // 2）
  5. extract_face_features()   - HRNet 人脸特征提取（FeatureExtractorWrapper）
  6. extract_optical_flow()    - 光流提取（Farneback，[u, v, strain]）
  7. frame_to_base64()         - 图像帧 → Base64 字符串（用于前端展示）

依赖：
  - scripts/utils/face_cropper.py   (FaceCropper)
  - scripts/utils/apex_detector.py  (ApexDetector)
  - scripts/utils/optical_flow.py   (OpticalFlowExtractor)
  - models/feature_extractor.py     (FeatureExtractorWrapper)
"""
from __future__ import annotations

import base64
import sys
import os
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch

# ── 项目根目录 ─────────────────────────────────────────────────
_WEBAPP_DIR   = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _WEBAPP_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.utils.face_cropper import FaceCropper
from scripts.utils.apex_detector import ApexDetector
from scripts.utils.optical_flow import OpticalFlowExtractor
from models.feature_extractor import FeatureExtractorWrapper

from webapp.config import DLIB_PREDICTOR_PATH, FEATURE_EXTRACTOR_WEIGHT


# ──────────────────────────────────────────────────────────────────────────────
# 全局懒加载单例（避免重复初始化 dlib / HRNet）
# ──────────────────────────────────────────────────────────────────────────────

_face_cropper:       Optional[FaceCropper]             = None
_apex_detector:      Optional[ApexDetector]            = None
_flow_extractor:     Optional[OpticalFlowExtractor]    = None
_feature_extractor:  Optional[FeatureExtractorWrapper] = None


def get_face_cropper() -> FaceCropper:
    global _face_cropper
    if _face_cropper is None:
        _face_cropper = FaceCropper(
            predictor_path=DLIB_PREDICTOR_PATH,
            output_size=256,
            align_corners=True,
        )
    return _face_cropper


def get_apex_detector() -> ApexDetector:
    global _apex_detector
    if _apex_detector is None:
        # 使用 Farneback 快速算法（速度更快，适合 webapp 实时推理）
        _apex_detector = ApexDetector(
            predictor_path=DLIB_PREDICTOR_PATH,
            optical_flow_method="farneback",
        )
    return _apex_detector


def get_flow_extractor() -> OpticalFlowExtractor:
    global _flow_extractor
    if _flow_extractor is None:
        # 与 CASME2 / SAMM 预处理保持一致：使用 TV-L1 精确算法
        _flow_extractor = OpticalFlowExtractor(method="tvl1")
    return _flow_extractor


def get_feature_extractor(device: str = "cpu") -> FeatureExtractorWrapper:
    global _feature_extractor
    if _feature_extractor is None:
        _feature_extractor = FeatureExtractorWrapper(
            model_path=FEATURE_EXTRACTOR_WEIGHT,
            device=device,
        )
    return _feature_extractor


# ──────────────────────────────────────────────────────────────────────────────
# 1. 视频解帧
# ──────────────────────────────────────────────────────────────────────────────

def extract_frames(
    video_path: str,
    output_dir: str,
    max_frames: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[str], float]:
    """
    从视频中提取所有帧，保存为 JPG 文件。

    Args:
        video_path:  输入视频路径
        output_dir:  帧输出目录
        max_frames:  最多提取帧数（None 表示全部）
        progress_cb: 进度回调 (progress_0_1, message)

    Returns:
        (frame_paths, fps)
        frame_paths: 按顺序排列的帧文件路径列表（1-based 命名：frame_0001.jpg）
        fps:         视频帧率
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total = min(total, max_frames)

    frame_paths: List[str] = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames is not None and idx >= max_frames:
            break

        save_path = str(out_dir / f"frame_{idx + 1:04d}.jpg")
        cv2.imwrite(save_path, frame)
        frame_paths.append(save_path)
        idx += 1

        if progress_cb and idx % 100 == 0:
            progress_cb(idx / max(total, 1), f"解帧 {idx}/{total}")

    cap.release()
    return frame_paths, float(fps)


# ──────────────────────────────────────────────────────────────────────────────
# 2. 短片段人脸裁剪（单次检测参数，全帧复用）
# ──────────────────────────────────────────────────────────────────────────────

def crop_faces_sequence(
    frame_paths: List[str],
    output_dir: str,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[str]:
    """
    对短片段视频进行人脸裁剪。

    策略：用第一帧检测人脸，计算变换矩阵；对所有帧应用同一变换矩阵。
    与 casme2_processor / samm_processor 预处理方式保持一致。
    """
    if not frame_paths:
        return []

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cropper = get_face_cropper()

    # 用第一帧检测人脸参数
    scale, cw, ch = cropper.detect_face_params(frame_paths[0])
    if scale > 0:
        matrix = cropper.get_transform_matrix(scale, cw, ch)
        no_face = False
    else:
        no_face = True  # 退回 resize

    cropped_paths: List[str] = []
    n = len(frame_paths)
    for i, fp in enumerate(frame_paths):
        save_path = str(out_dir / Path(fp).name)
        img = cv2.imread(fp)
        if img is None:
            img = np.zeros((256, 256, 3), dtype=np.uint8)

        if no_face:
            cropped = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        else:
            cropped = cropper.crop_face(fp, matrix)

        cv2.imwrite(save_path, cropped)
        cropped_paths.append(save_path)

        if progress_cb and (i + 1) % 20 == 0:
            progress_cb((i + 1) / n, f"裁剪人脸 {i+1}/{n}")

    return cropped_paths


# ──────────────────────────────────────────────────────────────────────────────
# 3. 长视频人脸裁剪（每 N 帧重新检测，适应头部运动）
# ──────────────────────────────────────────────────────────────────────────────

def crop_faces_long_video(
    frame_paths: List[str],
    output_dir: str,
    fps: float = 25.0,
    redetect_interval_sec: float = 0.5,   # 保留参数签名兼容性，已不使用
    video_name: str = "video",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[str]:
    """
    对长视频进行人脸裁剪。

    策略：仅用第一帧检测人脸，后续所有帧沿用同一变换矩阵。
          （适用于实验室采集的固定头部场景；第一帧无法检测时退回 resize）
    输出文件名格式：{video_name}_{idx:04d}.jpg
    """
    if not frame_paths:
        return []

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cropper = get_face_cropper()

    # ── 仅检测首帧，获取变换矩阵 ──────────────────────────────
    current_matrix: Optional[np.ndarray] = None
    no_face_fallback = False
    try:
        scale, cw, ch = cropper.detect_face_params(frame_paths[0])
        if scale > 0:
            current_matrix = cropper.get_transform_matrix(scale, cw, ch)
        else:
            no_face_fallback = True
    except Exception:
        no_face_fallback = True

    cropped_paths: List[str] = []
    n = len(frame_paths)

    for i, fp in enumerate(frame_paths):
        # 帧序号 1-based（与 sammlv_cropped_faces 命名约定一致）
        frame_1b = i + 1
        save_name = f"{video_name}_{frame_1b:04d}.jpg"
        save_path = str(out_dir / save_name)

        img = cv2.imread(fp)
        if img is None:
            img = np.zeros((256, 256, 3), dtype=np.uint8)

        if no_face_fallback or current_matrix is None:
            cropped = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        else:
            cropped = cv2.warpPerspective(
                img, current_matrix,
                dsize=(256, 256),
                flags=cv2.INTER_LINEAR,
                borderValue=0,
            )

        cv2.imwrite(save_path, cropped)
        cropped_paths.append(save_path)

        if progress_cb and (i + 1) % 50 == 0:
            progress_cb((i + 1) / n, f"裁剪人脸 {i+1}/{n}")

    return cropped_paths


# ──────────────────────────────────────────────────────────────────────────────
# 4. 顶点帧检测
# ──────────────────────────────────────────────────────────────────────────────

def detect_apex(
    raw_frame_paths: List[str],
    cropped_paths: List[str],
    work_dir: str,
    video_name: str = "video",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[int, int, Optional[str]]:
    """
    对短片段帧序列检测顶点帧（apex frame）。

    与 SMIC / SAMM / CASME2 预处理完全一致：
      · 传入「原始未裁剪帧」raw_frame_paths → ApexDetector 内部自行裁剪人脸区域
        （SMIC processor 同样传入原始帧；若传入已裁剪帧，内部会二次裁剪导致 ROI 失效）
      · optical_flow_method = 'farneback'（Farneback 快速算法）
      · lambda_param = 0.4（UPC 宽度约束超参数）
      · save_visualization = True（保存 4-RoI 光应变曲线图）
      · 失败时退回中间帧（len // 2），与 smic_hs_processor 一致

    ApexDetector 内部逻辑：
      1. 在 raw_frame_paths[0] 检测 68 点 landmark
      2. 裁剪人脸 bbox → 存入 ./tmp/cropped_*（相对于当前 cwd）
      3. 在裁剪帧上计算 4-RoI Farneback 光流/光应变
      4. UPC 峰值检测 → 返回 apex_idx（相对于输入帧列表）

    Args:
        raw_frame_paths:  原始解帧路径（未人脸裁剪）→ 传给 ApexDetector
        cropped_paths:    人脸裁剪后帧路径（用于最终 onset/apex 帧图像展示）
        work_dir:         任务工作目录；./tmp/ 和 apex_viz/ 均在此创建
        video_name:       视频名称（用于可视化文件命名）
        progress_cb:      进度回调 (progress_0_1, message)

    Returns:
        (onset_idx, apex_idx, apex_viz_b64)
          onset_idx:    0（始终为第一帧）
          apex_idx:     0-based 索引（与 raw_frame_paths / cropped_paths 长度对齐）
          apex_viz_b64: 4-RoI 光应变曲线可视化 Base64（失败时为 None）
    """
    n = len(raw_frame_paths)
    if n < 2:
        return 0, 0, None

    # 可视化输出目录
    viz_dir = Path(work_dir) / "apex_viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # ApexDetector 内部硬编码写临时帧到 "./tmp/cropped_*"
    # 必须预先在 work_dir 下创建 tmp 目录，否则 cv2.imwrite 静默失败 → 光流全 0
    tmp_dir = Path(work_dir) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 切换 cwd 到 work_dir，使 "./tmp" 落在任务目录内，不污染项目根
    _orig_cwd = os.getcwd()
    os.chdir(str(work_dir))

    apex_viz_b64: Optional[str] = None

    try:
        apex_det = get_apex_detector()   # Farneback 模式
        if progress_cb:
            progress_cb(0.1, "检测顶点帧（Farneback 光流 + UPC 峰值）...")

        # 与 smic_hs_processor.detect_apex_frames() 完全对齐
        apex_idx = apex_det.detect_apex(
            frame_paths=raw_frame_paths,   # ← 原始帧，让内部裁剪！
            save_visualization=True,
            output_dir=str(viz_dir),
            video_name=video_name,
            lambda_param=0.4,
        )

        # 与 smic_hs_processor 失败处理一致：None → 中间帧
        if apex_idx is None:
            print(f"[ApexDetector] {video_name}: 检测失败，使用中间帧")
            apex_idx = n // 2

        apex_idx = max(0, min(apex_idx, n - 1))

        if progress_cb:
            progress_cb(0.9, f"顶点帧: 第 {apex_idx + 1} 帧")

        # 读取可视化图
        viz_png = viz_dir / f"{video_name}_apex_detection.png"
        if viz_png.exists():
            img = cv2.imread(str(viz_png))
            if img is not None:
                apex_viz_b64 = _bgr_to_base64(img)

        return 0, apex_idx, apex_viz_b64

    except Exception as e:
        print(f"[ApexDetector] {video_name} 检测异常: {e}，回退使用中间帧")
        return 0, n // 2, None
    finally:
        os.chdir(_orig_cwd)


# ──────────────────────────────────────────────────────────────────────────────
# 5. HRNet 人脸特征提取
# ──────────────────────────────────────────────────────────────────────────────

def extract_face_features(
    onset_path: str,
    apex_path: str,
    device: str = "cpu",
) -> torch.Tensor:
    """
    提取 onset 和 apex 帧的 HRNet 特征图，返回 (2, 256, 64, 64)。

    与预处理流水线保持一致：
      - BGR→RGB 转换在 FeatureExtractorWrapper.extract_from_file() 内部完成
      - [-1, 1] 归一化在内部完成
    """
    extractor = get_feature_extractor(device)
    _, onset_feat = extractor.extract_from_file(onset_path)   # (256, 64, 64)
    _, apex_feat  = extractor.extract_from_file(apex_path)    # (256, 64, 64)
    face_features = torch.stack([onset_feat, apex_feat], dim=0)  # (2, 256, 64, 64)
    return face_features


# ──────────────────────────────────────────────────────────────────────────────
# 6. 光流提取
# ──────────────────────────────────────────────────────────────────────────────

def extract_optical_flow(
    onset_path: str,
    apex_path: str,
) -> Tuple[np.ndarray, str]:
    """
    计算 onset→apex 的光流，返回 (3, H, W) 原始数组和可视化 Base64。

    与 CASME2 / SAMM 预处理完全一致（`extract_and_save` 的行为）：
      - method = 'tvl1'（TV-L1 精确算法，非 farneback）
      - 第三通道 = strain（Sobel 散度 du/dx + dv/dy）
      - 可视化 = normalize_flow_channel()（99百分位裁剪 + [0,255] 线性归一化）
                 3 通道伪彩色图 [u_norm, v_norm, strain_norm]，而非 HSV 颜色轮

    HSV visualize_flow() 方向编码视觉上有色块、无结构感；
    CASME2 的归一化 3 通道图能直观反映面部运动强度分布。
    """
    extractor = get_flow_extractor()   # TV-L1 模式
    flow_u, flow_v = extractor.compute_optical_flow(onset_path, apex_path)
    strain        = extractor.compute_strain(flow_u, flow_v)
    optical_flow_np = np.stack([flow_u, flow_v, strain], axis=0).astype(np.float32)

    # ── 可视化：与 casme2_processor.extract_features() 中 extract_and_save 完全一致 ──
    # normalize_flow_channel: 99 百分位裁剪 → [0, 255] 线性归一化 → uint8
    u_norm      = extractor.normalize_flow_channel(flow_u)
    v_norm      = extractor.normalize_flow_channel(flow_v)
    strain_norm = extractor.normalize_flow_channel(strain)

    # (H, W, 3) BGR 伪彩色图：B=u_norm, G=v_norm, R=strain_norm
    flow_vis_bgr = np.stack([u_norm, v_norm, strain_norm], axis=-1)
    flow_vis_b64 = _bgr_to_base64(flow_vis_bgr)

    return optical_flow_np, flow_vis_b64


# ──────────────────────────────────────────────────────────────────────────────
# 7. 工具函数
# ──────────────────────────────────────────────────────────────────────────────

def frame_to_base64(image_path: str) -> str:
    """读取图像文件，转换为 Base64 字符串（data:image/jpeg;base64,...）。"""
    img = cv2.imread(str(image_path))
    if img is None:
        return ""
    return _bgr_to_base64(img)


def _bgr_to_base64(bgr_img: np.ndarray) -> str:
    """BGR ndarray → data:image/jpeg;base64,... 字符串。"""
    _, buf = cv2.imencode(".jpg", bgr_img)
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"
