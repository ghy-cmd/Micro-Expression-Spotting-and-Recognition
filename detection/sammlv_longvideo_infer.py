"""detection/sammlv_longvideo_infer.py

SAMM-LV 长视频密集滑窗推理（0.4s window, stride=window/2）。

输入：
- 训练好的 MultiScaleTemporalDetector
- 预处理好的特征目录 data/processed/sammlv_features（训练期用；评估期改为在线提取 face_features）
- 视频帧范围（first_frame/last_frame）可以从 sammlv_cropped_faces 中扫描得到

输出：
- 每个视频的 per-frame score 序列（窗口重叠区域做平均）

说明：
- 时间偏移 offsets 直接从模型的 model.scales（秒级）× fps 推导，不再硬编码。
- face_features：在线使用 FeatureExtractorWrapper.extract_from_file() 提取，
  与预处理阶段 sammlv_processor.py 完全一致（BGR→RGB + [-1,1] 归一化由内部完成）。
- optical_flow：在线从 data/processed/sammlv_cropped_faces/{video_name} 读取裁剪人脸图，
  使用 OpticalFlowExtractor(method='farneback')，第三通道为 strain（Sobel散度），
  与预处理阶段 sammlv_processor.py 完全一致，不落盘。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import cv2

from detection.spotting_eval import build_frame_score_timeline
from models.feature_extractor import FeatureExtractorWrapper
from scripts.utils.optical_flow import OpticalFlowExtractor


@dataclass
class VideoFrameRange:
    first_frame: int  # 1-based in filenames
    last_frame: int   # 1-based


def scan_video_frame_ranges_from_cropped(processed_root: str = "data/processed") -> Dict[str, VideoFrameRange]:
    """从 data/processed/sammlv_cropped_faces 扫描每个 video 的帧号范围。"""
    root = Path(processed_root) / "sammlv_cropped_faces"
    out: Dict[str, VideoFrameRange] = {}

    if not root.exists():
        raise FileNotFoundError(f"cropped faces dir not found: {root}")

    for video_dir in root.iterdir():
        if not video_dir.is_dir():
            continue
        video_name = video_dir.name
        frame_ids = []
        for p in video_dir.glob(f"{video_name}_*.jpg"):
            try:
                frame_ids.append(int(p.stem.split("_")[-1]))
            except Exception:
                continue
        if frame_ids:
            out[video_name] = VideoFrameRange(first_frame=min(frame_ids), last_frame=max(frame_ids))

    return out


def _build_frame_index(cropped_dir: Path, video_name: str) -> Dict[int, Path]:
    """扫描视频目录一次，建立 {frame_idx -> Path} 映射（兼容 SAMM-LV / CASME3-LV 格式）。

    - SAMM-LV:   {video_name}_{frame:04d}.jpg  （如 006_1_0001.jpg）
    - CASME3-LV: {frame_idx}.jpg               （如 19.jpg，纯数字无前导零）

    每个视频只调用一次，后续用 _resolve_frame_path 做 O(1) 查找。
    """
    index: Dict[int, Path] = {}
    if not cropped_dir.exists():
        return index
    for p in cropped_dir.glob("*.jpg"):
        try:
            stem = p.stem
            idx = (
                int(stem[len(video_name) + 1:])
                if stem.startswith(video_name + "_")
                else int(stem)
            )
            index[idx] = p
        except ValueError:
            continue
    return index


def _resolve_frame_path(
    frame_index: Dict[int, Path],
    frame_1b: int,
    cropped_dir: Path,
) -> Path:
    """从预缓存的 frame_index 中查找帧路径。

    - 精确命中：O(1) 字典查找
    - 漏帧 fallback：min 遍历已有索引 key（比每次 glob 快得多）

    Args:
        frame_index: _build_frame_index 返回的 {frame_idx -> Path}
        frame_1b:    目标帧号（1-based）
        cropped_dir: 仅用于目录为空时返回占位路径供调用方报错
    """
    # 精确命中
    p = frame_index.get(frame_1b)
    if p is not None:
        return p

    # 漏帧 fallback：在已有索引 key 中找最近帧
    if frame_index:
        closest_idx = min(frame_index.keys(), key=lambda k: abs(k - frame_1b))
        return frame_index[closest_idx]

    # 目录为空：返回占位路径，让调用方报错
    return cropped_dir / f"{frame_1b}.jpg"


# 全局复用一个 OpticalFlowExtractor 实例（无状态，可复用）
_flow_extractor = OpticalFlowExtractor(method='farneback')


def _compute_face_features_online(
    feature_extractor,
    frame_index: Dict[int, Path],
    video_dir: Path,
    reference_frame_1b: int,
    face_offsets_frames: List[int],
) -> torch.Tensor:
    """在线提取多时间点人脸特征。

    使用 FeatureExtractorWrapper.extract_from_file() 与预处理阶段保持完全一致：
    - 内部完成 BGR→RGB 转换 + [-1, 1] 归一化

    Args:
        frame_index:         预缓存的 {frame_idx -> Path}，由 _build_frame_index 建立
        face_offsets_frames: 帧级偏移列表，第一个元素必须是 0（参考帧本身），
                             其余按 scales_sec × fps 排列，例如 [0, 5, 20, 40, 80]。
    Returns:
        (len(face_offsets_frames), C, H, W)
    """
    feats = []
    for off in face_offsets_frames:
        frame_1b = reference_frame_1b - off
        img_path = str(_resolve_frame_path(frame_index, frame_1b, video_dir))
        # extract_from_file 与预处理完全一致：BGR→RGB + [-1,1] 归一化均在内部完成
        _, feat = feature_extractor.extract_from_file(img_path)  # feat: (C, H, W)
        feats.append(feat)
    return torch.stack(feats, dim=0)


def _compute_optical_flows_online(
    frame_index: Dict[int, Path],
    video_dir: Path,
    reference_frame_1b: int,
    flow_offsets_frames: List[int],
) -> torch.Tensor:
    """在线计算多尺度光流（prev → reference），与预处理保持完全一致。

    使用 OpticalFlowExtractor(method='farneback')，第三通道为 strain（Sobel散度），
    与 sammlv_processor.py 中 extract_and_save(..., third_channel='strain') 完全一致。

    Args:
        frame_index:         预缓存的 {frame_idx -> Path}，由 _build_frame_index 建立
        flow_offsets_frames: 帧级偏移列表（与 scales_sec × fps 一致），例如 [5, 20, 40, 80]。
    Returns:
        (len(flow_offsets_frames), 3, H, W)  —— float32，通道为 [u, v, strain]
    """
    ref_path = str(_resolve_frame_path(frame_index, reference_frame_1b, video_dir))
    flows = []
    for off in flow_offsets_frames:
        prev_frame_1b = reference_frame_1b - off
        prev_path = str(_resolve_frame_path(frame_index, prev_frame_1b, video_dir))
        # 与预处理完全一致：Farneback 算法，第三通道 strain（散度）
        flow_u, flow_v = _flow_extractor.compute_optical_flow(prev_path, ref_path)
        channel3 = _flow_extractor.compute_strain(flow_u, flow_v)
        flow_3ch = np.stack([flow_u, flow_v, channel3], axis=0).astype(np.float32)  # (3, H, W)
        flows.append(torch.from_numpy(flow_3ch))
    return torch.stack(flows, dim=0)


def infer_video_sliding_window_scores(
    model: torch.nn.Module,
    subject: str,
    video_name: str,
    frame_range: VideoFrameRange,
    processed_root: str = "data/processed",
    fps: int = 200,
    window_sec: float = 0.4,
    stride_sec: float = 0.2,
    batch_size: int = 12,
    device: str = "cuda",
    face_model_path: str = "weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl",
    cropped_subdir: str = "sammlv_cropped_faces",
    feature_extractor = None,  # 可选：复用已加载的 feature extractor，避免重复加载
    return_cls: bool = True,   # 是否同时返回识别分支的逐帧概率
) -> Tuple[np.ndarray, np.ndarray]:
    """对单个长视频做滑窗推理并聚合成帧级 score 和 cls 概率。

    时间偏移直接从 model.scales（秒级 List[float]）× fps 推导，无需硬编码。

    初始化时用 _build_frame_index 扫描一次裁剪帧目录，后续所有帧路径查找均为 O(1)，
    无重复 glob，兼容 SAMM-LV / CASME3-LV 两种帧文件名格式。

    Args:
        cropped_subdir: 裁剪帧的子目录名（相对于 processed_root）。
            SAMM-LV:   "sammlv_cropped_faces"（默认）
                帧文件名格式：{video_name}_{frame:04d}.jpg
            CASME3-LV: "casme3lv_cropped_faces"
                帧文件名格式：{frame_idx}.jpg（纯数字，来自 color 目录）
        return_cls: 是否同时聚合识别分支输出（cls_probs 帧级平均 softmax 概率）。

    Returns:
        (per_frame_det_score, per_frame_cls_probs)
          per_frame_det_score : np.ndarray shape=(N,)       检测置信度
          per_frame_cls_probs : np.ndarray shape=(N, C)     识别分支 softmax 概率；
                                                             若 use_dual_task=False 则全零
    """
    processed_root_p = Path(processed_root)
    cropped_root = processed_root_p / cropped_subdir
    video_dir = cropped_root / video_name

    # ---- 预缓存帧目录索引（每个视频只扫描一次）----
    frame_index = _build_frame_index(video_dir, video_name)

    # ---- 从模型推导时间偏移 ----
    scales_sec: List[float] = getattr(model, 'scales', [0.025, 0.1, 0.2, 0.4])
    # 光流偏移：各尺度 × fps（整数帧数），最小保底为 1（避免低帧率下偏移退化为 0 帧）
    # 训练用 200fps，推理时用实际 fps（如 30fps），0.025s×30=0.75→int=0 会导致同帧光流全零
    flow_offsets_frames: List[int] = [max(1, int(s * fps)) for s in scales_sec]
    # 人脸特征偏移：参考帧（偏移=0）+ 各尺度偏移
    face_offsets_frames: List[int] = [0] + flow_offsets_frames
    num_scales = len(scales_sec)

    # 在线人脸特征提取器（复用或新建）
    if feature_extractor is None:
        feature_extractor = FeatureExtractorWrapper(face_model_path, device=device)

    window = int(window_sec * fps)
    stride = int(stride_sec * fps)

    first_1b, last_1b = frame_range.first_frame, frame_range.last_frame

    # 每个窗口的 reference frame 定义为窗口结束帧 end_frame
    window_scores: List[Tuple[int, int, float]] = []
    window_cls: List[Tuple[int, int, np.ndarray]] = []  # [(start_0b, end_0b, cls_vec)]
    end_frames = list(range(first_1b + window, last_1b + 1, stride))
    n_frames = last_1b - first_1b + 1
    if not end_frames:
        return (np.zeros(n_frames, dtype=np.float32),
                np.zeros((n_frames, 1), dtype=np.float32))

    model.eval()
    model.to(device)

    for i in range(0, len(end_frames), batch_size):
        batch_end = end_frames[i : i + batch_size]

        face_batch: List[torch.Tensor] = []
        flow_batch: List[torch.Tensor] = []

        for end_1b in batch_end:
            face = _compute_face_features_online(
                feature_extractor, frame_index, video_dir, end_1b, face_offsets_frames
            )
            flow = _compute_optical_flows_online(
                frame_index, video_dir, end_1b, flow_offsets_frames
            )
            face_batch.append(face)
            flow_batch.append(flow)

        face_batch_t = torch.stack(face_batch, dim=0)  # (B, num_scales+1, C, H, W)
        flow_batch_t = torch.stack(flow_batch, dim=0)  # (B, num_scales, 3, H, W)

        # 组装为 MultiScaleTemporalDetector 的多尺度输入
        reference = face_batch_t[:, 0:1]                # (B, 1, C, H, W)
        past      = face_batch_t[:, 1:]                 # (B, num_scales, C, H, W)
        multiscale_face = [
            torch.cat([past[:, j:j+1], reference], dim=1).to(device)
            for j in range(num_scales)
        ]
        multiscale_flow = [flow_batch_t[:, j].to(device) for j in range(num_scales)]

        with torch.no_grad():
            det_scores, cls_logits, _ = model(multiscale_face, multiscale_flow)
            # 检测头用 SmoothL1Loss 直接回归 micro_probability（已在 [0,1]），
            # 无需 sigmoid（训练时无激活函数，输出即为概率值）
            det_np  = det_scores.detach().float().cpu().numpy()         # (B,)
            # 识别分支：softmax 转概率；cls_logits 为 None 时（单任务）全零
            if cls_logits is not None and return_cls:
                cls_np = torch.softmax(cls_logits, dim=-1).detach().float().cpu().numpy()  # (B, C)
            else:
                cls_np = np.zeros((len(batch_end), 1), dtype=np.float32)

        for b_idx, end_1b in enumerate(batch_end):
            start_1b = end_1b - window
            window_scores.append((start_1b - 1, end_1b - 1, float(det_np[b_idx])))
            window_cls.append((start_1b - 1, end_1b - 1, cls_np[b_idx]))

    per_frame_det = build_frame_score_timeline(
        frame_range=(first_1b - 1, last_1b - 1),
        window_scores=window_scores,
    )

    # 识别分支：与检测分支相同方式聚合（重叠区域取平均）
    num_cls = window_cls[0][2].shape[0] if window_cls else 1
    cls_sum = np.zeros((n_frames, num_cls), dtype=np.float32)
    cls_cnt = np.zeros(n_frames, dtype=np.float32)
    for s0b, e0b, cvec in window_cls:
        s = max(s0b, first_1b - 1)
        e = min(e0b, last_1b - 1)
        if e < s:
            continue
        si, ei = s - (first_1b - 1), e - (first_1b - 1)
        cls_sum[si:ei + 1] += cvec
        cls_cnt[si:ei + 1] += 1.0
    mask = cls_cnt > 0
    cls_sum[mask] /= cls_cnt[mask, None]

    return per_frame_det, cls_sum
