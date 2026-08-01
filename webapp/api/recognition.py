"""
webapp/api/recognition.py

功能一：短片段微表情识别 API 蓝图

接口：
  POST /api/recognition/infer
    - 上传短视频，返回情绪识别结果（同步执行）
  GET  /api/recognition/checkpoints
    - 获取所有可用识别模型列表
"""
from __future__ import annotations

import os
import sys
import time
import uuid
import traceback
from pathlib import Path
from typing import Optional

from flask import Blueprint, request, jsonify

# ── 项目根目录 ─────────────────────────────────────────────────
_WEBAPP_DIR   = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _WEBAPP_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from webapp.config import (
    UPLOAD_DIR,
    DEFAULT_RECOGNITION_CKPT,
    DEFAULT_RECOGNITION_CFG,
    scan_recognition_checkpoints,
)
from webapp.core.preprocessor import (
    extract_frames,
    crop_faces_sequence,
    detect_apex,
    extract_face_features,
    extract_optical_flow,
    frame_to_base64,
)
from webapp.core.recognizer import get_recognizer

recognition_bp = Blueprint("recognition", __name__)

# 允许的视频扩展名
ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}


@recognition_bp.route("/checkpoints", methods=["GET"])
def list_checkpoints():
    """列出所有可用的识别模型 checkpoint。"""
    ckpts = scan_recognition_checkpoints()
    return jsonify({"checkpoints": ckpts})


@recognition_bp.route("/infer", methods=["POST"])
def infer():
    """
    短片段微表情识别。

    Form fields:
      - video:       上传视频文件
      - ckpt_path:   模型权重路径（可选，默认使用 DEFAULT_RECOGNITION_CKPT）
      - config_path: 模型配置路径（可选）
      - device:      推理设备，"cpu" 或 "cuda"（默认 cpu）

    Returns JSON:
      {
        task_id, emotion, emotion_cn, confidence,
        probabilities, onset_frame_idx, apex_frame_idx, total_frames,
        onset_img_b64, apex_img_b64, flow_img_b64,
        processing_time, error
      }
    """
    t0 = time.time()
    task_id = str(uuid.uuid4())[:8]

    # ── 解析参数 ───────────────────────────────────────────────
    ckpt_path   = request.form.get("ckpt_path",   DEFAULT_RECOGNITION_CKPT)
    config_path = request.form.get("config_path", DEFAULT_RECOGNITION_CFG)
    device      = request.form.get("device",      "cpu")

    # ── 检查视频文件 ───────────────────────────────────────────
    if "video" not in request.files:
        return jsonify({"error": "未上传视频文件（字段名应为 'video'）"}), 400

    vid_file = request.files["video"]
    if not vid_file.filename:
        return jsonify({"error": "文件名为空"}), 400

    ext = Path(vid_file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return jsonify({"error": f"不支持的视频格式: {ext}"}), 400

    # ── 创建任务目录 ───────────────────────────────────────────
    task_dir = UPLOAD_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    video_path = str(task_dir / f"input{ext}")
    vid_file.save(video_path)

    frames_dir  = str(task_dir / "frames")
    cropped_dir = str(task_dir / "cropped")

    try:
        # ── Step 1: 解帧 ──────────────────────────────────────
        _ts = time.time()
        frame_paths, fps = extract_frames(
            video_path=video_path,
            output_dir=frames_dir,
            max_frames=500,  # 识别功能限制最多 500 帧，避免内存溢出
        )
        total_frames = len(frame_paths)
        _t_decode = (time.time() - _ts) * 1000
        if total_frames == 0:
            return jsonify({"error": "视频无法解帧，请检查视频文件"}), 400

        # ── Step 2: 人脸裁剪 ─────────────────────────────────
        _ts = time.time()
        cropped_paths = crop_faces_sequence(
            frame_paths=frame_paths,
            output_dir=cropped_dir,
        )
        _t_crop = (time.time() - _ts) * 1000

        # ── Step 3: 顶点帧检测 ───────────────────────────────
        # 传入原始帧（raw frame_paths），与 SMIC/SAMM/CASME2 预处理完全一致：
        #   ApexDetector 内部完成人脸裁剪 → farneback 光流 → UPC(λ=0.4)
        # 注意：不能传入 cropped_paths（已裁剪帧），否则内部二次裁剪导致 ROI 失效、光流全零
        _ts = time.time()
        video_stem = Path(video_path).stem
        onset_idx, apex_idx, apex_viz_b64 = detect_apex(
            raw_frame_paths=frame_paths,      # ← 原始未裁剪帧
            cropped_paths=cropped_paths,      # ← 用于 onset/apex 帧图像展示
            work_dir=str(task_dir),
            video_name=video_stem,
        )
        _t_apex = (time.time() - _ts) * 1000

        onset_path = cropped_paths[onset_idx]
        apex_path  = cropped_paths[apex_idx]

        # ── Step 4: 特征提取 ─────────────────────────────────
        _ts = time.time()
        face_features = extract_face_features(
            onset_path=onset_path,
            apex_path=apex_path,
            device=device,
        )
        _t_hrnet = (time.time() - _ts) * 1000

        # ── Step 5: 光流提取 ─────────────────────────────────
        _ts = time.time()
        optical_flow_np, flow_vis_b64 = extract_optical_flow(
            onset_path=onset_path,
            apex_path=apex_path,
        )
        _t_flow = (time.time() - _ts) * 1000

        # ── Step 6: 模型推理 ─────────────────────────────────
        _ts = time.time()
        recognizer = get_recognizer(
            ckpt_path=ckpt_path,
            config_path=config_path,
            device=device,
        )
        result = recognizer.infer(face_features, optical_flow_np)
        _t_model = (time.time() - _ts) * 1000

        # ── 构建响应 ──────────────────────────────────────────
        elapsed = round(time.time() - t0, 2)
        _t_total = elapsed * 1000
        _t_web   = _t_total - _t_decode - _t_crop - _t_apex - _t_hrnet - _t_flow - _t_model
        print(
            f"[TIMING][功能一] task={task_id} frames={total_frames}\n"
            f"  解帧:           {_t_decode:7.1f} ms\n"
            f"  人脸裁剪:       {_t_crop:7.1f} ms\n"
            f"  顶点帧检测:     {_t_apex:7.1f} ms\n"
            f"  HRNet特征提取:  {_t_hrnet:7.1f} ms\n"
            f"  光流提取:       {_t_flow:7.1f} ms\n"
            f"  PGCAN推理:      {_t_model:7.1f} ms\n"
            f"  Web通信(残差):  {_t_web:7.1f} ms\n"
            f"  端到端总计:     {_t_total:7.1f} ms"
        )
        return jsonify({
            "task_id":        task_id,
            "emotion":        result["emotion_en"],
            "emotion_cn":     result["emotion_cn"],
            "confidence":     result["confidence"],
            "color":          result["color"],
            "probabilities":  result["probabilities"],
            "onset_frame_idx": onset_idx,
            "apex_frame_idx":  apex_idx,
            "total_frames":    total_frames,
            "fps":             fps,
            "onset_img_b64":   frame_to_base64(onset_path),
            "apex_img_b64":    frame_to_base64(apex_path),
            "flow_img_b64":    flow_vis_b64,
            "apex_viz_b64":    apex_viz_b64,   # 顶点帧检测过程可视化（4-RoI 光应变曲线）
            "processing_time": elapsed,
            "error":           None,
        })

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[Recognition API] 错误:\n{tb}")
        return jsonify({"error": str(e), "traceback": tb}), 500
