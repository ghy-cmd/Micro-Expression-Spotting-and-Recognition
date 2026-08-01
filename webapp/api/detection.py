"""
webapp/api/detection.py

功能二：长视频微表情检测 API 蓝图（异步任务）

接口：
  POST /api/detection/submit
    - 提交长视频，创建后台任务，立即返回 task_id
  GET  /api/detection/status/<task_id>
    - 轮询任务进度
  GET  /api/detection/result/<task_id>
    - 获取完整检测结果
  GET  /api/detection/checkpoints
    - 获取所有可用检测模型列表
"""
from __future__ import annotations

import sys
import time
import uuid
import traceback
import threading
from pathlib import Path
from typing import Dict, Any

from flask import Blueprint, request, jsonify, send_from_directory

import numpy as np
import cv2

# ── 项目根目录 ─────────────────────────────────────────────────
_WEBAPP_DIR   = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _WEBAPP_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from webapp.config import (
    UPLOAD_DIR,
    DEFAULT_DETECTION_CKPT,
    DEFAULT_DETECTION_CFG,
    scan_detection_checkpoints,
)
from webapp.core.preprocessor import (
    extract_frames,
    crop_faces_long_video,
)
from webapp.core.detector import get_detector

detection_bp = Blueprint("detection", __name__)

ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}


# ──────────────────────────────────────────────────────────────────────────────
# 静态文件：clips（生成的 GIF）
# ──────────────────────────────────────────────────────────────────────────────
@detection_bp.route("/clips/<task_id>/<filename>", methods=["GET"])
def serve_clip(task_id: str, filename: str):
    """提供区间 GIF 文件的静态访问。"""
    clips_dir = UPLOAD_DIR / task_id / "clips"
    return send_from_directory(str(clips_dir), filename)

# ── 任务状态存储（内存，小并发足够用）─────────────────────────
# { task_id: { status, progress, message, result, error } }
_task_store: Dict[str, Dict[str, Any]] = {}
_task_store_lock = threading.Lock()


# ──────────────────────────────────────────────────────────────────────────────
# API
# ──────────────────────────────────────────────────────────────────────────────

@detection_bp.route("/checkpoints", methods=["GET"])
def list_checkpoints():
    ckpts = scan_detection_checkpoints()
    return jsonify({"checkpoints": ckpts})


@detection_bp.route("/submit", methods=["POST"])
def submit():
    """
    提交长视频，后台异步处理，立即返回 task_id。

    Form fields:
      - video:        视频文件
      - ckpt_path:    检测模型权重路径（可选）
      - config_path:  检测模型配置路径（可选）
      - device:       推理设备（默认 cpu）
    """
    if "video" not in request.files:
        return jsonify({"error": "未上传视频文件"}), 400

    vid_file = request.files["video"]
    if not vid_file.filename:
        return jsonify({"error": "文件名为空"}), 400

    ext = Path(vid_file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return jsonify({"error": f"不支持的视频格式: {ext}"}), 400

    ckpt_path   = request.form.get("ckpt_path",   DEFAULT_DETECTION_CKPT)
    config_path = request.form.get("config_path", DEFAULT_DETECTION_CFG)
    device      = request.form.get("device",      "cpu")

    task_id  = str(uuid.uuid4())[:8]
    task_dir = UPLOAD_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    video_path = str(task_dir / f"input{ext}")
    vid_file.save(video_path)

    # 初始化任务状态
    with _task_store_lock:
        _task_store[task_id] = {
            "status":   "pending",
            "progress": 0.0,
            "message":  "等待处理...",
            "result":   None,
            "error":    None,
        }

    # 启动后台线程
    t = threading.Thread(
        target=_run_detection,
        args=(task_id, video_path, str(task_dir), ckpt_path, config_path, device),
        daemon=True,
    )
    t.start()

    return jsonify({"task_id": task_id, "status": "pending"})


@detection_bp.route("/status/<task_id>", methods=["GET"])
def task_status(task_id: str):
    """轮询任务进度。"""
    with _task_store_lock:
        info = _task_store.get(task_id)
    if info is None:
        return jsonify({"error": f"task_id={task_id} 不存在"}), 404
    return jsonify({
        "task_id":  task_id,
        "status":   info["status"],
        "progress": info["progress"],
        "message":  info["message"],
        "error":    info["error"],
    })


@detection_bp.route("/result/<task_id>", methods=["GET"])
def task_result(task_id: str):
    """获取任务完整结果（只在 status=done 时有效）。"""
    with _task_store_lock:
        info = _task_store.get(task_id)
    if info is None:
        return jsonify({"error": f"task_id={task_id} 不存在"}), 404
    if info["status"] != "done":
        return jsonify({"task_id": task_id, "status": info["status"],
                        "message": info["message"]}), 202
    return jsonify({"task_id": task_id, "status": "done", "result": info["result"]})


# ──────────────────────────────────────────────────────────────────────────────
# 后台任务函数
# ──────────────────────────────────────────────────────────────────────────────

def _update_task(task_id: str, progress: float, message: str,
                 status: str = "running"):
    with _task_store_lock:
        if task_id in _task_store:
            _task_store[task_id].update({
                "status":   status,
                "progress": round(progress, 3),
                "message":  message,
            })


def _run_detection(
    task_id:     str,
    video_path:  str,
    task_dir:    str,
    ckpt_path:   str,
    config_path: str,
    device:      str,
):
    """后台线程：执行完整的检测流程。"""
    t0 = time.time()
    try:
        def cb(p, msg):
            _update_task(task_id, p, msg)

        # ── Step 1: 解帧 ──────────────────────────────────────
        _update_task(task_id, 0.02, "视频解帧中...")
        raw_dir = str(Path(task_dir) / "raw_frames")
        _ts = time.time()
        frame_paths, fps = extract_frames(
            video_path=video_path,
            output_dir=raw_dir,
            progress_cb=lambda p, m: _update_task(task_id, 0.02 + p * 0.18, m),
        )
        total_frames = len(frame_paths)
        _t_decode = (time.time() - _ts) * 1000
        if total_frames == 0:
            raise ValueError("视频无法解帧，请检查视频文件")

        _update_task(task_id, 0.20, f"共 {total_frames} 帧，FPS={fps:.1f}")

        # ── Step 2: 长视频人脸裁剪 ───────────────────────────
        video_name    = Path(video_path).stem
        cropped_root  = str(Path(task_dir) / "cropped_frames")
        cropped_dir   = str(Path(cropped_root) / video_name)
        _update_task(task_id, 0.21, "人脸裁剪中...")
        _ts = time.time()
        crop_faces_long_video(
            frame_paths=frame_paths,
            output_dir=cropped_dir,
            fps=fps,
            redetect_interval_sec=0.5,
            video_name=video_name,
            progress_cb=lambda p, m: _update_task(task_id, 0.21 + p * 0.29, m),
        )
        _t_crop = (time.time() - _ts) * 1000
        _update_task(task_id, 0.50, "人脸裁剪完成，启动检测推理...")

        # ── Step 3: 滑窗推理 ─────────────────────────────────
        detector = get_detector(
            ckpt_path=ckpt_path,
            config_path=config_path,
            device=device,
        )
        _ts = time.time()
        result = detector.run(
            cropped_dir=cropped_dir,
            video_name=video_name,
            fps=fps,
            progress_cb=lambda p, m: _update_task(task_id, 0.50 + p * 0.45, m),
        )
        _t_infer = (time.time() - _ts) * 1000

        elapsed = round(time.time() - t0, 2)
        _t_total = elapsed * 1000
        _t_web   = _t_total - _t_decode - _t_crop - _t_infer
        print(
            f"[TIMING][功能二] task={task_id} frames={total_frames}\n"
            f"  解帧:            {_t_decode:8.1f} ms  → {_t_decode/total_frames:.2f} ms/帧\n"
            f"  人脸裁剪:        {_t_crop:8.1f} ms  → {_t_crop/total_frames:.2f} ms/帧\n"
            f"  滑窗推理:        {_t_infer:8.1f} ms  → {_t_infer/total_frames:.2f} ms/帧\n"
            f"  Web通信(残差):   {_t_web:8.1f} ms  → {_t_web/total_frames:.2f} ms/帧\n"
            f"  端到端总计:      {_t_total:8.1f} ms  → {_t_total/total_frames:.2f} ms/帧"
        )
        result["video_name"]       = video_name
        result["processing_time"]  = elapsed
        result["original_fps"]     = fps
        result["original_frames"]  = total_frames

        # ── Step 4: 生成区间 GIF ────────────────────────────────
        clips_dir = Path(task_dir) / "clips"
        clips_dir.mkdir(exist_ok=True)
        cropped_frame_dir = Path(task_dir) / "cropped_frames" / video_name

        for i, iv in enumerate(result["intervals"]):
            gif_name = f"interval_{i+1}.gif"
            gif_path = clips_dir / gif_name
            _make_interval_gif(
                cropped_frame_dir=cropped_frame_dir,
                video_name=video_name,
                start_frame=iv["start"],   # 0-based
                end_frame=iv["end"],       # 0-based
                fps=fps,
                output_path=gif_path,
            )
            iv["clip_url"] = f"/api/detection/clips/{task_id}/{gif_name}"

        with _task_store_lock:
            _task_store[task_id].update({
                "status":   "done",
                "progress": 1.0,
                "message":  f"完成！检测到 {len(result['intervals'])} 个微表情区间",
                "result":   result,
            })

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[Detection] 任务 {task_id} 失败:\n{tb}")
        with _task_store_lock:
            _task_store[task_id].update({
                "status":  "error",
                "message": str(e),
                "error":   str(e),
            })


# ──────────────────────────────────────────────────────────────────────────────
# GIF 生成辅助函数
# ──────────────────────────────────────────────────────────────────────────────

def _make_interval_gif(
    cropped_frame_dir: Path,
    video_name: str,
    start_frame: int,   # 0-based
    end_frame: int,     # 0-based
    fps: float,
    output_path: Path,
    max_frames: int = 60,   # GIF 最多帧数，超出则降采样
    gif_fps: float  = 10.0, # GIF 播放帧率
    size: int       = 128,  # 输出尺寸（正方形）
) -> None:
    """从裁剪帧目录中截取区间帧，生成 GIF 动图。

    帧文件命名约定：{video_name}_{frame_1b:04d}.jpg（1-based 索引）
    start_frame / end_frame 均为 0-based，转换时 +1 即可。
    """
    try:
        import imageio.v2 as imageio
    except ImportError:
        try:
            import imageio
        except ImportError:
            print("[GIF] imageio 未安装，跳过 GIF 生成")
            return

    # 0-based → 1-based 帧号
    start_1b = start_frame + 1
    end_1b   = end_frame   + 1

    # 收集区间内所有帧路径
    frame_paths = []
    for idx_1b in range(start_1b, end_1b + 1):
        p = cropped_frame_dir / f"{video_name}_{idx_1b:04d}.jpg"
        if p.exists():
            frame_paths.append(p)

    if not frame_paths:
        return

    # 降采样：超过 max_frames 则均匀抽取
    if len(frame_paths) > max_frames:
        step = len(frame_paths) / max_frames
        frame_paths = [frame_paths[int(i * step)] for i in range(max_frames)]

    # 读取帧并缩放
    frames_rgb = []
    for fp in frame_paths:
        img = cv2.imread(str(fp))
        if img is None:
            continue
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames_rgb.append(img)

    if not frames_rgb:
        return

    # 写入 GIF（duration 单位毫秒）
    duration_ms = int(1000 / gif_fps)
    imageio.mimsave(
        str(output_path),
        frames_rgb,
        format="GIF",
        duration=duration_ms,
        loop=0,
    )
