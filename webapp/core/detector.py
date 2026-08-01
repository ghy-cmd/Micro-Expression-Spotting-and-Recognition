"""
webapp/core/detector.py

长视频微表情检测推理封装（功能二）。

模型：MultiScaleTemporalDetector
默认权重：checkpoints/detection_ablation_casme3lv_full/subject_spNO.1/epoch_4.pth
默认配置：results/detection_ablations_sammlv/logs/full.yaml

主要流程：
  1. 接收已裁剪好的视频帧目录（由 preprocessor.crop_faces_long_video() 输出）
  2. 复用 infer_video_sliding_window_scores() 做滑窗推理
  3. 使用 spotting_postprocess_v3() 后处理得到检测区间
  4. 附带识别分支的逐区间情绪分类结果
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

# ── 项目根目录 ─────────────────────────────────────────────────
_WEBAPP_DIR   = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _WEBAPP_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from detection.multiscale_detector import MultiScaleTemporalDetector
from detection.sammlv_longvideo_infer import (
    VideoFrameRange,
    infer_video_sliding_window_scores,
)
from detection.spotting_eval import (
    Interval,
    spotting_postprocess_v3,
    smooth as _smooth,
)
from models.feature_extractor import FeatureExtractorWrapper

from webapp.config import (
    DEFAULT_DETECTION_CKPT,
    DEFAULT_DETECTION_CFG,
    FEATURE_EXTRACTOR_WEIGHT,
    POST_P,
    POST_EXTEND_BEFORE,
    POST_EXTEND_AFTER,
    POST_MAX_DUR_SEC,
    POST_SMOOTH_MULT,
    USE_CLS_FILTER,
    WINDOW_SEC,
    STRIDE_SEC,
    DETECTION_EMOTION_NAMES_EN,
)

# ── 全局模型缓存 ───────────────────────────────────────────────
_detector_cache: Dict[str, "MicroExpressionDetector"] = {}


# ──────────────────────────────────────────────────────────────────────────────
class MicroExpressionDetector:
    """
    长视频微表情检测器。

    封装 MultiScaleTemporalDetector 的加载与滑窗推理。
    """

    def __init__(
        self,
        ckpt_path: str   = DEFAULT_DETECTION_CKPT,
        config_path: str = DEFAULT_DETECTION_CFG,
        device: str      = "cpu",
    ):
        self.ckpt_path   = ckpt_path
        self.config_path = config_path
        self.device      = device
        self.model, self.cfg = self._load_model()
        # 共享特征提取器
        self._feature_extractor: Optional[FeatureExtractorWrapper] = None

    # ──────────────────────────────────────────────────────────
    def _load_model(self) -> Tuple[MultiScaleTemporalDetector, dict]:
        """从 checkpoint 加载 MultiScaleTemporalDetector。"""
        ckpt_path = Path(self.ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"检测模型权重不存在: {ckpt_path}")

        print(f"[Detector] 加载权重: {ckpt_path}")
        ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        # 优先从 ckpt 内部读取 config；否则读取外部 config_path
        cfg = ckpt_obj.get("config", None)
        if cfg is None:
            print(f"[Detector] ckpt 内无 config，读取外部配置: {self.config_path}")
            with open(self.config_path, "r") as f:
                cfg = yaml.safe_load(f)
        else:
            print(f"[Detector] 使用 ckpt 内嵌 config（外部配置: {self.config_path} 被忽略）")

        model_cfg = cfg["model"]
        training_cfg = cfg.get("training", {})

        # 先提取 state_dict，从分类器权重直接读 num_classes（避免 config 与 ckpt 不一致）
        state = ckpt_obj.get("model_state_dict", ckpt_obj)
        # state 必须是 dict-like，否则回退到 config 推断
        _cls_key = None
        if isinstance(state, dict):
            if "classifier.3.weight" in state:
                _cls_key = "classifier.3.weight"
            elif "guided_net.classifier.3.weight" in state:
                _cls_key = "guided_net.classifier.3.weight"
        if _cls_key is not None:
            num_classes = int(state[_cls_key].shape[0])
        else:
            neutral_in_cls = training_cfg.get("neutral_in_classification", False)
            base_classes   = model_cfg.get("num_classes", 4)
            num_classes    = base_classes + 1 if neutral_in_cls else base_classes

        model = MultiScaleTemporalDetector(
            num_classes=num_classes,
            guided_net_config={
                "num_classes":         num_classes,
                "stage_channels":      model_cfg.get("stage_channels",  [64, 96, 192, 384]),
                "stage_blocks":        model_cfg.get("stage_blocks",     [2, 2, 3, 2]),
                "guidance_layers":     model_cfg.get("guidance_layers",  [1, 1, 1, 1]),
                "num_heads":           model_cfg.get("num_heads",        16),
                "transformer_dropout": model_cfg.get("transformer_dropout", 0.0),
                "sr_ratios":           model_cfg.get("sr_ratios",        [4, 2, 1, 1]),
                "cnn_dropout":         model_cfg.get("cnn_dropout",      0.0),
                "classifier_dropout":  model_cfg.get("classifier_dropout", 0.0),
                "ablation":            model_cfg.get("ablation", {}),
            },
            scales      = model_cfg.get("scales", [0.025, 0.1, 0.2, 0.4]),
            share_weights = model_cfg.get("share_weights", True),
            fusion_type   = model_cfg.get("fusion_type",   "attention"),
            use_dual_task = model_cfg.get("use_dual_task", True),
        )

        model.load_state_dict(state, strict=True)
        model.to(self.device)
        model.eval()

        self.num_classes = num_classes
        self.fps         = int(cfg.get("data", {}).get("fps", 200))
        sp_cfg           = cfg.get("spotting_eval", {})
        self.window_sec  = float(sp_cfg.get("window_sec", WINDOW_SEC))
        self.stride_sec  = float(sp_cfg.get("stride_sec", STRIDE_SEC))
        print(f"[Detector] 模型加载完成: {ckpt_path.name}  classes={num_classes}  fps={self.fps}")
        return model, cfg

    # ──────────────────────────────────────────────────────────
    def _get_feature_extractor(self) -> FeatureExtractorWrapper:
        if self._feature_extractor is None:
            self._feature_extractor = FeatureExtractorWrapper(
                model_path=FEATURE_EXTRACTOR_WEIGHT,
                device=self.device,
            )
        return self._feature_extractor

    # ──────────────────────────────────────────────────────────
    def run(
        self,
        cropped_dir: str,
        video_name:  str,
        fps:         Optional[float] = None,
        # 后处理参数（可覆盖默认值）
        post_p:              float = POST_P,
        post_extend_before:  int   = POST_EXTEND_BEFORE,
        post_extend_after:   int   = POST_EXTEND_AFTER,
        post_max_dur_sec:    float = POST_MAX_DUR_SEC,
        post_smooth_mult:    int   = POST_SMOOTH_MULT,
        use_cls_filter:      bool  = USE_CLS_FILTER,
        progress_cb = None,
    ) -> Dict:
        """
        对已裁剪好的帧目录做滑窗推理和后处理。

        Args:
            cropped_dir:  裁剪帧目录（processed_root 下的 cropped_subdir/video_name/）
                          例如：uploads/{task_id}/cropped_frames/
                          期望在该目录下包含文件名格式为 {video_name}_{idx:04d}.jpg 的帧
            video_name:   视频名称（帧文件名前缀，如 "user_video"）
            fps:          视频实际帧率（若 None，则使用模型训练时的 fps）
            post_*:       后处理参数
            use_cls_filter: 是否过滤"识别分支预测为中性"的检测区间
            progress_cb:  进度回调 (progress_0_1, message)

        Returns:
            {
              det_score: List[float],        # 帧级检测得分 (N,)
              cls_probs: List[List[float]],  # 帧级分类概率 (N, C)
              intervals: [                   # 检测到的微表情区间
                {
                  start: int,   # 0-based 帧索引（相对于视频起始帧）
                  end: int,
                  duration_sec: float,
                  emotion: str,
                  emotion_idx: int,
                }
              ],
              total_frames: int,
              fps_used: float,
            }
        """
        fps_used = float(fps) if fps is not None else float(self.fps)
        cropped_path = Path(cropped_dir)

        # ── 扫描帧数量 ──────────────────────────────────────────
        frame_files = sorted(cropped_path.glob(f"{video_name}_*.jpg"))
        if not frame_files:
            raise ValueError(f"裁剪帧目录为空或命名不匹配: {cropped_dir}  prefix={video_name}")

        n_frames = len(frame_files)
        frame_range = VideoFrameRange(first_frame=1, last_frame=n_frames)

        if progress_cb:
            progress_cb(0.05, f"共 {n_frames} 帧，开始滑窗推理...")

        # ── 滑窗推理 ─────────────────────────────────────────────
        # 目录约定（与 sammlv_longvideo_infer 保持一致）：
        #   {processed_root}/{cropped_subdir}/{video_name}/{video_name}_{idx:04d}.jpg
        #
        # 调用方传入 cropped_dir = {task_dir}/cropped_frames/{video_name}/
        # 所以：
        #   processed_root = {task_dir}
        #   cropped_subdir = "cropped_frames"
        processed_root = str(cropped_path.parent.parent)
        cropped_subdir = cropped_path.parent.name

        feature_extractor = self._get_feature_extractor()

        det_score, cls_probs = infer_video_sliding_window_scores(
            model           = self.model,
            subject         = "user",
            video_name      = video_name,
            frame_range     = frame_range,
            processed_root  = processed_root,
            fps             = int(fps_used),
            window_sec      = self.window_sec,
            stride_sec      = self.stride_sec,
            batch_size      = 8,
            device          = self.device,
            face_model_path = FEATURE_EXTRACTOR_WEIGHT,
            cropped_subdir  = cropped_subdir,
            feature_extractor = feature_extractor,
            return_cls        = True,
        )

        if progress_cb:
            progress_cb(0.75, "推理完成，后处理中...")

        # ── Moilanen 后处理 ─────────────────────────────────────
        # k_p 用 0.2 秒对应的帧数（固定，与实际视频帧率挂钩）
        k_p = max(1, int(fps_used * 0.2))
        raw = det_score.astype(np.float32)
        if post_smooth_mult > 0:
            score_in = _smooth(raw, k_p * 2 * post_smooth_mult)
            pre_sm   = True
        else:
            score_in = raw
            pre_sm   = False

        pred_intervals_local = spotting_postprocess_v3(
            score_in,
            k_p=k_p,
            p=post_p,
            extend_before=post_extend_before,
            extend_after=post_extend_after,
            max_duration_sec=post_max_dur_sec,
            fps=fps_used,
            pre_smoothed=pre_sm,
        )

        # ── CLS 过滤：识别分支中性概率最高的区间剔除 ─────────────
        if use_cls_filter and cls_probs.shape[1] > 1:
            neutral_cls_idx = cls_probs.shape[1] - 1  # 最后一类为 neutral
            filtered_intervals: List[Interval] = []
            for iv in pred_intervals_local:
                seg_cls = cls_probs[iv.onset : iv.offset + 1]  # (seg_len, C)
                if len(seg_cls) == 0:
                    filtered_intervals.append(iv)
                    continue
                avg_cls = seg_cls.mean(axis=0)
                pred_cls = int(np.argmax(avg_cls))
                if pred_cls != neutral_cls_idx:
                    filtered_intervals.append(iv)
            pred_intervals_local = filtered_intervals

        if progress_cb:
            progress_cb(0.95, f"检测到 {len(pred_intervals_local)} 个区间")

        # ── 构建结果 ─────────────────────────────────────────────
        intervals_result = []
        for iv in pred_intervals_local:
            seg_cls = cls_probs[iv.onset : iv.offset + 1]
            avg_cls = seg_cls.mean(axis=0) if len(seg_cls) > 0 else np.zeros(cls_probs.shape[1])
            emo_idx = int(np.argmax(avg_cls))
            emo_name = DETECTION_EMOTION_NAMES_EN.get(emo_idx, f"class_{emo_idx}")
            dur = (iv.offset - iv.onset + 1) / fps_used

            intervals_result.append({
                "start":        iv.onset,        # 0-based
                "end":          iv.offset,        # 0-based
                "duration_sec": round(dur, 3),
                "emotion":      emo_name,
                "emotion_idx":  emo_idx,
            })

        return {
            "det_score":    det_score.tolist(),
            "cls_probs":    cls_probs.tolist(),
            "intervals":    intervals_result,
            "total_frames": n_frames,
            "fps_used":     fps_used,
        }


# ──────────────────────────────────────────────────────────────────────────────
# 全局获取函数（带缓存）
# ──────────────────────────────────────────────────────────────────────────────

def get_detector(
    ckpt_path: str   = DEFAULT_DETECTION_CKPT,
    config_path: str = DEFAULT_DETECTION_CFG,
    device: str      = "cpu",
) -> MicroExpressionDetector:
    """获取检测器实例（全局缓存，同一 ckpt_path 不重复加载）。"""
    cache_key = str(Path(ckpt_path).resolve())
    if cache_key not in _detector_cache:
        _detector_cache[cache_key] = MicroExpressionDetector(
            ckpt_path=ckpt_path,
            config_path=config_path,
            device=device,
        )
    return _detector_cache[cache_key]
