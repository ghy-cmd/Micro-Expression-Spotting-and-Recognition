"""
webapp/core/recognizer.py

短片段微表情识别推理封装（功能一）。

模型：ProgressiveGuidedCrossAttentionNet（PGCAN）
默认权重：checkpoints/ablations/ablation_face_input_onset/composite/subject_10/best_model.pth
默认配置：results/ablations/tmp_configs/ablation_face_input_onset.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
import numpy as np
import yaml

# ── 项目根目录 ─────────────────────────────────────────────────
_WEBAPP_DIR   = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _WEBAPP_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models import build_guided_cross_attention_net
from webapp.config import (
    DEFAULT_RECOGNITION_CKPT,
    DEFAULT_RECOGNITION_CFG,
    EMOTION_NAMES_EN,
    EMOTION_NAMES_CN,
    EMOTION_COLORS,
)

# ── 全局模型缓存：{ ckpt_path: MicroExpressionRecognizer } ──────
_recognizer_cache: Dict[str, "MicroExpressionRecognizer"] = {}


# ──────────────────────────────────────────────────────────────────────────────
class MicroExpressionRecognizer:
    """
    短片段微表情识别器。

    封装 ProgressiveGuidedCrossAttentionNet 的加载与推理。
    """

    def __init__(
        self,
        ckpt_path: str = DEFAULT_RECOGNITION_CKPT,
        config_path: str = DEFAULT_RECOGNITION_CFG,
        device: str = "cpu",
    ):
        self.ckpt_path   = ckpt_path
        self.config_path = config_path
        self.device      = device
        self.model       = self._load_model()

    # ──────────────────────────────────────────────────────────
    def _load_model(self):
        """从 checkpoint 加载 PGCAN 模型。"""
        ckpt_path = Path(self.ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"识别模型权重不存在: {ckpt_path}")

        # 1. 读取 checkpoint
        ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        # 2. 还原配置（优先用 checkpoint 内保存的 config）
        cfg = ckpt_obj.get("config", None)
        if cfg is None:
            with open(self.config_path, "r") as f:
                cfg = yaml.safe_load(f)

        model_cfg = cfg["model"]
        ablation  = model_cfg.get("ablation", {
            "use_guidance": True,
            "guidance_mode": "full",
            "face_input": "onset",
        })

        # 3. 构建模型
        model = build_guided_cross_attention_net(
            num_classes        = model_cfg.get("num_classes", 3),
            stage_channels     = model_cfg.get("stage_channels", [64, 96, 192, 384]),
            stage_blocks       = model_cfg.get("stage_blocks",   [2, 2, 3, 2]),
            guidance_layers    = model_cfg.get("guidance_layers", [1, 1, 1, 1]),
            num_heads          = model_cfg.get("num_heads", 16),
            sr_ratios          = model_cfg.get("sr_ratios", [4, 2, 1, 1]),
            transformer_dropout= model_cfg.get("transformer_dropout", 0.0),
            cnn_dropout        = model_cfg.get("cnn_dropout", 0.0),
            classifier_dropout = model_cfg.get("classifier_dropout", 0.0),
            ablation           = ablation,
        )

        # 4. 加载权重
        state = ckpt_obj.get("model_state_dict", ckpt_obj)
        model.load_state_dict(state, strict=True)
        model.to(self.device)
        model.eval()

        self.num_classes = model_cfg.get("num_classes", 3)
        print(f"[Recognizer] 模型加载完成: {ckpt_path.name}  classes={self.num_classes}")
        return model

    # ──────────────────────────────────────────────────────────
    @torch.no_grad()
    def infer(
        self,
        face_features: torch.Tensor,
        optical_flow:  np.ndarray,
    ) -> Dict:
        """
        推理单个样本。

        Args:
            face_features: shape=(2, 256, 64, 64) — onset+apex 的 HRNet 特征
            optical_flow:  shape=(3, H, W)  float32 ndarray — [u, v, strain]

        Returns:
            {
              predicted_label: int,
              emotion_en: str,
              emotion_cn: str,
              confidence: float,
              color: str,
              probabilities: [{ label_id, emotion_en, emotion_cn, probability }]
            }
        """
        # 构造 batch
        face_tensor = face_features.unsqueeze(0).to(self.device)   # (1, 2, 256, 64, 64)
        flow_tensor = torch.from_numpy(optical_flow).unsqueeze(0).to(self.device)  # (1, 3, H, W)

        logits, _ = self.model(face_tensor, flow_tensor)  # (1, num_classes)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()  # (num_classes,)
        pred  = int(np.argmax(probs))
        conf  = float(probs[pred])

        # 构建概率列表
        prob_list = []
        for i, p in enumerate(probs):
            prob_list.append({
                "label_id":   i,
                "emotion_en": EMOTION_NAMES_EN.get(i, f"class_{i}"),
                "emotion_cn": EMOTION_NAMES_CN.get(i, f"类别_{i}"),
                "probability": round(float(p), 4),
            })

        return {
            "predicted_label": pred,
            "emotion_en":  EMOTION_NAMES_EN.get(pred, f"class_{pred}"),
            "emotion_cn":  EMOTION_NAMES_CN.get(pred, f"类别_{pred}"),
            "confidence":  round(conf, 4),
            "color":       EMOTION_COLORS.get(pred, "#9E9E9E"),
            "probabilities": prob_list,
        }


# ──────────────────────────────────────────────────────────────────────────────
# 全局获取函数（带缓存）
# ──────────────────────────────────────────────────────────────────────────────

def get_recognizer(
    ckpt_path: str  = DEFAULT_RECOGNITION_CKPT,
    config_path: str = DEFAULT_RECOGNITION_CFG,
    device: str      = "cpu",
) -> MicroExpressionRecognizer:
    """
    获取识别器实例（全局缓存，同一 ckpt_path 不重复加载）。
    """
    cache_key = str(Path(ckpt_path).resolve())
    if cache_key not in _recognizer_cache:
        _recognizer_cache[cache_key] = MicroExpressionRecognizer(
            ckpt_path=ckpt_path,
            config_path=config_path,
            device=device,
        )
    return _recognizer_cache[cache_key]
