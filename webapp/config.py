"""
webapp/config.py

系统配置：默认模型路径、上传目录、扫描函数
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Dict

# ── 项目根目录（webapp/ 的上一级）──────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent  # micro-expression/

# ── 上传 / 缓存目录 ────────────────────────────────────────────
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_CONTENT_LENGTH = 2 * 1024 * 1024 * 1024  # 2 GB 上限

# ── 预处理权重 ─────────────────────────────────────────────────
DLIB_PREDICTOR_PATH = str(BASE_DIR / "weights/dlib/shape_predictor_68_face_landmarks.dat")
FEATURE_EXTRACTOR_WEIGHT = str(
    BASE_DIR / "weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl"
)

# ── 功能一默认模型 ─────────────────────────────────────────────
DEFAULT_RECOGNITION_CKPT = str(
    BASE_DIR
    / "checkpoints/ablations/ablation_face_input_onset/composite/subject_10/best_model.pth"
)
DEFAULT_RECOGNITION_CFG = str(
    BASE_DIR / "results/ablations/tmp_configs/ablation_face_input_onset.yaml"
)

# ── 功能二默认模型 ─────────────────────────────────────────────
DEFAULT_DETECTION_CKPT = str(
    BASE_DIR
    / "checkpoints/detection_ablation_casme3lv_full/subject_spNO.1/epoch_4.pth"
)
DEFAULT_DETECTION_CFG = str(
    BASE_DIR / "results/detection_ablations_casme3lv/configs/full.yaml"
)

# ── 情绪标签（composite 3 类，与训练标签顺序一致）──────────────
EMOTION_NAMES_EN = {0: "Positive/Happiness", 1: "Negative", 2: "Surprise"}
EMOTION_NAMES_CN = {0: "正向/高兴", 1: "负向", 2: "惊讶"}
EMOTION_COLORS   = {0: "#4CAF50", 1: "#F44336", 2: "#FF9800"}

# 检测分支 4 类（neutral_in_classification=True 时为 5 类）
DETECTION_EMOTION_NAMES_EN = {
    0: "Positive",
    1: "Negative",
    2: "Surprise",
    3: "Others",
    4: "Neutral",
}

# ── 检测后处理默认参数（适配实际输入视频，fps≈30）──
# 参照 visualize_spotting_results.py 中 CASME3LV 参数（fps=30）
# SAMM-LV 的参数（extend_after=50, max_dur=0.5s）是针对 200fps 训练集，
# 直接用于 30fps 视频会导致 max_dur=15帧 过滤掉所有检测区间
POST_P              = 0.20
POST_EXTEND_BEFORE  = 1       # ~0.033s @ 30fps（CASME3LV: 1帧）
POST_EXTEND_AFTER   = 8       # ~0.267s @ 30fps（CASME3LV: 8帧）
POST_MAX_DUR_SEC    = 1.0     # 1.0s → 30帧 @ 30fps（CASME3LV: 1.0s）
POST_SMOOTH_MULT    = 0
# ckpt 为 4类（不含Neutral），CLS 过滤暂时关闭，换 5类 ckpt 后再开启
USE_CLS_FILTER      = False
WINDOW_SEC          = 0.4
STRIDE_SEC          = 0.2


# ── 模型扫描工具 ───────────────────────────────────────────────

def scan_recognition_checkpoints() -> List[Dict]:
    """
    扫描所有可用的识别模型 checkpoint。

    扫描路径：checkpoints/ablations/*/composite/*/best_model.pth
              checkpoints/composite/*/best_model.pth（顶级 composite 目录）

    返回列表：[{ "ckpt_path", "display_name" }]
    """
    results: List[Dict] = []
    ckpt_root = BASE_DIR / "checkpoints"

    # ablations 子目录
    ablation_root = ckpt_root / "ablations"
    if ablation_root.exists():
        for ablation_dir in sorted(ablation_root.iterdir()):
            if not ablation_dir.is_dir():
                continue
            composite_dir = ablation_dir / "composite"
            if composite_dir.exists():
                for subj_dir in sorted(composite_dir.iterdir()):
                    ckpt = subj_dir / "best_model.pth"
                    if ckpt.exists():
                        rel = str(ckpt.relative_to(BASE_DIR))
                        results.append({
                            "ckpt_path": str(ckpt),
                            "display_name": f"{ablation_dir.name} / {subj_dir.name}",
                            "rel_path": rel,
                        })

    # 顶级 composite 目录
    for top_dir in sorted(ckpt_root.iterdir()):
        if not top_dir.is_dir() or top_dir.name == "ablations":
            continue
        composite_dir = top_dir / "composite"
        if composite_dir.exists():
            for subj_dir in sorted(composite_dir.iterdir()):
                ckpt = subj_dir / "best_model.pth"
                if ckpt.exists():
                    results.append({
                        "ckpt_path": str(ckpt),
                        "display_name": f"{top_dir.name} / {subj_dir.name}",
                        "rel_path": str(ckpt.relative_to(BASE_DIR)),
                    })

    return results


_DETECTION_CFG_ROOT = BASE_DIR / "results/detection_ablations_sammlv_new/configs"


def _resolve_detection_config(exp_dir_name: str) -> str:
    """根据实验目录名自动推断对应的 config yaml 路径。

    规则：去除前缀 detection_ablation_sammlv_ / detection_ablation_sammlv /
          sammlv_detection_ / sammlv_detection，剩余部分即为
          results/detection_ablations_sammlv_new/configs/{key}.yaml 的 key。

    找不到时退回默认 DEFAULT_DETECTION_CFG。
    """
    prefixes = [
        "detection_ablation_sammlv_",
        "detection_ablation_sammlv",
        "sammlv_detection_",
        "sammlv_detection",
    ]
    key = exp_dir_name.lower()
    for prefix in prefixes:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break

    if key:
        candidate = _DETECTION_CFG_ROOT / f"{key}.yaml"
        if candidate.exists():
            return str(candidate)

    # 退回全局默认
    return DEFAULT_DETECTION_CFG


def scan_detection_checkpoints() -> List[Dict]:
    """
    扫描所有可用的检测模型 checkpoint。

    扫描路径：checkpoints/detection_*/subject_*/*.pth
              checkpoints/sammlv_detection*/subject_*/*.pth

    每个 checkpoint 自动关联对应的 config yaml：
        实验目录名去掉前缀后作为 key，在
        results/detection_ablations_sammlv_new/configs/{key}.yaml 中查找；
        找不到时退回 DEFAULT_DETECTION_CFG。

    排序规则：best_model.pth 优先排在每个 subject 的最前面，其余按文件名升序。

    返回列表：[{ "ckpt_path", "config_path", "display_name", "rel_path" }]
    """
    results: List[Dict] = []
    ckpt_root = BASE_DIR / "checkpoints"

    for exp_dir in sorted(ckpt_root.iterdir()):
        if not exp_dir.is_dir():
            continue
        name_lower = exp_dir.name.lower()
        if not ("detection" in name_lower or "sammlv" in name_lower):
            continue
        config_path = _resolve_detection_config(exp_dir.name)
        for subj_dir in sorted(exp_dir.iterdir()):
            if not subj_dir.is_dir():
                continue
            pth_files = list(subj_dir.glob("*.pth"))
            if not pth_files:
                continue
            # best_model.pth 排最前，其余按文件名升序
            pth_files.sort(key=lambda p: (0 if p.name == "best_model.pth" else 1, p.name))
            for ckpt in pth_files:
                results.append({
                    "ckpt_path":    str(ckpt),
                    "config_path":  config_path,
                    "display_name": f"{exp_dir.name} / {subj_dir.name} / {ckpt.name}",
                    "rel_path":     str(ckpt.relative_to(BASE_DIR)),
                })
    return results
