"""Confusion matrix utilities for LOSO training.

This module aggregates per-subject `best_predictions.csv` saved during training
and produces confusion matrix plots:
- overall confusion matrix
- per-dataset confusion matrix (CASME2/SMIC_HS/SAMM/CASME3)

Input CSV schema (per row):
- subject_id
- dataset
- sample_id
- video_name
- y_true
- y_pred

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def _default_class_names(num_classes: int, dataset_group: Optional[str] = None) -> List[str]:
    """Return class names in the exact label-index order used by the dataset.

    IMPORTANT:
    - For `dataset_group == "composite"` (CASME2/SMIC_HS/SAMM), this must follow
      `datasets/loso_dataset.py` label definition:
        0: Positive/Happiness
        1: Negative/Others
        2: Surprise
    - For `dataset_group == "casme3"`, we follow the explicit mapping in
      `datasets/loso_dataset.py`.

    If `dataset_group` is None, fallback to the historical default.
    """

    ds = (dataset_group or "").lower()

    if ds == "composite":
        if num_classes != 3:
            raise ValueError(f"composite 仅支持 3 分类，但收到 num_classes={num_classes}")
        return ["Positive/Happiness", "Negative/Others", "Surprise"]

    if ds == "casme3":
        # IMPORTANT: keep consistent with `datasets/loso_dataset.py`
        # 3-class: 0=Positive, 1=Negative, 2=Surprise
        # 4-class: 0=Positive, 1=Negative, 2=Surprise, 3=Others
        if num_classes == 3:
            return ["Positive/Happiness", "Negative/Others", "Surprise"]
        if num_classes == 4:
            return ["Positive", "Negative", "Surprise", "Others"]
        if num_classes == 7:
            # IMPORTANT: keep consistent with `datasets/loso_dataset.py`
            return ["Happiness", "Anger", "Disgust", "Fear", "Sadness", "Surprise", "Others"]
        return [f"Class_{i}" for i in range(num_classes)]

    # Fallback (kept for backward compatibility)
    if num_classes == 3:
        return ["Negative", "Positive", "Surprise"]
    if num_classes == 4:
        return ["Negative", "Positive", "Surprise", "Others"]
    if num_classes == 7:
        return ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Others"]
    return [f"Class_{i}" for i in range(num_classes)]


def _plot_cm(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    out_path: Path,
) -> None:
    """方案B + 行归一化：每格显示 `count (xx.x%)`。

    - 颜色：使用行归一化后的比例（0~1）
    - 文本：显示 count 与该行内占比
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 字体设置：中文宋体 + 英文 Times New Roman
    # 若缺少字体需要安装：
    # - macOS: 可安装宋体/华文宋体；或用开源替代(如Noto Serif CJK SC)
    # - Ubuntu: sudo apt-get install fonts-noto-cjk
    plt.rcParams['font.family'] = ['Times New Roman', 'STSong', 'Songti SC', 'SimSun', 'Noto Serif CJK SC']
    plt.rcParams['axes.unicode_minus'] = False

    cm = np.asarray(cm, dtype=np.int64)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=np.float32), where=row_sum != 0)

    fig_w = max(6, int(0.9 * len(class_names) + 4))
    fig_h = max(5, int(0.9 * len(class_names) + 3))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="真实标签",
        xlabel="预测标签",
        title=title + "（按行归一化）",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    # x刻度在上方，但x轴标题放在下方
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('bottom')

    # 文字阈值用归一化后的比例
    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = float(cm_norm[i, j])
            text = f"{pct:.2f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if pct > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def aggregate_best_predictions_and_plot(
    best_pred_paths: List[str],
    num_classes: int,
    out_dir: str,
    dataset_group: str,
    class_names: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Aggregate per-subject best predictions and plot confusion matrices.

    Returns a dict with keys:
    - overall
    - per_dataset/<dataset_name>
    """

    if class_names is None:
        class_names = _default_class_names(num_classes, dataset_group=dataset_group)

    rows = []
    for p in best_pred_paths:
        pp = Path(p)
        if not pp.exists():
            continue
        df = pd.read_csv(pp)
        if df.empty:
            continue
        rows.append(df)

    if not rows:
        raise RuntimeError("No best_predictions.csv found to aggregate")

    all_df = pd.concat(rows, ignore_index=True)

    # ensure int
    all_df["y_true"] = all_df["y_true"].astype(int)
    all_df["y_pred"] = all_df["y_pred"].astype(int)

    # overall
    cm_all = confusion_matrix(
        all_df["y_true"].to_numpy(),
        all_df["y_pred"].to_numpy(),
        labels=list(range(num_classes)),
    )

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir_p / f"{dataset_group}_best_predictions_all.csv"
    all_df.to_csv(out_csv, index=False, encoding="utf-8")

    _plot_cm(
        cm_all,
        class_names=class_names,
        title=f"{dataset_group} Overall Confusion Matrix (Best per-subject)",
        out_path=out_dir_p / f"{dataset_group}_confusion_matrix_overall.png",
    )

    # per dataset
    cms: Dict[str, np.ndarray] = {"overall": cm_all}
    for dataset_name, sub_df in all_df.groupby("dataset"):
        cm_ds = confusion_matrix(
            sub_df["y_true"].to_numpy(),
            sub_df["y_pred"].to_numpy(),
            labels=list(range(num_classes)),
        )
        cms[f"per_dataset/{dataset_name}"] = cm_ds

        safe_name = str(dataset_name).replace("/", "_")
        _plot_cm(
            cm_ds,
            class_names=class_names,
            title=f"{dataset_group} {dataset_name} Confusion Matrix (Best per-subject)",
            out_path=out_dir_p / f"{dataset_group}_confusion_matrix_{safe_name}.png",
        )

    # Also save raw matrices
    np.save(out_dir_p / f"{dataset_group}_confusion_matrices.npy", cms, allow_pickle=True)

    return cms
