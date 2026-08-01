"""
Confusion Matrix Visualization Script
绘制两张混淆矩阵图：
  图1 (composite): CASME2、SAMM、SMIC、合并数据集 — 2×2 布局
  图2 (casme3):    CASME3 3分类、4分类、7分类       — 1×3 布局

行归一化，显示两位小数。
"合并数据集"标题使用中文黑体，其余标题使用 Times New Roman。

Usage:
    cd /path/to/micro-expression
    conda run -n pytorch python docs/plot_confusion_matrices.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

# ── 添加项目根目录到 path ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ─────────────────────────────────────────────────────────────────────────────
# 字体配置：Times New Roman 为主，搜索系统黑体用于中文标题
# 参考 docs/plot_lr_schedule.py 的写法
# ─────────────────────────────────────────────────────────────────────────────
_song_candidates = ["Songti SC", "STSong", "SimSun", "Songti TC",
                    "AR PL UMing CN", "WenQuanYi Bitmap Song"]
_song_name = None
for _name in _song_candidates:
    if any(_name in f.name for f in fm.fontManager.ttflist):
        _song_name = _name
        break
if _song_name is None:
    _song_name = "DejaVu Serif"

# 宋体 FontProperties，用于中文标题
HEI = FontProperties(family=_song_name, weight="bold", size=12)

matplotlib.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":  "stix",
    "axes.linewidth":    0.8,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

# ─────────────────────────────────────────────────────────────────────────────
# 文件路径
# ─────────────────────────────────────────────────────────────────────────────
DOCS_DIR      = ROOT / "docs"
COMPOSITE_CSV = DOCS_DIR / "composite_predictions.csv"
CASME3_3C_CSV = DOCS_DIR / "casme3_3class_prediction.csv"
CASME3_4C_CSV = DOCS_DIR / "casme3_4class_prediction.csv"
CASME3_7C_CSV = DOCS_DIR / "casme3_7class_prediction.csv"

# ─────────────────────────────────────────────────────────────────────────────
# 类别名称
# ─────────────────────────────────────────────────────────────────────────────
NAMES_3    = ["积极", "消极", "惊讶"]
NAMES_C3_4 = ["积极", "消极", "惊讶", "其他"]
NAMES_C3_7 = ["快乐", "愤怒", "厌恶", "恐惧", "悲伤", "惊讶", "其他"]

DATASET_DISPLAY = {
    "CASME2":  "CASME2",
    "SAMM":    "SAMM",
    "SMIC_HS": "SMIC",
}


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────
def compute_cm_normalized(y_true, y_pred, num_classes: int) -> np.ndarray:
    """计算行归一化混淆矩阵。"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum != 0)


def draw_cm_on_ax(
    ax: plt.Axes,
    cm_norm: np.ndarray,
    class_names: list,
    title: str,
    fontsize_tick: int = 9,
    fontsize_cell: int = 11,
    cmap=None,
    title_fontprops: FontProperties = None,  # 非 None 时用该字体渲染标题（中文黑体）
    seq: str = "",                            # 子图图序，如 "(a)"，用 Times New Roman 渲染
) -> None:
    """在指定 ax 上绘制行归一化混淆矩阵。"""
    if cmap is None:
        cmap = plt.cm.Blues

    n = cm_norm.shape[0]
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)

    # colorbar
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=fontsize_tick - 1)

    # 刻度 & 轴标签
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    _lbl_fp = FontProperties(family=_song_name, size=fontsize_tick)
    ax.set_xticklabels(class_names, fontproperties=_lbl_fp, rotation=45,
                       ha="right", rotation_mode="anchor")
    ax.set_yticklabels(class_names, fontproperties=_lbl_fp)

    ax.set_xlabel("预测标签", fontproperties=FontProperties(family=_song_name, weight="bold", size=fontsize_tick + 1))
    ax.set_ylabel("真实标签", fontproperties=FontProperties(family=_song_name, weight="bold", size=fontsize_tick + 1))

    # ── 标题渲染 ──
    # 图序 seq 始终用 Times New Roman，标题文字按 title_fontprops 决定字体。
    fp_times = FontProperties(family="Times New Roman", weight="bold", size=fontsize_tick + 2)

    if seq:
        # 用 annotate 精确拼排：先量两段宽度，再居中放置
        ax.set_title("")          # 清空默认 title
        fig = ax.get_figure()
        renderer = fig.canvas.get_renderer()

        def _w(t):
            bb = t.get_window_extent(renderer)
            ab = ax.get_window_extent(renderer)
            return bb.width / ab.width

        # 图序 times 宽度（含一个空格）
        seq_str = seq + " "
        t_seq   = ax.text(0, 0, seq_str, fontproperties=fp_times,  alpha=0, transform=ax.transAxes)
        fp_title = title_fontprops if title_fontprops is not None else FontProperties(family="Times New Roman", weight="bold", size=fontsize_tick + 2)
        t_ttl   = ax.text(0, 0, title,   fontproperties=fp_title,   alpha=0, transform=ax.transAxes)
        fig.canvas.draw()
        w_seq = _w(t_seq)
        w_ttl = _w(t_ttl)
        t_seq.remove(); t_ttl.remove()

        x_start = 0.5 - (w_seq + w_ttl) / 2
        kw = dict(transform=ax.transAxes, va="bottom", annotation_clip=False,
                  xycoords="axes fraction", textcoords="offset points")
        ax.annotate(seq_str, xy=(x_start,          1.0), xytext=(0, 8), fontproperties=fp_times,  **kw)
        ax.annotate(title,   xy=(x_start + w_seq,  1.0), xytext=(0, 8), fontproperties=fp_title,  **kw)
    else:
        # 无图序，原有逻辑
        if title_fontprops is not None:
            ax.set_title(title, fontproperties=title_fontprops, pad=8)
        else:
            ax.set_title(title, fontsize=fontsize_tick + 2, fontweight="bold", pad=8)

    # 白色网格线
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # 数值标注
    thresh = 0.5
    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val:.2f}",
                    ha="center", va="center",
                    fontsize=fontsize_cell,
                    color="white" if val > thresh else "black")


# ─────────────────────────────────────────────────────────────────────────────
# 图1: Composite — 2×2（CASME2, SAMM, SMIC, 合并数据集）
# ─────────────────────────────────────────────────────────────────────────────
def plot_composite(df_comp: pd.DataFrame) -> None:
    # 各子集混淆矩阵
    comp_subsets = {}
    for ds_raw, disp in DATASET_DISPLAY.items():
        sub = df_comp[df_comp["dataset"] == ds_raw]
        if sub.empty:
            print(f"  警告: composite 中未找到数据集 {ds_raw}")
            continue
        comp_subsets[disp] = compute_cm_normalized(sub["y_true"], sub["y_pred"], 3)

    cm_all = compute_cm_normalized(df_comp["y_true"], df_comp["y_pred"], 3)

    # panels: (图序, 标题, 矩阵, 是否用黑体)
    panels = [
        ("(a)", "CASME2",   comp_subsets.get("CASME2"),  False),
        ("(b)", "SAMM",     comp_subsets.get("SAMM"),    False),
        ("(c)", "SMIC",     comp_subsets.get("SMIC"),    False),
        ("(d)", "合并数据集", cm_all,                      True),   # 中文黑体
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 10),
        gridspec_kw={"hspace": 0.30, "wspace": 0.38},
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.90, bottom=0.08)

    for ax, (seq, title, cm_n, use_hei) in zip(axes.flat, panels):
        if cm_n is None:
            ax.axis("off")
            continue
        draw_cm_on_ax(
            ax, cm_n, NAMES_3, title,
            fontsize_tick=10, fontsize_cell=13,
            title_fontprops=HEI if use_hei else None,
            seq=seq,
        )

    out_pdf = DOCS_DIR / "confusion_matrices_composite.pdf"
    out_png = DOCS_DIR / "confusion_matrices_composite.png"
    fig.savefig(str(out_pdf), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 图2: CASME3 — 1×3（3分类、4分类、7分类）
# ─────────────────────────────────────────────────────────────────────────────
def plot_casme3(df_c3_3: pd.DataFrame,
                df_c3_4: pd.DataFrame,
                df_c3_7: pd.DataFrame) -> None:

    cm_3 = compute_cm_normalized(df_c3_3["y_true"], df_c3_3["y_pred"], 3)
    cm_4 = compute_cm_normalized(df_c3_4["y_true"], df_c3_4["y_pred"], 4)
    cm_7 = compute_cm_normalized(df_c3_7["y_true"], df_c3_7["y_pred"], 7)

    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    # 与 composite 保持相同的整体尺寸和风格
    fig = plt.figure(figsize=(11, 10))

    # 外层 2 行：上行放 3/4 分类，下行放 7 分类
    gs_outer = GridSpec(
        2, 1,
        figure=fig,
        hspace=0.30,
        left=0.08, right=0.96,
        top=0.90, bottom=0.08,
    )

    # 上行：3分类 + 4分类（各占半宽，wspace 与 composite 一致）
    gs_top = GridSpecFromSubplotSpec(
        1, 2,
        subplot_spec=gs_outer[0],
        wspace=0.38,
    )
    ax_3 = fig.add_subplot(gs_top[0, 0])
    draw_cm_on_ax(ax_3, cm_3, NAMES_3, "CASME3 3-class",
                  fontsize_tick=10, fontsize_cell=13, seq="(a)")

    ax_4 = fig.add_subplot(gs_top[0, 1])
    draw_cm_on_ax(ax_4, cm_4, NAMES_C3_4, "CASME3 4-class",
                  fontsize_tick=10, fontsize_cell=13, seq="(b)")

    # 下行：7分类横跨整行，通过嵌套 GridSpec 居中，宽度约占 70%（视觉上居中对称）
    # 下行：7分类居中，width_ratios 控制子图宽度（中间列更宽）
    gs_bot = GridSpecFromSubplotSpec(
        1, 3,
        subplot_spec=gs_outer[1],
        wspace=0.0,
        width_ratios=[0.05, 0.70, 0.25],
    )
    ax_empty_l = fig.add_subplot(gs_bot[0, 0])
    ax_empty_l.axis("off")
    ax_7 = fig.add_subplot(gs_bot[0, 1])
    draw_cm_on_ax(ax_7, cm_7, NAMES_C3_7, "CASME3 7-class",
                  fontsize_tick=10, fontsize_cell=13, seq="(c)")
    ax_empty_r = fig.add_subplot(gs_bot[0, 2])
    ax_empty_r.axis("off")

    out_pdf = DOCS_DIR / "confusion_matrices_casme3.pdf"
    out_png = DOCS_DIR / "confusion_matrices_casme3.png"
    fig.savefig(str(out_pdf), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("Loading data...")
    df_comp = pd.read_csv(COMPOSITE_CSV)
    df_c3_3 = pd.read_csv(CASME3_3C_CSV)
    df_c3_4 = pd.read_csv(CASME3_4C_CSV)
    df_c3_7 = pd.read_csv(CASME3_7C_CSV)

    for df in [df_comp, df_c3_3, df_c3_4, df_c3_7]:
        df["y_true"] = df["y_true"].astype(int)
        df["y_pred"] = df["y_pred"].astype(int)

    print("Plotting Figure 1 (Composite)...")
    plot_composite(df_comp)

    print("Plotting Figure 2 (CASME3)...")
    plot_casme3(df_c3_3, df_c3_4, df_c3_7)

    print("Done.")


if __name__ == "__main__":
    main()
