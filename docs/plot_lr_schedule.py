"""
Learning Rate Schedule Visualization
Linear Warmup + Cosine Annealing

Usage:
    python scripts/plot_lr_schedule.py
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.font_manager import FontProperties
import matplotlib.font_manager as fm

# ── 中文宋体字体 ──────────────────────────────────────────────────────────────
# 优先搜索系统内可用的宋体字体
_song_candidates = ["Songti SC", "STSong", "SimSun", "Songti TC",
                    "AR PL UMing CN", "WenQuanYi Bitmap Song"]
_song_name = None
for _name in _song_candidates:
    if any(_name in f.name for f in fm.fontManager.ttflist):
        _song_name = _name
        break
if _song_name is None:          # 回退到 DejaVu Serif
    _song_name = "DejaVu Serif"
HEI = FontProperties(family=_song_name, weight="bold", size=9)

# ── 字体 & 样式 ──────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":  "stix",
    "axes.linewidth":    0.8,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "pdf.fonttype":      42,   # embeddable fonts for IEEE/CVPR
    "ps.fonttype":       42,
})

# ── 超参数 ───────────────────────────────────────────────────────────────────
T_total = 30          # 总 epoch 数
T_warm  = 7           # 预热 epoch 数
eta_0   = 9.5e-4      # 初始（峰值）学习率
eta_min = 9.5e-5      # 最小学习率

# ── 学习率计算 ────────────────────────────────────────────────────────────────
epochs = np.arange(0, T_total + 1)
lr = np.zeros_like(epochs, dtype=float)

for t in epochs:
    if t <= T_warm:                          # 线性预热
        lr[t] = eta_0 * (t / T_warm)
    else:                                    # 余弦退火
        progress = (t - T_warm) / (T_total - T_warm)
        lr[t] = eta_min + 0.5 * (eta_0 - eta_min) * (1 + np.cos(progress * np.pi))

# ── 绘图 ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 2.8))

# 填充区域
ax.fill_between(epochs[:T_warm + 1], lr[:T_warm + 1],
                alpha=0.15, color="#2878B5")
ax.fill_between(epochs[T_warm:], lr[T_warm:],
                alpha=0.10, color="#C82423")

# 预热曲线
ax.plot(epochs[:T_warm + 1], lr[:T_warm + 1],
        color="#2878B5", linewidth=1.8,
        label="线性预热")

# 余弦退火曲线
ax.plot(epochs[T_warm:], lr[T_warm:],
        color="#C82423", linewidth=1.8,
        label="余弦退火")

# 分界虚线
ax.axvline(x=T_warm, color="gray", linestyle="--",
           linewidth=0.9, alpha=0.7)

# 标注关键值
ax.annotate(
    r"$\eta_0 = 9.5\!\times\!10^{-4}$",
    xy=(T_warm, eta_0),
    xytext=(T_warm + 1.2, eta_0 * 1.05),
    fontsize=8,
    arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"),
    color="#333333",
)
ax.annotate(
    r"$\eta_{min} = 9.5\!\times\!10^{-5}$",
    xy=(T_total, eta_min),
    xytext=(T_total - 5, eta_min * 2.5),
    fontsize=8,
    arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"),
    color="#333333",
)

# 预热区间标注
ax.text(T_warm / 2, eta_0 * 0.55, "Warmup\n(7 epochs)",
        ha="center", va="center", fontsize=7.5,
        color="#2878B5", style="italic")

# 轴标签（中文黑体）
ax.set_xlabel("轮次", fontproperties=HEI)
ax.set_ylabel("学习率", fontproperties=HEI)

# y 轴科学计数法
ax.yaxis.set_major_formatter(
    ticker.FuncFormatter(lambda x, _: f"{x*1e4:.1f}" + r"$\times10^{-4}$"
                         if x >= 1e-5 else "0")
)

# 自定义 y 轴刻度
yticks = [0, 2e-4, 4e-4, 6e-4, 8e-4, eta_0]
ax.set_yticks(yticks)
ax.set_yticklabels([f"{v*1e4:.1f}" + r"$\!\times\!10^{-4}$"
                    if v > 0 else "0" for v in yticks], fontsize=7.5)

ax.set_xlim(0, T_total)
ax.set_ylim(-0.3e-4, eta_0 * 1.18)
ax.set_xticks(range(0, T_total + 1, 5))
ax.tick_params(labelsize=8)

ax.legend(loc="upper right", prop=FontProperties(family=_song_name, weight="bold", size=8),
          framealpha=0.85, edgecolor="lightgray")

fig.tight_layout(pad=0.5)

# ── 保存 ─────────────────────────────────────────────────────────────────────
out_pdf = "./docs/lr_schedule.pdf"
out_png = "./docs/lr_schedule.png"
fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
fig.savefig(out_png, dpi=300, bbox_inches="tight")
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
# plt.show()
