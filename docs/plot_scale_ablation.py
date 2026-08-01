"""docs/plot_scale_ablation.py

可视化 Sheet3：不同时间尺度下的消融实验结果
  - 定位 F1 / 识别 F1 / STRS 三指标
  - 英文 Times New Roman，中文宋体
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Glyph.*missing from font")

# ── 字体配置（与 plot_lr_schedule.py 保持一致）────────────────────────────────
_song_candidates = ["Songti SC", "STSong", "SimSun", "Songti TC",
                    "AR PL UMing CN", "WenQuanYi Bitmap Song"]
_song_name = None
for _name in _song_candidates:
    if any(_name in f.name for f in fm.fontManager.ttflist):
        _song_name = _name
        break
if _song_name is None:
    _song_name = "DejaVu Serif"

def _cn(size=11, bold=False):
    """返回宋体 FontProperties。"""
    weight = "bold" if bold else "normal"
    return FontProperties(family=_song_name, size=size, weight=weight)

def _en(size=11, bold=False):
    """返回 Times New Roman FontProperties。"""
    weight = "bold" if bold else "normal"
    return FontProperties(family="Times New Roman", size=size, weight=weight)

matplotlib.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", _song_name, "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth":   0.8,
    "xtick.direction":  "in",
    "ytick.direction":  "in",
    "axes.unicode_minus": False,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

def _mixed_title(ax, en_prefix, cn_suffix, size=14):
    """(a)/(b) 用 Times New Roman 加粗，后面中文用宋体，整体居中对齐。"""
    ax.set_title('')
    fig = ax.get_figure()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def _w(t):
        return t.get_window_extent(renderer).width / ax.get_window_extent(renderer).width

    fp_en = _en(size, bold=True)
    fp_cn = _cn(size, bold=True)

    # 先隐形测量两段文字各自宽度
    t0 = ax.text(0, 0, en_prefix, fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t1 = ax.text(0, 0, cn_suffix,  fontproperties=fp_cn, alpha=0, transform=ax.transAxes)
    fig.canvas.draw()
    w0, w1 = _w(t0), _w(t1)
    t0.remove(); t1.remove()

    # 居中放置两段文字
    # en_offset_pts：英文字符（Times New Roman）baseline 比宋体低，额外向上补偿
    xs = 0.5 - (w0 + w1) / 2
    kw = dict(transform=ax.transAxes, va='baseline', annotation_clip=False,
              xycoords='axes fraction', textcoords='offset points')
    ax.annotate(en_prefix, xy=(xs,      1.0), xytext=(0, 7), fontproperties=fp_en,
                color='#333333', **kw)
    ax.annotate(cn_suffix, xy=(xs + w0, 1.0), xytext=(0, 6), fontproperties=fp_cn,
                color='#333333', **kw)


# x 轴标签：英文（尺度数字用 Times），说明用宋体
configs_en = [
    "0.1 s",
    "0.2 s",
    "0.4 s",
    "0.8 s",
    "0.1+0.2\n+0.4+0.8 s",
    "0.2+0.4\n+0.8+1.2 s",
    "0.025+0.1\n+0.2+0.4 s",
]
# 对应中文说明（用于图例/注释）
best_cn = "（最优）"

spot_f1  = [0.1629, 0.1912, 0.1735, 0.1446, 0.1837, 0.2041, 0.2386]
recog_f1 = [0.4697, 0.5674, 0.5238, 0.6222, 0.4088, 0.5547, 0.5850]
strs     = [0.0765, 0.1085, 0.0909, 0.0900, 0.0751, 0.1132, 0.1396]

n        = len(configs_en)
x        = np.arange(n)
best_idx = 6

# ── 颜色方案 ──────────────────────────────────────────────────────────────────
CLR_SPOT  = "#4C9BE8"
CLR_RECOG = "#56C596"
CLR_STRS  = "#F07B3F"
CLR_BEST  = "#FFD700"

# ── 画布：上方双柱状图 + 下方折线图（无整图标题）────────────────────────────
fig = plt.figure(figsize=(13, 9))
fig.patch.set_facecolor("#FFFFFF")

gs  = fig.add_gridspec(5, 1, hspace=0.3, top=0.95, bottom=0.09,
                       height_ratios=[1.1, 1.1, 0.01, 1, 1])
ax1 = fig.add_subplot(gs[0:2, 0])
ax2 = fig.add_subplot(gs[3:5, 0])

# ─────────────────────────────────────────────────────────────────────────────
# ① 上图：定位 F1 + 识别 F1
# ─────────────────────────────────────────────────────────────────────────────
ax1.set_facecolor("#FFFFFF")
for sp in ax1.spines.values():
    sp.set_color("#CCCCCC")

w           = 0.35
bars_spot   = ax1.bar(x - w/2, spot_f1,  width=w, color=CLR_SPOT,  zorder=3, linewidth=0)
bars_recog  = ax1.bar(x + w/2, recog_f1, width=w, color=CLR_RECOG, zorder=3, linewidth=0)

# 最优高亮背景
ax1.axvspan(best_idx - 0.55, best_idx + 0.55, alpha=0.12, color=CLR_BEST, zorder=0)

# 数值标注（Times New Roman，最优加粗）
for i, (sv, rv) in enumerate(zip(spot_f1, recog_f1)):
    fw = "bold" if i == best_idx else "normal"
    ax1.text(i - w/2, sv + 0.008, f"{sv:.3f}", ha="center", va="bottom",
             fontproperties=_en(11.5, bold=(i == best_idx)))
    ax1.text(i + w/2, rv + 0.008, f"{rv:.3f}", ha="center", va="bottom",
             fontproperties=_en(11.5, bold=(i == best_idx)))

# x 轴刻度：数字/字母用 Times New Roman
ax1.set_xticks(x)
ax1.set_xticklabels(configs_en, fontproperties=_en(12.5))

# y 轴标签：中文宋体
ax1.set_ylabel("F1 分值", fontproperties=_cn(15.0))
ax1.set_ylim(0, 0.88)
ax1.yaxis.grid(True, linestyle="--", alpha=0.5, color="#DDDDDD")
ax1.set_axisbelow(True)
ax1.tick_params(axis="y", labelsize=14)

# 子图标题：(a) Times New Roman + 中文宋体
_mixed_title(ax1, "(a) ", "定位 F1 与识别 F1 在不同时间尺度配置下的对比")

# 图例：中文宋体
ax1.legend(
    [bars_spot, bars_recog],
    ["定位 F1", "识别 F1"],
    loc="upper left",
    prop=_cn(12.0),
    framealpha=0.85,
    edgecolor="#CCCCCC",
)

# ─────────────────────────────────────────────────────────────────────────────
# ② 下图：STRS 折线
# ─────────────────────────────────────────────────────────────────────────────
ax2.set_facecolor("#FFFFFF")
for sp in ax2.spines.values():
    sp.set_color("#CCCCCC")

ax2.plot(x, strs, color=CLR_STRS, marker="o", linewidth=2.2,
         markersize=8, zorder=4)
ax2.fill_between(x, strs, alpha=0.15, color=CLR_STRS)

# 最优高亮
ax2.axvspan(best_idx - 0.45, best_idx + 0.45, alpha=0.12, color=CLR_BEST, zorder=0)
ax2.scatter([best_idx], [strs[best_idx]], s=120, color=CLR_BEST,
            edgecolors=CLR_STRS, linewidth=1.8, zorder=5)

# 最优列标注（在 b 子图标注）——抬到足够高避免与数值重叠
ax2.annotate("", xy=(best_idx, strs[best_idx] + 0.012),
             xytext=(best_idx, strs[best_idx] + 0.025),
             arrowprops=dict(arrowstyle="-|>", color="#B8860B", lw=1.5))
ax2.text(best_idx, strs[best_idx] + 0.026, "★ 最优配置", ha="center", va="bottom",
         fontproperties=_cn(14.0, bold=True), color="#B8860B")

# 数值标注（Times）
for i, sv in enumerate(strs):
    dy = 0.005
    ax2.text(i, sv + dy, f"{sv:.3f}", ha="center", va="bottom",
             fontproperties=_en(11.5, bold=(i == best_idx)), color="#b85c00")

# 最大值水平参考线
ax2.axhline(max(strs), color=CLR_STRS, linestyle="--", alpha=0.45, linewidth=1.2)

ax2.set_xticks(x)
ax2.set_xticklabels(configs_en, fontproperties=_en(12.5))
ax2.set_ylabel("STRS", fontproperties=_en(15.0))
ax2.set_ylim(0.04, max(strs) * 1.30)
ax2.yaxis.grid(True, linestyle="--", alpha=0.5, color="#DDDDDD")
ax2.set_axisbelow(True)
ax2.tick_params(axis="y", labelsize=14)

# 子图标题：(b) Times New Roman + 中文宋体
_mixed_title(ax2, "(b) ", "STRS（定位 F1 × 识别 F1 联合指标）")

ax2.legend(
    [plt.Line2D([0], [0], color=CLR_STRS, linewidth=2, marker="o", markersize=7)],
    ["STRS"],
    loc="upper left",
    prop=_en(12.0),
    framealpha=0.85,
    edgecolor="#CCCCCC",
)

# ── 共用 x 轴标签：宋体 ──────────────────────────────────────────────────────
fig.text(0.5, 0.02, "时间尺度配置（秒）",
         ha="center", fontproperties=_cn(15.0), color="#555")

out_path = "docs/scale_ablation.png"
plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"已保存: {out_path}  (宋体={_song_name})")
