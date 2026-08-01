"""docs/plot_dualtask_ablation.py

可视化 Sheet5：双任务消融实验
  - 左：定位 F1 三组对比（水平条形图，直观显示增减）
  - 右：识别 F1 & STRS 双指标分组柱状图（仅有效行）
  - 英文 Times New Roman，中文宋体
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import matplotlib.patches as mpatches
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Glyph.*missing from font")

# ── 字体配置 ──────────────────────────────────────────────────────────────────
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
    return FontProperties(family=_song_name, size=size,
                          weight="bold" if bold else "normal")

def _en(size=11, bold=False):
    return FontProperties(family="Times New Roman", size=size,
                          weight="bold" if bold else "normal")

def _mixed_title(ax, en_prefix, cn_suffix, size=14, y_offset=10):
    """(a)/(b) 用 Times New Roman 加粗，后面中文宋体，整体居中对齐。"""
    ax.set_title('')
    fig = ax.get_figure()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def _w(t):
        return t.get_window_extent(renderer).width / ax.get_window_extent(renderer).width

    fp_en = _en(size, bold=True)
    fp_cn = _cn(size, bold=True)

    t0 = ax.text(0, 0, en_prefix, fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t1 = ax.text(0, 0, cn_suffix,  fontproperties=fp_cn, alpha=0, transform=ax.transAxes)
    fig.canvas.draw()
    w0, w1 = _w(t0), _w(t1)
    t0.remove(); t1.remove()

    xs = 0.5 - (w0 + w1) / 2
    kw = dict(transform=ax.transAxes, va='baseline', annotation_clip=False,
              xycoords='axes fraction', textcoords='offset points')
    ax.annotate(en_prefix, xy=(xs,      1.0), xytext=(0, y_offset), fontproperties=fp_en,
                color='#333333', **kw)
    ax.annotate(cn_suffix, xy=(xs + w0, 1.0), xytext=(0, y_offset), fontproperties=fp_cn,
                color='#333333', **kw)

matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", _song_name, "DejaVu Serif"],
    "mathtext.fontset":   "stix",
    "axes.linewidth":     0.8,
    "axes.unicode_minus": False,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})

# ── 数据 ──────────────────────────────────────────────────────────────────────
# 三组配置
labels_short = ["双任务优化\n（完整）", "仅定位任务\n（无识别分支）", "双任务优化\n（无中立过滤）"]
spot_f1  = [0.2386,  0.2816,  0.1820]
recog_f1 = [0.5850,  None,    0.4386]
strs     = [0.13958, None,    0.07983]

CLR_FULL   = "#4C9BE8"   # 双任务完整
CLR_SPOT   = "#56C596"   # 仅定位
CLR_NOFILT = "#F07B3F"   # 无中立过滤
COLORS = [CLR_FULL, CLR_SPOT, CLR_NOFILT]

# 基准：双任务完整版
baseline_spot = spot_f1[0]

# ── 画布 ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6),
                                gridspec_kw={"width_ratios": [1.1, 1]})
fig.patch.set_facecolor("#FFFFFF")
fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.18, wspace=0.38)

# ═════════════════════════════════════════════════════════════════════════════
# ① 左图：定位 F1 水平条形图
# ═════════════════════════════════════════════════════════════════════════════
ax1.set_facecolor("#FFFFFF")
for sp in ax1.spines.values():
    sp.set_color("#CCCCCC")

y = np.arange(3)
bar_h = 0.5

bars = ax1.barh(y, spot_f1, height=bar_h, color=COLORS, zorder=3,
                linewidth=0, left=0)

# 基准竖线
ax1.axvline(baseline_spot, color="#4C9BE8", linewidth=1.5,
            linestyle="--", alpha=0.6, zorder=2)

# 数值标注 + 差异标注
for i, (val, bar) in enumerate(zip(spot_f1, bars)):
    diff = val - baseline_spot
    ax1.text(val + 0.004, i, f"{val:.3f}",
             ha="left", va="center",
             fontproperties=_en(12, bold=(i == 0)),
             color=COLORS[i])
    if i != 0:
        sign = "+" if diff >= 0 else ""
        ax1.text(val + 0.004, i - 0.22,
                 f"({sign}{diff:.3f} vs 双任务)",
                 ha="left", va="center",
                 fontproperties=_cn(10), color="#888888")

ax1.set_yticks(y)
ax1.set_yticklabels(labels_short, fontproperties=_cn(13))
# 多行标签居中对齐
for lbl in ax1.get_yticklabels():
    lbl.set_multialignment("center")
ax1.set_xlabel("定位 F1", fontproperties=_cn(14))
ax1.set_xlim(0, max(spot_f1) * 1.38)
ax1.xaxis.grid(True, linestyle="--", alpha=0.4, color="#DDDDDD")
ax1.set_axisbelow(True)
ax1.tick_params(axis="x", labelsize=11)
ax1.invert_yaxis()   # 从上到下：完整→仅定位→无过滤

_mixed_title(ax1, "(a) ", "定位 F1 对比")

# ═════════════════════════════════════════════════════════════════════════════
# ② 右图：识别 F1 & STRS（仅双任务完整 vs 无中立过滤）
# ═════════════════════════════════════════════════════════════════════════════
ax2.set_facecolor("#FFFFFF")
for sp in ax2.spines.values():
    sp.set_color("#CCCCCC")

# 有效行：双任务完整(0) 和 无中立过滤(2)
valid_idx  = [0, 2]
valid_lbls = ["双任务优化\n（完整）", "双任务优化\n（无中立过滤）"]
valid_clrs = [CLR_FULL, CLR_NOFILT]

recog_vals = [recog_f1[i] for i in valid_idx]
strs_vals  = [strs[i]     for i in valid_idx]

x  = np.arange(2)
w  = 0.30

CLR_RECOG = "#7B68EE"
CLR_STRS  = "#F07B3F"

bars_r = ax2.bar(x - w/2, recog_vals, width=w, color=CLR_RECOG,
                 zorder=3, linewidth=0, label="识别 F1")
bars_s = ax2.bar(x + w/2, strs_vals,  width=w, color=CLR_STRS,
                 zorder=3, linewidth=0, label="STRS")

# 数值标注
for i, (rv, sv) in enumerate(zip(recog_vals, strs_vals)):
    ax2.text(i - w/2, rv + 0.010, f"{rv:.3f}",
             ha="center", va="bottom",
             fontproperties=_en(12, bold=(i == 0)), color=CLR_RECOG)
    ax2.text(i + w/2, sv + 0.010, f"{sv:.3f}",
             ha="center", va="bottom",
             fontproperties=_en(12, bold=(i == 0)), color=CLR_STRS)

ax2.set_xticks(x)
ax2.set_xticklabels(valid_lbls, fontproperties=_cn(13))
ax2.set_ylabel("指标值", fontproperties=_cn(14))
ax2.set_ylim(0, 0.88)
ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color="#DDDDDD")
ax2.set_axisbelow(True)
ax2.tick_params(axis="y", labelsize=11)

ax2.legend(
    [bars_r, bars_s],
    ["识别 F1", "STRS"],
    loc="upper right", prop=_cn(12),
    framealpha=0.85, edgecolor="#CCCCCC",
)

_mixed_title(ax2, "(b) ", "识别 F1 & STRS 对比（中立过滤影响）")

# ── 公共 x 轴说明 ──────────────────────────────────────────────────────────────
fig.text(0.5, 0.03,
         "注：仅定位任务配置不产生识别结果，故 (b) 图不含该组",
         ha="center", fontproperties=_cn(11), color="#888888")

out_path = "docs/dualtask_ablation.png"
plt.savefig(out_path, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"已保存: {out_path}  (宋体={_song_name})")
