"""docs/plot_fusion_ablation.py

可视化 Sheet4：自适应加权融合 vs 特征拼接融合
  - 左：雷达图（三指标综合能力）
  - 右：分组柱状图（精确数值对比）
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
    ax.annotate(cn_suffix, xy=(xs + w0, 1.0), xytext=(0, y_offset),     fontproperties=fp_cn,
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
methods  = ["自适应加权融合", "特征拼接融合"]
spot_f1  = [0.2386, 0.1622]
recog_f1 = [0.5850, 0.3158]
strs     = [0.1396, 0.0512]

CLR_AW   = "#4C9BE8"   # 自适应加权融合 - 蓝
CLR_CAT  = "#F07B3F"   # 特征拼接融合   - 橙

# ── 画布：左雷达 + 右柱状 ─────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 6))
fig.patch.set_facecolor("#FFFFFF")

ax_radar = fig.add_axes([0.04, 0.08, 0.42, 0.76], polar=True)
ax_bar   = fig.add_axes([0.54, 0.12, 0.43, 0.78])

# ═════════════════════════════════════════════════════════════════════════════
# ① 雷达图
# ═════════════════════════════════════════════════════════════════════════════
radar_labels = ["定位 F1", "识别 F1", "STRS"]
# 归一化到 [0,1]（以各指标最大值为基准）
max_vals = [max(spot_f1), max(recog_f1), max(strs)]
aw_norm  = [spot_f1[0]/max_vals[0], recog_f1[0]/max_vals[1], strs[0]/max_vals[2]]
cat_norm = [spot_f1[1]/max_vals[0], recog_f1[1]/max_vals[1], strs[1]/max_vals[2]]

N     = len(radar_labels)
theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
# 首尾相连封闭
aw_vals  = aw_norm  + [aw_norm[0]]
cat_vals = cat_norm + [cat_norm[0]]
theta_c  = np.concatenate([theta, [theta[0]]])

# 网格
ax_radar.set_theta_offset(np.pi / 2)
ax_radar.set_theta_direction(-1)
ax_radar.set_rlabel_position(30)
ax_radar.set_ylim(0, 1.15)
ax_radar.set_yticks([0.25, 0.50, 0.75, 1.00])
ax_radar.set_yticklabels(["25%", "50%", "75%", "100%"],
                          fontproperties=_en(11.0), color="#888")
ax_radar.set_xticks(theta)
ax_radar.set_xticklabels([])          # 关掉自动标签，改用手动放置
ax_radar.tick_params(pad=0)
# 手动在固定半径处放标签，所有标签距雷达圆距离完全一致
_label_r = 1.3
for _t, _lbl in zip(theta, radar_labels):
    ax_radar.text(_t, _label_r, _lbl,
                  ha="center", va="center",
                  fontproperties=_cn(15.0))
ax_radar.spines["polar"].set_color("#CCCCCC")
ax_radar.grid(color="#DDDDDD", linestyle="--", linewidth=0.7)

# 填充
ax_radar.fill(theta_c, aw_vals,  alpha=0.25, color=CLR_AW)
ax_radar.fill(theta_c, cat_vals, alpha=0.25, color=CLR_CAT)
ax_radar.plot(theta_c, aw_vals,  color=CLR_AW,  linewidth=2.2,
              marker="o", markersize=6, label="自适应加权融合")
ax_radar.plot(theta_c, cat_vals, color=CLR_CAT, linewidth=2.2,
              marker="s", markersize=6, label="特征拼接融合")

# 顶点数值标注（实际值，非归一化）
raw_vals = [
    [spot_f1[0], recog_f1[0], strs[0]],
    [spot_f1[1], recog_f1[1], strs[1]],
]
offsets = [(0.08, 0.06), (-0.14, 0.06), (-0.10, -0.08)]  # (dr, dtheta-like offset)
for j, (norm_vals, raw, clr) in enumerate(
        zip([aw_norm, cat_norm], raw_vals, [CLR_AW, CLR_CAT])):
    for i, (r, val) in enumerate(zip(norm_vals, raw)):
        _r_offset = 0.10 if i == 0 else 0.13   # 定位F1偏移0.1，其余0.12
        ax_radar.annotate(
            f"{val:.3f}",
            xy=(theta[i], r),
            xytext=(theta[i], r + _r_offset),
            ha="center", va="center",
            fontproperties=_en(11.5, bold=True),
            color=clr,
        )

# 子图标题 (a)
_mixed_title(ax_radar, "(a) ", "综合能力雷达图", y_offset=38)

# ═════════════════════════════════════════════════════════════════════════════
# ② 分组柱状图
# ═════════════════════════════════════════════════════════════════════════════
ax_bar.set_facecolor("#FFFFFF")
for sp in ax_bar.spines.values():
    sp.set_color("#CCCCCC")

metric_labels = ["定位 F1", "识别 F1", "STRS"]
aw_vals_raw  = [spot_f1[0], recog_f1[0], strs[0]]
cat_vals_raw = [spot_f1[1], recog_f1[1], strs[1]]

x = np.arange(3)
w = 0.32

bars_aw  = ax_bar.bar(x + w/2, aw_vals_raw,  width=w, color=CLR_AW,
                      zorder=3, linewidth=0, label="自适应加权融合")
bars_cat = ax_bar.bar(x - w/2, cat_vals_raw, width=w, color=CLR_CAT,
                      zorder=3, linewidth=0, label="特征拼接融合")

# 数值标注 + 提升幅度标注
for i, (av, cv) in enumerate(zip(aw_vals_raw, cat_vals_raw)):
    ax_bar.text(i + w/2, av + 0.008, f"{av:.3f}",
                ha="center", va="bottom", fontproperties=_en(12.5, bold=True),
                color="#1a5fa8")
    ax_bar.text(i - w/2, cv + 0.008, f"{cv:.3f}",
                ha="center", va="bottom", fontproperties=_en(12.5),
                color="#a84a1a")
    # 提升幅度箭头（从 cat 到 aw）
    diff = av - cv                          # 绝对增长值
    top = max(av, cv) + 0.04
    ax_bar.annotate(                        # 左侧竖虚线（起点在数值标注上方，避免重叠）
        "", xy=(i - w/2, cv + 0.030), xytext=(i - w/2, top + 0.006),
        arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.7, linestyle="dashed"),
    )
    ax_bar.annotate(                        # 水平单向箭头 左→右（亮绿色，稍微上移）
        "", xy=(i + w/2, top + 0.006), xytext=(i - w/2, top + 0.006),
        arrowprops=dict(arrowstyle="->", color="#00C853", lw=1.5),
    )
    ax_bar.text(i, top + 0.006 + 0.008, f"+{diff:.3f}",
                ha="center", va="bottom",
                fontproperties=_en(12.0, bold=True), color="#00A040")

ax_bar.set_xticks(x)
ax_bar.set_xticklabels(metric_labels, fontproperties=_cn(15.0))
ax_bar.set_ylabel("指标值", fontproperties=_cn(15.0))
ax_bar.set_ylim(0, 0.85)
ax_bar.yaxis.grid(True, linestyle="--", alpha=0.5, color="#DDDDDD")
ax_bar.set_axisbelow(True)
ax_bar.tick_params(axis="y", labelsize=13)

# 图例
ax_bar.legend(
    [bars_aw, bars_cat],
    ["自适应加权融合", "特征拼接融合"],
    loc="upper right", prop=_cn(14.0),
    framealpha=0.85, edgecolor="#CCCCCC",
)

# 子图标题 (b)
_mixed_title(ax_bar, "(b) ", "各指标精确对比")

out_path = "docs/fusion_ablation.png"
plt.savefig(out_path, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"已保存: {out_path}  (宋体={_song_name})")
