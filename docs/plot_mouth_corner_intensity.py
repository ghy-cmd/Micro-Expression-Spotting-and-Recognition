"""
嘴角上提强度示意图
中文：宋体（Songti SC / STSong / SimSun）
英文：Times New Roman
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties

# ── 字体辅助函数 ──────────────────────────────────────────────────────────────
def _cn_font(size=10, bold=False):
    """宋体：优先 Songti SC → STSong → SimSun"""
    weight = 'bold' if bold else 'normal'
    for name in ['Songti SC', 'STSong', 'SimSun', 'Songti TC', 'AR PL UMing CN']:
        try:
            fp = fm.FontProperties(family=name, size=size, weight=weight)
            if fp.get_name() != 'DejaVu Sans':
                return fp
        except Exception:
            pass
    return fm.FontProperties(family='serif', size=size, weight=weight)

def _en_font(size=10, bold=False):
    """英文：Times New Roman"""
    weight = 'bold' if bold else 'normal'
    return fm.FontProperties(family='Times New Roman', size=size, weight=weight)

# ── 全局绘图参数 ──────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    'axes.unicode_minus': False,
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'axes.linewidth':     0.8,
    'xtick.major.width':  0.8,
    'ytick.major.width':  0.8,
    'lines.linewidth':    2.0,
})

# ── 构造示意曲线数据 ──────────────────────────────────────────────────────────
t = np.linspace(0, 2.0, 1000)

# ── 宏表情：持续 ~2s，峰值约 1.1s，幅度大，上升慢下降慢 ──────────────────────
macro_base = 0.08

def macro_curve(x):
    # sigmoid 上升 + 高斯衰减组合，形成宽平峰形
    rise = 1.0 / (1.0 + np.exp(-5.5 * (x - 0.50)))
    fall = np.exp(-((x - 1.10) ** 2) / (2 * 0.70 ** 2))
    return rise * (fall + 0.06)

_raw_macro = macro_curve(t)
macro_amp  = 0.80
macro = macro_base + (_raw_macro / _raw_macro.max()) * macro_amp

# ── 微表情：与宏表情同款 sigmoid × 高斯 公式，参数更紧凑 ──────────────────────
# 宏表情：sigmoid 中心=0.50s，高斯中心=1.10s，高斯宽=0.70s
# 微表情：sigmoid 中心=0.06s（快速起），高斯中心=0.20s，高斯宽=0.13s（窄峰）
micro_base = macro_base

def micro_curve_fn(x):
    rise = 1.0 / (1.0 + np.exp(-18.0 * (x - 0.06)))   # 更陡的 sigmoid 快速起步
    fall = np.exp(-((x - 0.20) ** 2) / (2 * 0.13 ** 2))  # 窄高斯，峰在 0.20s
    return rise * (fall + 0.03)

# 只在 0~0.5s 计算
t_micro_full = np.linspace(0, 0.50, 500)
_raw_micro   = micro_curve_fn(t_micro_full)
micro_amp    = 0.40   # 幅度
micro_vis    = micro_base + (_raw_micro / _raw_micro.max()) * micro_amp
t_micro      = t_micro_full

# ── 绘图 ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.4, 4.0))
fig.subplots_adjust(left=0.10, right=0.95, top=0.90, bottom=0.14)

# 绘制曲线
ax.plot(t,       macro,     color='#2251CC', linewidth=2.2, label='宏表情')
ax.plot(t_micro, micro_vis, color='#EE8800', linewidth=2.2, label='微表情')

# ── 坐标轴范围 ────────────────────────────────────────────────────────────────
ax.set_xlim(0.0, 2.0)
ax.set_ylim(bottom=0)

# ── x 轴刻度标签：英文字体（Times New Roman） ─────────────────────────────────
ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
for lbl in ax.get_xticklabels():
    lbl.set_fontproperties(_en_font(10))

# ── y 轴：隐藏刻度数字（原图无 y 轴标注），保留轴线
ax.set_yticks([])

# ── 坐标轴标签：中文宋体 ──────────────────────────────────────────────────────
ax.set_xlabel('时间（秒）', fontproperties=_cn_font(11), labelpad=6)

# ── 标题：中文宋体 ────────────────────────────────────────────────────────────
ax.set_title('嘴角上提强度', fontproperties=_cn_font(12), pad=8)

# ── 图例：中文宋体 ────────────────────────────────────────────────────────────
legend = ax.legend(
    loc='upper right',
    prop=_cn_font(10),
    frameon=True,
    framealpha=0.9,
    edgecolor='#CCCCCC',
)

# ── 半开放坐标轴 ──────────────────────────────────────────────────────────────
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ── 无网格（与原图一致） ─────────────────────────────────────────────────────
ax.grid(False)

# ── 保存 ─────────────────────────────────────────────────────────────────────
out_png = 'docs/mouth_corner_intensity.png'
out_pdf = 'docs/mouth_corner_intensity.pdf'
fig.savefig(out_png, dpi=300, bbox_inches='tight')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
print(f'[OK] 已保存：{out_png}')
print(f'[OK] 已保存：{out_pdf}')
plt.show()
