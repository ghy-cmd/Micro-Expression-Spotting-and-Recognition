"""
消融实验折线图 - 双模态 vs 单模态
学术论文风格：英文字体 Times New Roman，中文字体黑体
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.transforms as transforms
import numpy as np

# ────────────────────────────────────────────────────────────────
# 1. 字体辅助函数
# ────────────────────────────────────────────────────────────────
def _cn_font(size=10, bold=False):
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
    weight = 'bold' if bold else 'normal'
    return fm.FontProperties(family='Times New Roman', size=size, weight=weight)

matplotlib.rcParams.update({
    'axes.unicode_minus': False,
    'figure.dpi':         300,
    'savefig.dpi':        300,
    'font.size':          10,
    'axes.linewidth':     0.8,
    'xtick.major.width':  0.8,
    'ytick.major.width':  0.8,
    'lines.linewidth':    1.5,
    'lines.markersize':   6,
})

# ────────────────────────────────────────────────────────────────
# 2. 读取数据
# ────────────────────────────────────────────────────────────────
df = pd.read_excel('docs/工作簿2.xlsx', sheet_name='Sheet2', header=0)
df.columns = [
    'config',
    'composite_uf1', 'composite_uar',
    'casme2_uf1',    'casme2_uar',
    'samm_uf1',      'samm_uar',
    'smic_uf1',      'smic_uar',
]

row_labels = {
    '人脸模态': '人脸模态',
    '光流模态': '光流模态',
    '双模态':   '双模态（本文）',
}
df['config_label'] = df['config'].map(row_labels)

# ────────────────────────────────────────────────────────────────
# 3. 图表配置
# ────────────────────────────────────────────────────────────────
datasets = ['合并数据集', 'CASME II', 'SAMM', 'SMIC']
uf1_cols = ['composite_uf1', 'casme2_uf1', 'samm_uf1', 'smic_uf1']
uar_cols = ['composite_uar', 'casme2_uar', 'samm_uar', 'smic_uar']

styles = {
    '人脸模态':       dict(color='#4878D0', marker='o', linestyle='--', zorder=3),
    '光流模态':       dict(color='#EE854A', marker='s', linestyle='-.', zorder=3),
    '双模态（本文）': dict(color='#6ACC65', marker='^', linestyle='-',  zorder=4),
}

x = np.arange(len(datasets))


# ────────────────────────────────────────────────────────────────
# 辅助：在子图顶部绘制中英文混合标题
#   格式："各模态消融对比（UF1）"
#   中文"各模态消融对比（" + 英文 metric + 中文"）"
# ────────────────────────────────────────────────────────────────
def _mixed_title(ax, cn_prefix, en_middle, cn_suffix, size=10.5, en_prefix=''):
    """四段排版：en_prefix[Times] + cn_prefix[黑体] + en_middle[Times] + cn_suffix[黑体]
    en_prefix 用于渲染 (a)/(b) 等图序（Times New Roman）。
    """
    # 先清空默认 title
    ax.set_title('')

    # 获取 axes 在 figure 中的中心 x（axes fraction 0.5 → data transform）
    # 使用 'axes fraction' 坐标系：(0.5, 1) 即子图顶部中央，offset points 向上
    y_pos = 1.0   # axes fraction y（顶部）
    pad_pts = 6   # 距离顶部的像素偏移

    # 四段文字的字体
    fp_cn = _cn_font(size)
    fp_en = _en_font(size)

    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer()

    # 辅助：把 text 对象的宽度转换为 axes fraction
    def _text_width_frac(txt_obj):
        bbox = txt_obj.get_window_extent(renderer=renderer)
        ax_bbox = ax.get_window_extent(renderer=renderer)
        return bbox.width / ax_bbox.width

    # 临时绘制四段（不可见），测量宽度
    t0 = ax.text(0, 0, en_prefix, fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t1 = ax.text(0, 0, cn_prefix, fontproperties=fp_cn, alpha=0, transform=ax.transAxes)
    t2 = ax.text(0, 0, en_middle, fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t3 = ax.text(0, 0, cn_suffix, fontproperties=fp_cn, alpha=0, transform=ax.transAxes)

    fig.canvas.draw()  # 触发渲染以获取真实 bbox

    w0 = _text_width_frac(t0)
    w1 = _text_width_frac(t1)
    w2 = _text_width_frac(t2)
    w3 = _text_width_frac(t3)

    # 移除临时文字
    t0.remove(); t1.remove(); t2.remove(); t3.remove()

    total_w = w0 + w1 + w2 + w3
    x_start = 0.5 - total_w / 2   # axes fraction，使整体居中

    y_frac  = 1.0
    offset  = pad_pts  # points，向上偏移

    kw = dict(
        transform=ax.transAxes,
        va='baseline',
        annotation_clip=False,
        xycoords='axes fraction',
        textcoords='offset points',
    )

    ax.annotate(en_prefix, xy=(x_start,              y_frac), xytext=(0, offset), fontproperties=fp_en, **kw)
    ax.annotate(cn_prefix, xy=(x_start + w0,          y_frac), xytext=(0, offset), fontproperties=fp_cn, **kw)
    ax.annotate(en_middle, xy=(x_start + w0 + w1,     y_frac), xytext=(0, offset), fontproperties=fp_en, **kw)
    ax.annotate(cn_suffix, xy=(x_start + w0 + w1 + w2, y_frac), xytext=(0, offset), fontproperties=fp_cn, **kw)


# ────────────────────────────────────────────────────────────────
# 4. 绘图
#    图例移到图外底部（fig.legend），底部留出足够空间
# ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(
    1, 2,
    figsize=(7.2, 3.6),
    sharey=False,
    gridspec_kw={'wspace': 0.40},
)
# bottom=0.26 为图例 + x轴标题留空间；top=0.88 为子图标题留空间
fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.26)

metric_info = [
    ('UF1', uf1_cols, axes[0], '(a)'),
    ('UAR', uar_cols, axes[1], '(b)'),
]

for metric_name, cols, ax, subfig_label in metric_info:
    # ── 绘制折线 ──
    for _, row in df.iterrows():
        label  = row['config_label']
        values = [row[c] for c in cols]
        st     = styles[label]
        is_dual = (label == '双模态（本文）')
        lw = 2.0 if is_dual else 1.5

        ax.plot(
            x, values,
            label=label,
            color=st['color'],
            marker=st['marker'],
            linestyle=st['linestyle'],
            linewidth=lw,
            markersize=6 if is_dual else 5,
            zorder=st['zorder'],
        )

        # 双模态数值标注
        if is_dual:
            for xi, v in zip(x, values):
                ax.annotate(
                    f'{v:.3f}',
                    xy=(xi, v),
                    xytext=(0, 6),
                    textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=7.5,
                    fontweight='bold',
                    color=st['color'],
                    fontfamily='Times New Roman',
                )

    # 双模态淡绿色光晕
    dual_row  = df[df['config_label'] == '双模态（本文）'].iloc[0]
    dual_vals = [dual_row[c] for c in cols]
    ax.fill_between(
        x,
        [v - 0.002 for v in dual_vals],
        [v + 0.002 for v in dual_vals],
        alpha=0.15, color='#6ACC65',
    )

    # ── y 轴范围 ──
    all_vals_flat = [row[c] for _, row in df.iterrows() for c in cols]
    y_min = min(all_vals_flat) - 0.015
    y_max = max(all_vals_flat) + 0.030
    ax.set_ylim(y_min, y_max)

    # ── x 轴刻度标签（混合字体，统一偏移对齐） ──
    ax.set_xticks(x)
    ax.tick_params(axis='x', pad=4)
    tick_labels = ax.set_xticklabels(datasets)
    for lbl, dname in zip(tick_labels, datasets):
        is_cn = any('\u4e00' <= c <= '\u9fff' for c in dname)
        lbl.set_fontproperties(_cn_font(8.5) if is_cn else _en_font(8.5))
        lbl.set_va('top')
        # 宋体 ascender 偏高，向上平移补偿，使中英文视觉顶部齐平
        if is_cn:
            lbl.set_transform(
                lbl.get_transform() +
                matplotlib.transforms.ScaledTranslation(0, 1/72, ax.figure.dpi_scale_trans)
            )

    # ── y 轴刻度标签 ──
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
    ax.tick_params(axis='y', labelsize=8.5)
    for lbl in ax.get_yticklabels():
        lbl.set_fontproperties(_en_font(8.5))

    # ── 网格 ──
    ax.grid(True, axis='y', linestyle='--', linewidth=0.5, alpha=0.6, color='gray')
    ax.set_axisbelow(True)

    # ── 坐标轴标题 ──
    ax.set_xlabel('数据集', fontproperties=_cn_font(10), labelpad=6)
    ax.set_ylabel(metric_name, fontproperties=_en_font(10))

    # ── 半开放坐标轴 ──
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── 子图标题（中英文混合字体）──
    # "各模态消融对比（" [黑体] + metric_name [Times] + "）" [黑体]
    _mixed_title(ax, '单双模态对比 ', metric_name, '', size=10.5, en_prefix=f'{subfig_label} ')

# ────────────────────────────────────────────────────────────────
# 5. 图例：放在图外底部，共享，不遮挡任何曲线
# ────────────────────────────────────────────────────────────────
handles, labels_leg = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels_leg,
    loc='lower center',
    ncol=3,
    frameon=True,
    framealpha=0.95,
    edgecolor='#AAAAAA',
    bbox_to_anchor=(0.5, 0.01),   # figure fraction，紧贴底部
    prop=_cn_font(8.5),
    handlelength=2.2,
    columnspacing=1.2,
    borderpad=0.6,
)

# ────────────────────────────────────────────────────────────────
# 6. 保存
# ────────────────────────────────────────────────────────────────
out_pdf = 'docs/ablation_line_bimodal.pdf'
out_png = 'docs/ablation_line_bimodal.png'
fig.savefig(out_pdf, bbox_inches='tight', format='pdf')
fig.savefig(out_png, bbox_inches='tight', format='png')

print(f'[OK] 已保存：{out_pdf}')
print(f'[OK] 已保存：{out_png}')
plt.show()
