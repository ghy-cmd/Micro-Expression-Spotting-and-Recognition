"""
消融实验柱状图 - 引导策略对比
学术论文风格：英文字体 Times New Roman，中文字体黑体
配色采用 Okabe-Ito 色板（Science/eLife 推荐，色盲友好）
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.ticker
import matplotlib.font_manager as fm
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
    'axes.linewidth':     0.7,
    'xtick.major.width':  0.7,
    'ytick.major.width':  0.7,
})

# ────────────────────────────────────────────────────────────────
# 2. 读取数据
# ────────────────────────────────────────────────────────────────
df = pd.read_excel('docs/工作簿2.xlsx', sheet_name='Sheet1', header=0)
df.columns = [
    'config',
    'composite_uf1', 'composite_uar',
    'casme2_uf1',    'casme2_uar',
    'samm_uf1',      'samm_uar',
    'smic_uf1',      'smic_uar',
]
config_labels = {
    '不引导':      '不引导',
    '人脸引导光流': '人脸引导光流',
    '光流引导人脸': '光流引导人脸',
    '双向引导':    '双向引导（本文）',
}
df['config_label'] = df['config'].map(config_labels).fillna(df['config'])

# ────────────────────────────────────────────────────────────────
# 3. 配色 —— 方案 C 同色系蓝（由浅到深，本文方法最深最突出）
# ────────────────────────────────────────────────────────────────
FILL   = ['#C8DCF0', '#90B8E0', '#4A88C8', '#1A4E8C']
EDGE   = ['#90B8E0', '#4A88C8', '#1A4E8C', '#0A2850']
EWIDTH = [0.6,       0.6,       0.6,       0.9      ]
# 本文方法数值标注颜色
ANNOT_COLOR = '#0A2850'

datasets = ['合并数据集', 'CASME II', 'SAMM', 'SMIC']
uf1_cols = ['composite_uf1', 'casme2_uf1', 'samm_uf1', 'smic_uf1']
uar_cols = ['composite_uar', 'casme2_uar', 'samm_uar', 'smic_uar']

n_configs  = len(df)
n_datasets = len(datasets)
bar_w = 0.17
x     = np.arange(n_datasets)

# ────────────────────────────────────────────────────────────────
# 辅助：子图标题中英混合字体
# ────────────────────────────────────────────────────────────────
def _mixed_title(ax, cn_prefix, en_middle, cn_suffix, size=10.5, en_prefix=''):
    """四段排版：en_prefix[Times] + cn_prefix[黑体] + en_middle[Times] + cn_suffix[黑体]
    en_prefix 用于渲染 (a)/(b) 等图序（Times New Roman）。
    """
    ax.set_title('')
    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer()

    def _w(t):
        return t.get_window_extent(renderer).width / ax.get_window_extent(renderer).width

    fp_cn, fp_en = _cn_font(size), _en_font(size)
    t0 = ax.text(0, 0, en_prefix,  fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t1 = ax.text(0, 0, cn_prefix,  fontproperties=fp_cn, alpha=0, transform=ax.transAxes)
    t2 = ax.text(0, 0, en_middle,  fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t3 = ax.text(0, 0, cn_suffix,  fontproperties=fp_cn, alpha=0, transform=ax.transAxes)
    fig.canvas.draw()
    w0, w1, w2, w3 = _w(t0), _w(t1), _w(t2), _w(t3)
    t0.remove(); t1.remove(); t2.remove(); t3.remove()

    xs = 0.5 - (w0 + w1 + w2 + w3) / 2
    kw = dict(transform=ax.transAxes, va='baseline', annotation_clip=False,
              xycoords='axes fraction', textcoords='offset points')
    ax.annotate(en_prefix, xy=(xs,              1.0), xytext=(0, 6), fontproperties=fp_en, **kw)
    ax.annotate(cn_prefix, xy=(xs+w0,           1.0), xytext=(0, 6), fontproperties=fp_cn, **kw)
    ax.annotate(en_middle, xy=(xs+w0+w1,        1.0), xytext=(0, 6), fontproperties=fp_en, **kw)
    ax.annotate(cn_suffix, xy=(xs+w0+w1+w2,     1.0), xytext=(0, 6), fontproperties=fp_cn, **kw)

# ────────────────────────────────────────────────────────────────
# 4. 绘图
# ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5),
                         sharey=False, gridspec_kw={'wspace': 0.38})
fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.16)

for (metric_name, cols, ax), subfig_label in zip(
        [('UF1', uf1_cols, axes[0]),
         ('UAR', uar_cols, axes[1])],
        ['(a)', '(b)']):
    all_vals = []

    for i, (_, row) in enumerate(df.iterrows()):
        label   = row['config_label']
        values  = [row[c] for c in cols]
        all_vals.extend(values)
        is_best = (label == '双向引导（本文）')
        offset  = (i - (n_configs - 1) / 2) * bar_w

        bars = ax.bar(
            x + offset, values,
            width=bar_w * 0.88,
            color=FILL[i],
            edgecolor=EDGE[i],
            linewidth=EWIDTH[i],
            label=label,
            zorder=3,
        )

        # 本文方法在柱顶标注数值
        if is_best:
            for rect, v in zip(bars, values):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + 0.003,
                    f'{v:.3f}',
                    ha='center', va='bottom',
                    fontsize=6.2, fontweight='bold',
                    rotation=90,
                    color=ANNOT_COLOR,
                    fontfamily='Times New Roman',
                )

    # y 轴范围
    y_min = min(all_vals) - 0.012
    y_max = max(all_vals) + 0.052
    ax.set_ylim(y_min, y_max)

    # x 轴标签（中英文混合字体，统一偏移对齐）
    ax.set_xticks(x)
    ax.tick_params(axis='x', pad=4, length=3, labelbottom=True)
    for lbl, name in zip(ax.set_xticklabels(datasets), datasets):
        is_cn = any('\u4e00' <= c <= '\u9fff' for c in name)
        lbl.set_fontproperties(_cn_font(8.5) if is_cn else _en_font(8.5))
        lbl.set_va('top')
        # 宋体 ascender 偏高，向上平移补偿，使中英文视觉顶部齐平
        if is_cn:
            lbl.set_transform(
                lbl.get_transform() +
                matplotlib.transforms.ScaledTranslation(0, 1/72, ax.figure.dpi_scale_trans)
            )

    # y 轴标签
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
    ax.tick_params(axis='y', labelsize=8.5, length=3)
    for lbl in ax.get_yticklabels():
        lbl.set_fontproperties(_en_font(8.5))

    # 极淡横向辅助线
    ax.grid(True, axis='y', linestyle='--', linewidth=0.4, alpha=0.22, color='#555555')
    ax.set_axisbelow(True)

    # 坐标轴标题
    ax.set_xlabel('数据集', fontproperties=_cn_font(10), labelpad=6)
    ax.set_ylabel(metric_name, fontproperties=_en_font(10))

    # 半开放边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.7)
    ax.spines['bottom'].set_linewidth(0.7)

    # 子图标题（中英混合字体）
    _mixed_title(ax, '引导策略对比 ', metric_name, '', size=10.5, en_prefix=f'{subfig_label} ')

    # 图例：右上角，无边框，小字号
    ax.legend(
        loc='upper right',
        bbox_to_anchor=(1.0, 1.0),
        borderaxespad=0.2,
        frameon=False,
        prop=_cn_font(6.5),
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.3,
    )

# ────────────────────────────────────────────────────────────────
# 5. 保存
# ────────────────────────────────────────────────────────────────
out_pdf = 'docs/ablation_bar.pdf'
out_png = 'docs/ablation_bar.png'
fig.savefig(out_pdf, bbox_inches='tight', format='pdf')
fig.savefig(out_png, bbox_inches='tight', format='png')
print(f'[OK] 已保存：{out_pdf}')
print(f'[OK] 已保存：{out_png}')
plt.show()
