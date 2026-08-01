"""
docs/plot_cls_filter_demo.py

示意图：cls 过滤机制说明
左图：峰值区间内积极情绪最高 → 有效 TP
右图：峰值区间内中立情绪最高 → 样本存疑（被过滤）

字体：中文宋体 / 子图序号 Times New Roman
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec

# ────────────────────────────────────────────────────────────────
# 字体辅助函数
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

def _mixed_title(ax, en_prefix, cn_suffix, size=13):
    """(a)/(b) 用 Times New Roman，后面中文用宋体，整体水平居中。"""
    ax.set_title('')
    fig = ax.get_figure()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def _w(t):
        return t.get_window_extent(renderer).width / ax.get_window_extent(renderer).width

    fp_en = _en_font(size, bold=True)
    fp_cn = _cn_font(size, bold=True)

    t0 = ax.text(0, 0, en_prefix, fontproperties=fp_en, alpha=0, transform=ax.transAxes)
    t1 = ax.text(0, 0, cn_suffix, fontproperties=fp_cn, alpha=0, transform=ax.transAxes)
    fig.canvas.draw()
    w0, w1 = _w(t0), _w(t1)
    t0.remove(); t1.remove()

    xs = 0.5 - (w0 + w1) / 2
    kw = dict(transform=ax.transAxes, va='baseline', annotation_clip=False,
              xycoords='axes fraction', textcoords='offset points')
    ax.annotate(en_prefix, xy=(xs,       1.0), xytext=(0, 6), fontproperties=fp_en, **kw)
    ax.annotate(cn_suffix, xy=(xs + w0,  1.0), xytext=(0, 6), fontproperties=fp_cn, **kw)

matplotlib.rcParams.update({
    'axes.unicode_minus': False,
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'font.size':          12,
    'axes.linewidth':     0.7,
    'xtick.major.width':  0.7,
    'ytick.major.width':  0.7,
})

# ── 配色 ──────────────────────────────────────────────────────────────────
COLOR_DET  = "#2C7BB6"
COLOR_POS  = "#1A9641"
COLOR_NEG  = "#D7191C"
COLOR_SUR  = "#FF7F00"
COLOR_OTH  = "#984EA3"
COLOR_NEU  = "#AAAAAA"
COLOR_GT   = "#F0E442"
COLOR_PRED = "#56B4E9"
COLOR_PEAK = COLOR_DET

CLS_LABELS = ['正面情绪', '负面情绪', '惊讶情绪', '其他情绪', '中立情绪']
CLS_COLORS = [COLOR_POS, COLOR_NEG, COLOR_SUR, COLOR_OTH, COLOR_NEU]

# ── 工具函数 ───────────────────────────────────────────────────────────────
def _gaussian(x, mu, sigma, amp=1.0):
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def _softmax(arr):
    e = np.exp(arr - arr.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def make_scene(n=200, det_peak=100, gt_onset=80, gt_offset=130,
               pred_onset=None, pred_offset=None,
               cls_weights=None, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    det = 0.05 + 0.04 * rng.random(n)
    det += _gaussian(t, det_peak, 12, 0.75)
    det = np.clip(det, 0, 1)

    if cls_weights is None:
        cls_weights = [0.4, 0.2, 0.1, 0.1, 0.2]

    # 情绪概率变化与预测区间同步（fallback 到 gt 区间）
    emo_onset  = pred_onset  if pred_onset  is not None else gt_onset
    emo_offset = pred_offset if pred_offset is not None else gt_offset

    logits = np.tile(np.array([0.1, 0.1, 0.1, 0.1, 0.3]), (n, 1))
    for i in range(n):
        if emo_onset <= i <= emo_offset:
            logits[i] = np.array(cls_weights) + rng.random(5) * 0.05
        else:
            logits[i] += rng.random(5) * 0.1

    cls_probs = _softmax(logits)
    return t, det, cls_probs, gt_onset, gt_offset, det_peak


def draw_panel(ax_det, ax_cls, t, det, cls_probs,
               gt_onset, gt_offset, det_peak,
               pred_onset, pred_offset,
               en_prefix, cn_suffix, is_tp=True):

    # ── 背景区间高亮 ──────────────────────────────────────────────
    for ax in [ax_det, ax_cls]:
        ax.axvspan(gt_onset,   gt_offset,   color=COLOR_GT,   alpha=0.25, zorder=0)
        ax.axvspan(pred_onset, pred_offset, color=COLOR_PRED, alpha=0.20, zorder=0)

    # ── 检测置信度曲线 ─────────────────────────────────────────────
    ax_det.plot(t, det, color=COLOR_DET, lw=1.8)
    ax_det.axvline(det_peak, color=COLOR_PEAK, lw=1.4, ls='--', alpha=0.8)
    ax_det.set_ylim(0, 1.05)
    ax_det.set_ylabel('定位概率', fontproperties=_cn_font(11.5), color='black')
    ax_det.tick_params(axis='y', labelcolor='black')
    for lbl in ax_det.get_yticklabels():
        lbl.set_fontproperties(_cn_font(10))
    ax_det.tick_params(axis='x', labelbottom=False)  # 上子图隐藏 x 刻度标签（刻度线保留）

    # 下子图恢复自动刻度（sharex 继承导致为空，需手动重置）
    ax_cls.xaxis.set_major_locator(plt.AutoLocator())
    ax_cls.tick_params(axis='x', labelbottom=True)

    # 子图标题：(a)/(b) Times + 中文宋体，整体居中
    _mixed_title(ax_det, en_prefix, cn_suffix, size=13)

    # ── IoU 计算并标注（两图均 >= 0.5，标绿）────────────────────────
    inter = max(0, min(pred_offset, gt_offset) - max(pred_onset, gt_onset))
    union = max(pred_offset, gt_offset) - min(pred_onset, gt_onset)
    iou   = inter / union if union > 0 else 0.0
    iou_color = '#1A9641'   # 两图均 >= 0.5，统一绿色
    iou_label = f'IoU = {iou:.2f}  (≥ 0.5)'

    # 右上角：有效定位标识
    ax_det.text(0.97, 0.93, '有效定位',
                transform=ax_det.transAxes,
                ha='right', va='top',
                fontproperties=_cn_font(11.5),
                color='#1A9641',
                bbox=dict(boxstyle='round,pad=0.3', fc='white',
                          ec='#1A9641', alpha=0.9))

    ax_det.annotate(
        iou_label,
        xy=(det_peak, det[det_peak]),
        xytext=(det_peak + 16, det[det_peak] - 0.18),
        fontproperties=_cn_font(10.5),
        color=iou_color,
        arrowprops=dict(arrowstyle='->', color=iou_color, lw=1.1),
    )

    # ── 情绪概率曲线 ───────────────────────────────────────────────
    for ci, (c, lbl) in enumerate(zip(CLS_COLORS, CLS_LABELS)):
        ax_cls.plot(t, cls_probs[:, ci], color=c, lw=1.5, label=lbl, alpha=0.85)

    ax_cls.axvline(det_peak, color=COLOR_PEAK, lw=1.4, ls='--', alpha=0.8)
    ax_cls.set_ylim(0, 0.78)
    ax_cls.set_ylabel('识别概率', fontproperties=_cn_font(11.5))
    ax_cls.set_xlabel('帧序号', fontproperties=_cn_font(11.5))

    for lbl in ax_cls.get_yticklabels():
        lbl.set_fontproperties(_cn_font(10))
    for lbl in ax_cls.get_xticklabels():
        lbl.set_fontproperties(_en_font(10))
    ax_det.tick_params(axis='x', which='both', length=3)   # 上子图刻度线保留

    # 标注峰值帧处主导情绪（is_tp=True 去中立后 argmax；is_tp=False 含中立全类 argmax）
    peak_probs = cls_probs[det_peak]
    if is_tp:
        dom_cls = int(peak_probs[:4].argmax())   # 去掉 neutral
    else:
        dom_cls = int(peak_probs.argmax())        # 含 neutral，指向真正最高类
    dom_label  = CLS_LABELS[dom_cls]
    dom_color  = CLS_COLORS[dom_cls]
    ax_cls.annotate(
        dom_label,
        xy=(det_peak, peak_probs[dom_cls]),
        xytext=(det_peak + 14, peak_probs[dom_cls] + 0.06),
        fontproperties=_cn_font(10.5),
        color=dom_color,
        arrowprops=dict(arrowstyle='->', color=dom_color, lw=1.1),
    )

    # 右上角：情绪识别结果标识
    emo_verdict_text  = '有效情绪' if is_tp else '情绪过滤'
    emo_verdict_color = '#1A9641'  if is_tp else '#D7191C'
    ax_cls.text(0.97, 0.93, emo_verdict_text,
                transform=ax_cls.transAxes,
                ha='right', va='top',
                fontproperties=_cn_font(11.5),
                color=emo_verdict_color,
                bbox=dict(boxstyle='round,pad=0.3', fc='white',
                          ec=emo_verdict_color, alpha=0.9))


# ── 主流程 ────────────────────────────────────────────────────────────────
def main(save_path='docs/cls_filter_demo.png'):
    import os
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    # 场景 A：积极情绪主导 → 有效 TP
    # GT 区间偏早，预测区间以峰值对称 ±22
    pred_on_A, pred_off_A = 100 - 22, 100 + 22
    tA, dA, cA, gt_on, gt_off, pk = make_scene(
        det_peak=100, gt_onset=72, gt_offset=118,
        pred_onset=pred_on_A, pred_offset=pred_off_A,
        cls_weights=[1.8, 0.3, 0.2, 0.2, 0.1],
        seed=0,
    )

    # 场景 B：中立情绪主导 → 过滤
    # GT 区间偏晚，预测区间以峰值对称 ±18
    pred_on_B, pred_off_B = 100 - 18, 100 + 18
    tB, dB, cB, gt_onB, gt_offB, pkB = make_scene(
        n=200, det_peak=100, gt_onset=88, gt_offset=138,
        pred_onset=pred_on_B, pred_offset=pred_off_B,
        cls_weights=[0.15, 0.15, 0.10, 0.10, 1.8],
        seed=7,
    )

    # ── 布局 ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(12, 6.5))
    fig.patch.set_facecolor('white')
    gs = GridSpec(2, 2, figure=fig,
                  hspace=0.10, wspace=0.22,
                  top=0.83, bottom=0.14, left=0.07, right=0.97)

    ax_A_det = fig.add_subplot(gs[0, 0])
    ax_A_cls = fig.add_subplot(gs[1, 0], sharex=ax_A_det)
    ax_B_det = fig.add_subplot(gs[0, 1])
    ax_B_cls = fig.add_subplot(gs[1, 1], sharex=ax_B_det)

    draw_panel(ax_A_det, ax_A_cls, tA, dA, cA,
               gt_on, gt_off, pk, pred_on_A, pred_off_A,
               en_prefix='(a) ', cn_suffix='有效样本：区间内有效情绪主导',
               is_tp=True)

    draw_panel(ax_B_det, ax_B_cls, tB, dB, cB,
               gt_onB, gt_offB, pkB, pred_on_B, pred_off_B,
               en_prefix='(b) ', cn_suffix='样本过滤：区间内中立情绪主导',
               is_tp=False)

    # ── 左图下方注释：预测起止区间(Times) + 预测情绪(宋体) ─────────────
    seg_A      = cA[pred_on_A:pred_off_A + 1, :4]
    pred_cls_A = int(seg_A.max(axis=0).argmax())
    pred_emo_A = CLS_LABELS[pred_cls_A]

    # 拼接段：cn1 + en_interval + cn2 + cn_emo，量宽后居中
    cn1  = '预测区间：'
    en_v = f'[{pred_on_A}, {pred_off_A}]'
    cn2  = ' 帧    预测情绪：'
    cn3  = pred_emo_A

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    def _aw(txt, fp):
        t = ax_A_cls.text(0, 0, txt, fontproperties=fp, alpha=0,
                          transform=ax_A_cls.transAxes)
        fig.canvas.draw()
        w = t.get_window_extent(renderer).width / ax_A_cls.get_window_extent(renderer).width
        t.remove()
        return w

    fp_cn9 = _cn_font(11)
    fp_en9 = _en_font(11)
    w1 = _aw(cn1,  fp_cn9)
    w2 = _aw(en_v, fp_en9)
    w3 = _aw(cn2,  fp_cn9)
    w4 = _aw(cn3,  fp_cn9)
    xs = 0.5 - (w1 + w2 + w3 + w4) / 2
    y0 = -0.22
    kw = dict(transform=ax_A_cls.transAxes, va='top',
              annotation_clip=False, color='black',
              xycoords='axes fraction', textcoords='offset points')
    ax_A_cls.annotate(cn1,  xy=(xs,             y0), xytext=(0, 0), fontproperties=fp_cn9, **kw)
    ax_A_cls.annotate(en_v, xy=(xs+w1,          y0), xytext=(0, 0), fontproperties=fp_en9, **kw)
    ax_A_cls.annotate(cn2,  xy=(xs+w1+w2,       y0), xytext=(0, 0), fontproperties=fp_cn9, **kw)
    ax_A_cls.annotate(cn3,  xy=(xs+w1+w2+w3,    y0), xytext=(0, 0), fontproperties=fp_cn9, **kw)

    # ── 右图下方注释：无效预测样本 ─────────────────────────────────────
    ax_B_cls.text(0.5, -0.22, '无效预测样本',
                  transform=ax_B_cls.transAxes,
                  ha='center', va='top',
                  fontproperties=_cn_font(10),
                  color='#D7191C')

    # ── 图例 ──────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=COLOR_GT,   alpha=0.55, label='真实标注区间'),
        mpatches.Patch(color=COLOR_PRED, alpha=0.55, label='预测区间'),
        plt.Line2D([0], [0], color=COLOR_DET,  lw=1.8, label='定位概率'),
        plt.Line2D([0], [0], color=COLOR_PEAK, lw=1.4, ls='--', label='峰值帧'),
    ] + [
        plt.Line2D([0], [0], color=c, lw=1.8, label=lbl)
        for c, lbl in zip(CLS_COLORS, CLS_LABELS)
    ]

    leg = fig.legend(
        handles=legend_handles,
        loc='upper center', ncol=5,
        frameon=True, framealpha=0.95,
        edgecolor='#CCCCCC',
        bbox_to_anchor=(0.5, 0.97),
        prop=_cn_font(10.5),
    )
    for text in leg.get_texts():
        text.set_fontproperties(_cn_font(10.5))

    # 总标题已移除

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'图片已保存: {save_path}')


if __name__ == '__main__':
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else 'docs/cls_filter_demo.png'
    main(save_path=out)
