"""
光流算法对比可视化
==================
对指定样本分别用 TVL1 和 Farneback 算法计算光流，拼成汇总图用于论文展示。

每行 4 列：
  起始帧 | 顶点帧 | TVL1 光流 | Farneback 光流

选定样本：
  EP03_02f  (CASME II, sub02)
  s3_po_10  (SMIC,     s3)
  018_3_1   (SAMM,     018)

Usage:
    cd /path/to/micro-expression
    conda run -n pytorch python docs/plot_flow_comparison.py \
        [--output docs/flow_comparison.jpg]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.utils.optical_flow import OpticalFlowExtractor

# ── 字体路径（文件系统直查，宋体+Times New Roman）─────────────────────────────
_cn_font_path:    str | None = None
_times_font_path: str | None = None

for _p in [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Songti.ttc",
    "/Library/Fonts/Microsoft/SimSun.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
]:
    if Path(_p).exists():
        _cn_font_path = _p
        break

for _p in [
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/Library/Fonts/Times New Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
]:
    if Path(_p).exists():
        _times_font_path = _p
        break

if _cn_font_path is None:
    for _f in fm.fontManager.ttflist:
        if any(n in _f.name for n in ["Songti", "STSong", "SimSun"]):
            _cn_font_path = _f.fname
            break

if _times_font_path is None:
    for _f in fm.fontManager.ttflist:
        if "Times New Roman" in _f.name:
            _times_font_path = _f.fname
            break


# ── 混合字体工具函数（同 gradcam_selected.py）─────────────────────────────────
def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or
            0xF900 <= cp <= 0xFAFF or 0x3000 <= cp <= 0x303F)


def _split_mixed(text: str) -> list[tuple[str, bool]]:
    if not text:
        return []
    segments: list[tuple[str, bool]] = []
    cur, cur_cn = text[0], _is_cjk(text[0])
    for ch in text[1:]:
        cn = _is_cjk(ch)
        if cn == cur_cn:
            cur += ch
        else:
            segments.append((cur, cur_cn))
            cur, cur_cn = ch, cn
    segments.append((cur, cur_cn))
    return segments


def _mixed_textwidth(draw, text, font_cn, font_en) -> int:
    return sum(
        int(draw.textlength(seg, font=font_cn if is_cn else font_en))
        for seg, is_cn in _split_mixed(text)
    )


def _draw_mixed_text_baseline(draw, x, baseline_y, text, font_cn, font_en,
                               fill=(30, 30, 30)) -> int:
    for seg, is_cn in _split_mixed(text):
        font = font_cn if is_cn else font_en
        draw.text((x, baseline_y), seg, font=font, fill=fill, anchor="ls")
        x += int(draw.textlength(seg, font=font))
    return x


def _draw_mixed_text(draw, x, y, text, font_cn, font_en,
                     fill=(30, 30, 30)) -> int:
    """左上角对齐逐段绘制混合字体文字（与 gradcam_selected.py 一致）。"""
    for seg, is_cn in _split_mixed(text):
        font = font_cn if is_cn else font_en
        draw.text((x, y), seg, font=font, fill=fill)
        x += int(draw.textlength(seg, font=font))
    return x


def make_header(titles: list[str], total_w: int, bar_h: int = 40,
                font_size: int = 18,
                seq_labels: list[str] | None = None) -> np.ndarray:
    """渲染列标题栏：图序 Times NR + 标题 宋体/Times 混合。"""
    img_pil = Image.new("RGB", (total_w, bar_h), (255, 255, 255))
    draw    = ImageDraw.Draw(img_pil)

    try:
        font_cn = ImageFont.truetype(_cn_font_path, font_size) if _cn_font_path \
                  else ImageFont.load_default()
    except Exception:
        font_cn = ImageFont.load_default()
    try:
        font_en = ImageFont.truetype(_times_font_path, font_size) if _times_font_path \
                  else font_cn
    except Exception:
        font_en = font_cn

    col_w = total_w // len(titles)
    # baseline y：以宋体 ascent 垂直居中
    ref_bbox   = draw.textbbox((0, 0), "中A", font=font_cn, anchor="ls")
    ascent_cn  = -ref_bbox[1]
    cap_h_cn   = draw.textbbox((0, 0), "中", font=font_cn, anchor="ls")[3]
    baseline_y = (bar_h + ascent_cn - cap_h_cn) // 2 + cap_h_cn

    for ci, t in enumerate(titles):
        seq   = (seq_labels[ci] + " ") if seq_labels else ""
        w_seq = int(draw.textlength(seq, font=font_en)) if seq else 0
        w_ttl = _mixed_textwidth(draw, t, font_cn, font_en)
        x_start = ci * col_w + (col_w - w_seq - w_ttl) // 2

        if seq:
            draw.text((x_start, baseline_y), seq, font=font_en,
                      fill=(30, 30, 30), anchor="ls")
        _draw_mixed_text_baseline(draw, x_start + w_seq, baseline_y,
                                  t, font_cn, font_en)

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def make_row_label(text: str, h: int, w: int = 36,
                   font_size: int = 14) -> np.ndarray:
    """渲染行左侧竖排样本标签（宋体/Times 混合）。"""
    img_pil = Image.new("RGB", (h, w), (255, 255, 255))   # 先横向，最后旋转
    draw    = ImageDraw.Draw(img_pil)
    try:
        font_cn = ImageFont.truetype(_cn_font_path, font_size) if _cn_font_path \
                  else ImageFont.load_default()
    except Exception:
        font_cn = ImageFont.load_default()
    try:
        font_en = ImageFont.truetype(_times_font_path, font_size) if _times_font_path \
                  else font_cn
    except Exception:
        font_en = font_cn

    tw = _mixed_textwidth(draw, text, font_cn, font_en)
    ref   = draw.textbbox((0, 0), "中A", font=font_cn, anchor="ls")
    asc   = -ref[1]
    cap_h = draw.textbbox((0, 0), "中", font=font_cn, anchor="ls")[3]
    by    = (w + asc - cap_h) // 2 + cap_h
    x0    = (h - tw) // 2
    _draw_mixed_text_baseline(draw, x0, by, text, font_cn, font_en)

    # 旋转 90° 变成竖向
    rot = img_pil.rotate(90, expand=True)
    return cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)


# ── 顶点帧肌肉运动标注（相对坐标，基于 256×256 原始尺寸）────────────────────
# 每个样本定义一组标注：
#   "arrows": [(起点xy, 终点xy, 颜色BGR), ...]   带箭头的指示线
#   "circles": [(圆心xy, 半径, 颜色BGR), ...]    圆形高亮区
# 坐标系：原始裁剪人脸 256×256，(0,0) 在左上角
# 颜色使用高对比度亮色，方便在人脸图像上看清
APEX_ANNOTATIONS: dict[str, dict] = {
    # 积极（AU6 眼轮匝肌 + AU12 颧大肌/嘴角上提）
    "s3_po_10": {
        "arrows": [
            # 左眼角外侧 → 指向眼尾
            ((80,  100), (68,  92),  (0, 255, 255)),   # 黄色
            # 右眼角外侧 → 指向眼尾
            ((176, 100), (188, 92),  (0, 255, 255)),
            # 左嘴角 → 上提方向
            ((90,  175), (82,  163), (0, 200, 255)),   # 橙色
            # 右嘴角 → 上提方向
            ((166, 175), (174, 163), (0, 200, 255)),
        ],
        "circles": [],
    },
    # 厌恶（AU9 皱鼻肌 + AU15 嘴角下压）
    "018_3_1": {
        "arrows": [
            # 左鼻翼 → 向上皱起
            ((100, 148), (96,  136), (0, 255, 180)),   # 绿色
            # 右鼻翼 → 向上皱起
            ((156, 148), (160, 136), (0, 255, 180)),
            # 左嘴角 → 向下拉
            ((94,  185), (88,  196), (0, 180, 255)),   # 橙色
            # 右嘴角 → 向下拉
            ((162, 185), (168, 196), (0, 180, 255)),
        ],
        "circles": [],
    },
    # 压抑（AU14 颊肌/嘴角收紧 + AU17 颏肌/下唇上抬）
    "EP03_02f": {
        "arrows": [
            # 左嘴角 → 内收
            ((92,  182), (102, 182), (255, 180, 0)),   # 蓝色
            # 右嘴角 → 内收
            ((164, 182), (154, 182), (255, 180, 0)),
            # 下唇中央 → 上抬
            ((128, 200), (128, 190), (180, 100, 255)), # 紫色
        ],
        "circles": [],
    },
}


def draw_apex_annotations(img: np.ndarray, video_name: str) -> np.ndarray:
    """在顶点帧上绘制肌肉运动辅助箭头。
    坐标按原始 256×256 定义，自动缩放到当前图像尺寸。
    """
    ann = APEX_ANNOTATIONS.get(video_name)
    if ann is None:
        return img

    out    = img.copy()
    H, W   = out.shape[:2]
    sx, sy = W / 256.0, H / 256.0   # 缩放系数

    def _scale(pt):
        return (int(pt[0] * sx), int(pt[1] * sy))

    for (p1, p2, color) in ann.get("arrows", []):
        cv2.arrowedLine(out, _scale(p1), _scale(p2),
                        color=color, thickness=2,
                        tipLength=0.35, line_type=cv2.LINE_AA)

    for (center, r, color) in ann.get("circles", []):
        cv2.circle(out, _scale(center), int(r * (sx + sy) / 2),
                   color=color, thickness=2, lineType=cv2.LINE_AA)

    return out
# (video_name, dataset, subject, onset_frame, apex_frame, class_cn)
TARGET_SAMPLES = [
    ("s3_po_10", "SMIC_HS", "s3",    442880, 442891, "积极"),
    ("018_3_1",  "SAMM",    "018",   1405,   1456,   "厌恶"),
    ("EP03_02f", "CASME2",  "sub02", 16,     81,     "压抑"),
]

DS_DISPLAY = {
    "CASME2":  "CASME II",
    "SMIC_HS": "SMIC",
    "SAMM":    "SAMM",
}

FACE_DIRS = {
    "CASME2":  ROOT / "data/processed/casme2_cropped_faces",
    "SMIC_HS": ROOT / "data/processed/smic_hs_cropped_faces",
    "SAMM":    ROOT / "data/processed/samm_cropped_faces",
}


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def load_frame(dataset: str, subject: str, video_name: str,
               prefix: str, frame_no: int) -> np.ndarray | None:
    """从裁剪人脸目录加载一帧（onset_frame_xxx / apex_frame_xxx）。"""
    base = FACE_DIRS.get(dataset)
    if base is None:
        return None
    for ext in ("jpg", "png"):
        for d in [base / subject / video_name, base / video_name]:
            p = d / f"{prefix}_{frame_no}.{ext}"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    return img
    return None


def flow_bgr(flow_u: np.ndarray, flow_v: np.ndarray) -> np.ndarray:
    """HSV 颜色轮可视化，与 gradcam_selected.py 完全一致：
    H = 方向（角度），S = 幅值（归一化），V = 255（固定最亮）。
    """
    angle = (np.arctan2(flow_v, flow_u) + np.pi) / (2 * np.pi)
    mag   = np.sqrt(flow_u ** 2 + flow_v ** 2)
    mag_n = np.clip(mag / (mag.max() + 1e-8), 0, 1)

    hsv        = np.zeros((*flow_u.shape, 3), np.float32)
    hsv[..., 0] = angle * 179
    hsv[..., 1] = mag_n * 255
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def overlay(base: np.ndarray, heat: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    """与 gradcam_selected.py 完全一致的叠加函数。"""
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)


def compute_flow_overlay(onset_img: np.ndarray, apex_img: np.ndarray,
                         method: str) -> np.ndarray:
    """实时计算光流，叠加在顶点帧上返回（与 gradcam_selected.py col2 逻辑完全一致）。"""
    gray1 = cv2.cvtColor(onset_img, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(apex_img,  cv2.COLOR_BGR2GRAY)

    if method == "farneback":
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
    elif method == "tvl1":
        try:
            tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
        except AttributeError:
            tvl1 = cv2.DualTVL1OpticalFlow_create()
        flow = tvl1.calc(gray1, gray2, None)
    else:
        raise ValueError(f"未知光流算法: {method}")

    H, W = apex_img.shape[:2]
    flow_img = cv2.resize(flow_bgr(flow[..., 0], flow[..., 1]), (W, H))
    return overlay(apex_img, flow_img, alpha=0.45)


def rh(img: np.ndarray, h: int) -> np.ndarray:
    """等比缩放图像至目标高度。"""
    r = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * r)), h))


def add_sample_label(img_bgr: np.ndarray,
                     video_name: str, ds_display: str, class_cn: str,
                     font_size: int = 13) -> np.ndarray:
    """在图像左下角叠加半透明样本信息标注（宋体/Times 混合）。"""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    try:
        font_cn = ImageFont.truetype(_cn_font_path, font_size) if _cn_font_path \
                  else ImageFont.load_default()
    except Exception:
        font_cn = ImageFont.load_default()
    try:
        font_en = ImageFont.truetype(_times_font_path, font_size) if _times_font_path \
                  else font_cn
    except Exception:
        font_en = font_cn

    lines     = [ds_display, video_name, class_cn]
    tmp_draw  = ImageDraw.Draw(pil)
    line_h    = 17
    pad_x, pad_y = 8, 6
    box_w = int(max(_mixed_textwidth(tmp_draw, ln, font_cn, font_en)
                    for ln in lines)) + pad_x * 2
    box_h = line_h * len(lines) + pad_y * 2
    x0 = 8
    y0 = pil.height - box_h - 8

    ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h], radius=6, fill=(255, 255, 255, 130))
    pil = Image.alpha_composite(pil, ov)

    d = ImageDraw.Draw(pil)
    for li, ln in enumerate(lines):
        # 与 gradcam_selected.py 完全一致：左上角对齐，y 从框内顶部向下累加
        ty = y0 + pad_y + li * line_h
        _draw_mixed_text(d, x0 + pad_x, ty, ln, font_cn, font_en)

    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


# ── 主程序 ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="TVL1 vs Farneback 光流对比可视化")
    p.add_argument("--output",   default="docs/flow_comparison.jpg",
                   help="输出图像路径")
    p.add_argument("--h_target", type=int, default=224,
                   help="每格图像统一高度（像素）")
    p.add_argument("--bar_h",    type=int, default=44,
                   help="列标题栏高度（像素）")
    return p.parse_args()


def main():
    args = parse_args()
    h    = args.h_target
    N_COLS = 4   # 起始帧 | 顶点帧 | TVL1 | Farneback

    col_titles = ["起始帧", "顶点帧", "TVL1 光流", "Farneback 光流"]
    col_seq    = ["(a)", "(b)", "(c)", "(d)"]

    all_panels: list[np.ndarray] = []

    for video_name, dataset, subject, onset_no, apex_no, class_cn in TARGET_SAMPLES:
        print(f"\n[{video_name}]  dataset={DS_DISPLAY.get(dataset, dataset)}"
              f"  subject={subject}")

        # ── 加载起始帧 & 顶点帧 ───────────────────────────────────────────────
        onset_img = load_frame(dataset, subject, video_name, "onset_frame", onset_no)
        apex_img  = load_frame(dataset, subject, video_name, "apex_frame",  apex_no)

        if onset_img is None:
            print(f"  ⚠️  找不到起始帧，跳过")
            continue
        if apex_img is None:
            print(f"  ⚠️  找不到顶点帧，跳过")
            continue

        print(f"  onset: {onset_img.shape}  apex: {apex_img.shape}")

        # ── 实时计算光流（不保存）──────────────────────────────────────────────
        print("  计算 TVL1 光流 ...")
        try:
            tvl1_bgr = compute_flow_overlay(onset_img, apex_img, "tvl1")
        except (AttributeError, ImportError) as e:
            print(f"  ⚠️  TVL1 不可用: {e}，用空白替代")
            tvl1_bgr = np.ones_like(onset_img) * 128

        print("  计算 Farneback 光流 ...")
        farn_bgr = compute_flow_overlay(onset_img, apex_img, "farneback")

        # ── 统一尺寸，光流叠加在顶点帧上（与 gradcam_selected.py 逻辑一致）──────
        col0 = rh(onset_img.copy(), h)
        col1 = rh(apex_img.copy(),  h)
        col2 = rh(tvl1_bgr,         h)   # 已叠加顶点帧
        col3 = rh(farn_bgr,         h)   # 已叠加顶点帧

        # ── 在起始帧左下角叠加样本标注 ─────────────────────────────────────────
        col0 = add_sample_label(col0, video_name,
                                DS_DISPLAY.get(dataset, dataset), class_cn)

        # ── 拼接一行 ────────────────────────────────────────────────────────
        panel = np.hstack([col0, col1, col2, col3])
        all_panels.append(panel)
        print(f"  ✅ panel size: {panel.shape}")

    if not all_panels:
        print("❌ 没有成功处理任何样本，退出")
        return

    # ── 对齐各行宽度（以最宽行为基准）──────────────────────────────────────────
    max_w = max(p.shape[1] for p in all_panels)
    aligned = []
    for p in all_panels:
        if p.shape[1] < max_w:
            pad = np.ones((p.shape[0], max_w - p.shape[1], 3), np.uint8) * 255
            p = np.hstack([p, pad])
        aligned.append(p)

    # ── 列标题栏 ────────────────────────────────────────────────────────────
    header = make_header(col_titles, max_w, bar_h=args.bar_h,
                         font_size=18, seq_labels=col_seq)

    # ── 行间分隔线（1px 浅灰）───────────────────────────────────────────────
    sep = np.ones((1, max_w, 3), np.uint8) * 210
    body_parts = []
    for i, row in enumerate(aligned):
        body_parts.append(row)
        if i < len(aligned) - 1:
            body_parts.append(sep)
    body = np.vstack(body_parts)

    # ── 汇总 ────────────────────────────────────────────────────────────────
    final = np.vstack([header, body])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), final,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"\n✅ 已保存: {out_path}  ({final.shape[1]}×{final.shape[0]} px)")


if __name__ == "__main__":
    main()
