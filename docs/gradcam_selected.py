"""
Selected Samples Grad-CAM++ Visualization
==========================================
对 6 个指定样本做 Grad-CAM++ 可视化，拼成一张汇总图用于论文展示。

每行 5 列：
  Onset Frame | Face (Apex) | Face + Flow | Face + OF Grad-CAM++ | Face + Face Grad-CAM++

使用方式：
    conda run -n pytorch python docs/gradcam_selected.py \
        --ckpt_root checkpoints/ablations/ablation_face_input_onset/composite \
        --config    configs/ablations/ablation_face_input_onset.yaml \
        --output    docs/gradcam_output/selected.jpg
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets.loso_dataset import LOSOMicroExpressionDataset
from models import build_guided_cross_attention_net

# ── 字体路径（直接按文件系统路径查找，比 fontManager 更可靠）────────────────
_cn_font_path:    str | None = None   # 宋体（中文）
_times_font_path: str | None = None   # Times New Roman（英文）

_song_fs_candidates = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",   # macOS 宋体
    "/Library/Fonts/Songti.ttc",
    "/Library/Fonts/Microsoft/SimSun.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",       # Linux AR PL UMing
]
_times_fs_candidates = [
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/Library/Fonts/Times New Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
]

for _p in _song_fs_candidates:
    if Path(_p).exists():
        _cn_font_path = _p
        break

for _p in _times_fs_candidates:
    if Path(_p).exists():
        _times_font_path = _p
        break

# 若文件系统未找到，回退到 matplotlib fontManager 搜索
if _cn_font_path is None:
    for _f in fm.fontManager.ttflist:
        if any(n in _f.name for n in ["Songti", "STSong", "SimSun", "AR PL UMing"]):
            _cn_font_path = _f.fname
            break

if _times_font_path is None:
    for _f in fm.fontManager.ttflist:
        if "Times New Roman" in _f.name:
            _times_font_path = _f.fname
            break

def _is_cjk(ch: str) -> bool:
    """判断单个字符是否为中文（CJK）。"""
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or
            0x3400 <= cp <= 0x4DBF or
            0x20000 <= cp <= 0x2A6DF or
            0x2A700 <= cp <= 0x2B73F or
            0xF900 <= cp <= 0xFAFF or
            0x3000 <= cp <= 0x303F)   # CJK 标点


def _split_mixed(text: str) -> list[tuple[str, bool]]:
    """将字符串按 中文/非中文 分段，返回 [(片段, is_cn), ...]。"""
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


def _mixed_textwidth(draw: ImageDraw.ImageDraw, text: str,
                     font_cn: ImageFont.FreeTypeFont,
                     font_en: ImageFont.FreeTypeFont) -> int:
    """计算混合字体文字的总像素宽度。"""
    return sum(
        int(draw.textlength(seg, font=font_cn if is_cn else font_en))
        for seg, is_cn in _split_mixed(text)
    )


def _draw_mixed_text(draw: ImageDraw.ImageDraw,
                     x: int, y: int,
                     text: str,
                     font_cn: ImageFont.FreeTypeFont,
                     font_en: ImageFont.FreeTypeFont,
                     fill=(30, 30, 30)) -> int:
    """在 (x, y) 处逐段绘制混合字体文字（top-left 对齐），返回末尾 x。"""
    for seg, is_cn in _split_mixed(text):
        font = font_cn if is_cn else font_en
        draw.text((x, y), seg, font=font, fill=fill)
        x += int(draw.textlength(seg, font=font))
    return x


def _draw_mixed_text_baseline(draw: ImageDraw.ImageDraw,
                               x: int, baseline_y: int,
                               text: str,
                               font_cn: ImageFont.FreeTypeFont,
                               font_en: ImageFont.FreeTypeFont,
                               fill=(30, 30, 30)) -> int:
    """在指定 baseline_y 处逐段绘制混合字体文字（anchor='ls'，基线对齐），返回末尾 x。"""
    for seg, is_cn in _split_mixed(text):
        font = font_cn if is_cn else font_en
        draw.text((x, baseline_y), seg, font=font, fill=fill, anchor="ls")
        x += int(draw.textlength(seg, font=font))
    return x


def make_header_cn(titles: list[str], total_w: int, bar_h: int = 36,
                   font_size: int = 18, seq_labels: list[str] | None = None) -> np.ndarray:
    """用 PIL 渲染混合字体列标题栏（图序+英文 Times NR，中文 黑体），返回 BGR numpy array。

    seq_labels: 与 titles 等长的图序列表，如 ["(a)", "(b)", ...]。
                若为 None 则不加图序。
    """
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
    for ci, t in enumerate(titles):
        seq     = (seq_labels[ci] + " ") if seq_labels else ""
        # 图序宽（纯 Times），标题宽（混合字体）
        w_seq   = int(draw.textlength(seq, font=font_en)) if seq else 0
        w_ttl   = _mixed_textwidth(draw, t, font_cn, font_en)
        total_w_text = w_seq + w_ttl

        x_start = ci * col_w + (col_w - total_w_text) // 2

        # 垂直：用 ascent 把基线固定在栏中央，中英文 baseline 对齐
        # PIL textbbox anchor="ls" 返回基线左起点的 bbox，
        # 我们只需把基线 y 统一设为 bar_h 的视觉中心
        # 用中文字体的 ascent（bbox top 到 baseline 距离）定基线位置
        ref_bbox = draw.textbbox((0, 0), "中A", font=font_cn, anchor="ls")
        ascent_cn = -ref_bbox[1]          # top 为负，取反得 ascent
        ref_bbox_en = draw.textbbox((0, 0), "Ag", font=font_en, anchor="ls")
        ascent_en = -ref_bbox_en[1]
        cap_h_cn = draw.textbbox((0, 0), "中", font=font_cn, anchor="ls")[3]
        cap_h_en = draw.textbbox((0, 0), "A",  font=font_en, anchor="ls")[3]
        vis_h = max(ascent_cn + cap_h_cn, ascent_en + cap_h_en)
        # baseline y：使总视觉高度垂直居中
        baseline_y = (bar_h + ascent_cn - cap_h_cn) // 2 + cap_h_cn

        # 绘制图序（Times，anchor="ls" 以 baseline 对齐）
        if seq:
            draw.text((x_start, baseline_y), seq, font=font_en,
                      fill=(30, 30, 30), anchor="ls")
        # 绘制标题（混合字体，统一 baseline）
        _draw_mixed_text_baseline(draw, x_start + w_seq, baseline_y,
                                  t, font_cn, font_en)

    # PIL RGB → OpenCV BGR
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


TARGET_SAMPLES = [
    ("s19_sur_01", "s19"),
    ("EP02_07",    "sub05"),
    ("EP07_01",    "sub17"),
    ("011_2_3",    "11"),
    ("s2_po_01",   "s2"),
    ("s13_po_08",  "s13"),
    

]

CLASS_NAMES_EN = ["Positive", "Negative", "Surprise"]
CLASS_NAMES_CN = ["积极",     "消极",     "惊讶"]

# 数据集显示名映射
DS_DISPLAY = {
    "CASME2":  "CASME II",
    "SMIC_HS": "SMIC",
    "SAMM":    "SAMM",
    "CASME3":  "CASME3",
}


# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM++
# ──────────────────────────────────────────────────────────────────────────────
class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self._act = self._grad = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "_act", o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "_grad", go[0].detach()))

    def compute(self, face_feat, of_feat, target_class=None):
        self.model.eval()
        logits, _ = self.model(face_feat, of_feat)
        probs = F.softmax(logits, dim=1)
        pred_cls  = int(logits.argmax(dim=1).item())
        pred_prob = float(probs[0, pred_cls].item())
        cls = target_class if target_class is not None else pred_cls
        self.model.zero_grad()
        logits[0, cls].backward()

        g, a = self._grad, self._act
        g2 = g ** 2
        g3 = g ** 3
        denom = 2.0 * g2 + (a * g3).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        weights = (g2 / denom * F.relu(g)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * a).sum(dim=1).squeeze(0)).cpu().numpy().astype(np.float32)
        cam -= cam.min()
        if cam.max() > 1e-8:
            cam /= cam.max()
        return cam, pred_cls, pred_prob


# ──────────────────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────────────────
def _load_frame(video_name, frame_no, prefix, dataset, subject=None):
    dirs = {
        "SAMM":    ROOT / "data/processed/samm_cropped_faces",
        "CASME2":  ROOT / "data/processed/casme2_cropped_faces",
        "SMIC_HS": ROOT / "data/processed/smic_hs_cropped_faces",
        "CASME3":  ROOT / "data/processed/casme3_cropped_faces",
    }
    base = dirs.get(dataset)
    if base is None:
        return None
    subj = subject if subject else video_name.split("_")[0]
    if dataset == "SAMM" and subj.isdigit():
        subj = subj.zfill(3)
    for ext in ("jpg", "png"):
        for d in [base / subj / video_name, base / video_name]:
            p = d / f"{prefix}_{frame_no}.{ext}"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    return img
    return None


def load_apex(video_name, apex, dataset, subject=None):
    return _load_frame(video_name, apex, "apex_frame", dataset, subject)

def load_onset(video_name, onset, dataset, subject=None):
    return _load_frame(video_name, onset, "onset_frame", dataset, subject)

def cam_heatmap(cam, size):
    r = cv2.resize((cam * 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap(r, cv2.COLORMAP_JET)

def overlay(base, heat, alpha=0.50):
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)

def flow_bgr(flow_np):
    u, v = flow_np[0], flow_np[1]
    angle = (np.arctan2(v, u) + np.pi) / (2 * np.pi)
    mag   = np.clip(np.sqrt(u**2 + v**2) / (np.sqrt(u**2 + v**2).max() + 1e-8), 0, 1)
    hsv   = np.zeros((*u.shape, 3), np.float32)
    hsv[..., 0] = angle * 179
    hsv[..., 1] = mag   * 255
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def feat_bgr(feat_t):
    fm = feat_t.cpu().numpy().mean(0)
    fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
    return cv2.applyColorMap((fm * 255).astype(np.uint8), cv2.COLORMAP_BONE)

def title_bar(img, text, h=30):
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (6, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([bar, img])

def rh(img, h):
    r = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * r)), h))

def last_conv(mod):
    cs = [m for m in mod.modules() if isinstance(m, torch.nn.Conv2d)]
    return cs[-1] if cs else None


# ──────────────────────────────────────────────────────────────────────────────
# 加载模型（每个 subject 一个 checkpoint）
# ──────────────────────────────────────────────────────────────────────────────
_model_cache: dict = {}

def get_model_and_cams(subject_id: str, ckpt_root: Path, config: dict, device):
    if subject_id in _model_cache:
        return _model_cache[subject_id]

    ckpt_path = ckpt_root / f"subject_{subject_id}" / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"权重不存在: {ckpt_path}")

    model_cfg = config["model"].copy()
    model = build_guided_cross_attention_net(**model_cfg).to(device)
    ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd    = ckpt.get("model_state_dict", ckpt)
    sd    = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()

    face_layer = last_conv(model.face_stages[-2])
    of_layer   = last_conv(model.of_stages[-2])
    cam_face   = GradCAMPlusPlus(model, face_layer)
    cam_of     = GradCAMPlusPlus(model, of_layer)

    _model_cache[subject_id] = (model, cam_face, cam_of)
    print(f"  ✅ 加载模型: subject_{subject_id}")
    return model, cam_face, cam_of


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_root",      required=True)
    p.add_argument("--config",         required=True)
    p.add_argument("--output",         default="docs/gradcam_output/selected.jpg")
    p.add_argument("--processed_root", default="data/processed")
    p.add_argument("--h_target",       type=int, default=224)
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cpu")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    ckpt_root = ROOT / args.ckpt_root
    h         = args.h_target

    all_panels = []

    for video_name, subject_id in TARGET_SAMPLES:
        print(f"\n[{video_name}] subject={subject_id}")

        # ── 加载模型 ──────────────────────────────────────────────────────────
        _, cam_face, cam_of = get_model_and_cams(subject_id, ckpt_root, config, device)

        # ── 从数据集里找该样本 ────────────────────────────────────────────────
        dataset = LOSOMicroExpressionDataset(
            dataset_group="composite",
            test_subjects=[subject_id],
            processed_root=args.processed_root,
            mode="test",
            verbose=False,
        )

        sample_idx = None
        for i in range(len(dataset)):
            info = dataset.get_sample_info(i)
            if info["video_name"] == video_name:
                sample_idx = i
                break

        if sample_idx is None:
            print(f"  ⚠️  未找到样本 {video_name}，跳过")
            continue

        features, label = dataset[sample_idx]
        info = dataset.get_sample_info(sample_idx)

        face_feat = features["face_features"].unsqueeze(0).to(device)
        of_feat   = features["optical_flow"].unsqueeze(0).to(device)
        apex      = info["apex_frame"]
        onset     = info["onset_frame"]
        ds_name   = info["dataset"]
        subj      = info["subject"]

        # ── 底图 ──────────────────────────────────────────────────────────────
        apex_img  = load_apex(video_name,  apex,  ds_name, subj)
        onset_img = load_onset(video_name, onset, ds_name, subj)

        face_base  = cv2.resize(apex_img,  (224, 224)) if apex_img  is not None \
                     else cv2.resize(feat_bgr(face_feat[0, 0]), (224, 224))
        onset_base = cv2.resize(onset_img, (224, 224)) if onset_img is not None \
                     else face_base.copy()
        H, W = face_base.shape[:2]

        # ── 光流 ──────────────────────────────────────────────────────────────
        flow_np  = of_feat[0].cpu().numpy()
        flow_img = cv2.resize(flow_bgr(flow_np), (W, H))

        # ── Grad-CAM++ ────────────────────────────────────────────────────────
        cam_f_map, pred_cls, pred_prob = cam_face.compute(face_feat.clone(), of_feat.clone())
        cam_o_map, _,        _         = cam_of.compute(face_feat.clone(), of_feat.clone())

        ok_str = "OK" if pred_cls == label else "WRONG"
        print(f"  true={CLASS_NAMES_CN[label]}  pred={CLASS_NAMES_CN[pred_cls]}({pred_prob:.2f})  [{ok_str}]")

        # ── 5 列 ──────────────────────────────────────────────────────────────
        col0_img = rh(onset_base.copy(), h)
        col1 = rh(face_base.copy(),  h)
        col2 = rh(overlay(face_base, flow_img, alpha=0.45), h)
        col3 = rh(overlay(face_base, cam_heatmap(cam_o_map, (W, H)), 0.50), h)
        col4 = rh(overlay(face_base, cam_heatmap(cam_f_map, (W, H)), 0.50), h)

        # 在起始帧左下角叠加样本标签（中文黑体 + 英文 Times，圆角半透明底）
        label_lines = [DS_DISPLAY.get(ds_name, ds_name), video_name, CLASS_NAMES_CN[label]]
        col0_pil  = Image.fromarray(cv2.cvtColor(col0_img, cv2.COLOR_BGR2RGB)).convert("RGBA")
        lbl_size  = 13
        try:
            font_lbl_cn = ImageFont.truetype(_cn_font_path,   lbl_size) if _cn_font_path \
                          else ImageFont.load_default()
        except Exception:
            font_lbl_cn = ImageFont.load_default()
        try:
            font_lbl_en = ImageFont.truetype(_times_font_path, lbl_size) if _times_font_path \
                          else font_lbl_cn
        except Exception:
            font_lbl_en = font_lbl_cn

        # 计算文本尺寸（混合字体）
        tmp_draw = ImageDraw.Draw(col0_pil)
        line_h   = 17
        pad_x, pad_y = 8, 6
        box_w = int(max(
            _mixed_textwidth(tmp_draw, t, font_lbl_cn, font_lbl_en)
            for t in label_lines
        )) + pad_x * 2
        box_h = line_h * len(label_lines) + pad_y * 2
        x0 = 8
        y0 = col0_pil.height - box_h - 8

        # 圆角矩形半透明背景层
        overlay_layer = Image.new("RGBA", col0_pil.size, (0, 0, 0, 0))
        draw_ov = ImageDraw.Draw(overlay_layer)
        r = 6  # 圆角半径
        draw_ov.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h],
                                   radius=r, fill=(255, 255, 255, 130))
        col0_pil = Image.alpha_composite(col0_pil, overlay_layer)

        # 写文字（混合字体）
        draw_txt = ImageDraw.Draw(col0_pil)
        for li, line in enumerate(label_lines):
            _draw_mixed_text(draw_txt, x0 + pad_x, y0 + pad_y + li * line_h,
                             line, font_lbl_cn, font_lbl_en, fill=(30, 30, 30))

        col0 = cv2.cvtColor(np.array(col0_pil.convert("RGB")), cv2.COLOR_RGB2BGR)

        panel = np.hstack([col0, col1, col2, col3, col4])

        all_panels.append(panel)

    # ── 汇总大图 ──────────────────────────────────────────────────────────────
    if not all_panels:
        print("❌ 没有成功处理任何样本")
        return

    max_w = max(p.shape[1] for p in all_panels)
    padded = [
        np.hstack([p, np.full((p.shape[0], max_w - p.shape[1], 3), 255, np.uint8)])
        if p.shape[1] < max_w else p
        for p in all_panels
    ]

    # 在顶部加混合字体列标题（图序 Times NR + 中文黑体）
    col_titles_cn = ["起始帧", "顶点帧", "顶点帧 + 光流",
                     "光流分支 Grad-CAM++", "人脸分支 Grad-CAM++"]
    col_seq_labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    header = make_header_cn(col_titles_cn, max_w, bar_h=40, font_size=18,
                             seq_labels=col_seq_labels)

    big = np.vstack([header] + padded)

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), big)
    print(f"\n✅ 汇总图已保存: {out_path}")
    print(f"   尺寸: {big.shape[1]} × {big.shape[0]} px  ({len(all_panels)} 行 × 5 列)")


if __name__ == "__main__":
    main()
