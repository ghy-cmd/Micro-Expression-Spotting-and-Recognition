"""
Batch Grad-CAM++ Visualization for All Subjects
================================================
批量对 composite / casme3 所有被试的测试样本做 Grad-CAM++ 可视化，
方便从中挑选用于论文的展示图。

输出结构：
  <output_dir>/
    composite/
      subject_6/
        006_1_2_gradcampp.jpg    ← 每个样本单独一张
        ...
        _all.jpg                 ← 该被试所有样本拼成的大图
    casme3_3class/
      subject_spNO.1/
        ...
        _all.jpg

4 列布局（以人脸图为底图）：
  Face | Face+Flow | Face+OF Grad-CAM++ | Face+Face Grad-CAM++

使用方式：
    # 可视化 composite 所有可用被试
    conda run -n pytorch python docs/gradcam_batch.py \\
        --dataset_group composite \\
        --config configs/ablations/ablation_face_input_onset.yaml \\
        --ckpt_root checkpoints/ablations/ablation_face_input_onset/composite \\
        --output docs/gradcam_output

    # 可视化 casme3 3分类
    conda run -n pytorch python docs/gradcam_batch.py \\
        --dataset_group casme3 \\
        --casme3_num_classes 3 \\
        --config configs/ablations/ablation_casme3_train_loso_3.yaml \\
        --ckpt_root checkpoints/ablations/ablation_casme3_train_loso_3/casme3 \\
        --output docs/gradcam_output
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

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets.loso_dataset import LOSOMicroExpressionDataset, get_all_subjects
from models import build_guided_cross_attention_net

CLASS_NAMES_EN = {
    3: ["Positive", "Negative", "Surprise"],
    4: ["Positive", "Negative", "Surprise", "Others"],
    7: ["Happiness", "Anger", "Disgust", "Fear", "Sadness", "Surprise", "Others"],
}
CLASS_NAMES_CN = {
    3: ["积极", "消极", "惊讶"],
    4: ["积极", "消极", "惊讶", "其他"],
    7: ["快乐", "愤怒", "厌恶", "恐惧", "悲伤", "惊讶", "其他"],
}


# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM++
# ──────────────────────────────────────────────────────────────────────────────
class GradCAMPlusPlus:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._act: torch.Tensor | None = None
        self._grad: torch.Tensor | None = None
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
        alpha   = g2 / denom
        weights = (alpha * F.relu(g)).sum(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * a).sum(dim=1).squeeze(0)).cpu().numpy().astype(np.float32)
        cam -= cam.min()
        if cam.max() > 1e-8:
            cam /= cam.max()
        return cam, pred_cls, pred_prob


# ──────────────────────────────────────────────────────────────────────────────
# 可视化工具
# ──────────────────────────────────────────────────────────────────────────────
def cam_heatmap(cam, size):
    r = cv2.resize((cam * 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap(r, cv2.COLORMAP_JET)


def overlay(base, heat, alpha=0.50):
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)


def flow_bgr(flow_np):
    u, v = flow_np[0], flow_np[1]
    angle = (np.arctan2(v, u) + np.pi) / (2 * np.pi)
    mag   = np.sqrt(u**2 + v**2)
    mag   = np.clip(mag / (mag.max() + 1e-8), 0, 1)
    hsv   = np.zeros((*u.shape, 3), np.float32)
    hsv[..., 0] = angle * 179
    hsv[..., 1] = mag   * 255
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def feat_bgr(feat_t):
    fm = feat_t.cpu().numpy().mean(0)
    fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
    return cv2.applyColorMap((fm * 255).astype(np.uint8), cv2.COLORMAP_BONE)


def _load_frame(video_name, frame_no, frame_prefix, dataset, subject=None):
    """通用帧加载：frame_prefix 为 'apex_frame' 或 'onset_frame'"""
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
            p = d / f"{frame_prefix}_{frame_no}.{ext}"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    return img
    return None


def load_face(video_name, apex_frame, dataset, subject=None):
    """加载 apex 帧"""
    return _load_frame(video_name, apex_frame, "apex_frame", dataset, subject)


def load_onset(video_name, onset_frame, dataset, subject=None):
    """加载 onset 帧"""
    return _load_frame(video_name, onset_frame, "onset_frame", dataset, subject)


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
# 处理单个被试
# ──────────────────────────────────────────────────────────────────────────────
def process_subject(
    subject_id: str,
    ckpt_path: Path,
    config: dict,
    dataset_group: str,
    casme3_num_classes: int,
    processed_root: str,
    out_dir: Path,
    h_target: int = 224,
    device: torch.device = torch.device("cpu"),
):
    # ── 模型 ──────────────────────────────────────────────────────────────────
    model_cfg = config["model"].copy()
    model = build_guided_cross_attention_net(**model_cfg).to(device)
    ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd    = ckpt.get("model_state_dict", ckpt)
    sd    = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()

    # ── CAM 对象 ──────────────────────────────────────────────────────────────
    face_layer = last_conv(model.face_stages[-2])
    of_layer   = last_conv(model.of_stages[-2])
    cam_face = GradCAMPlusPlus(model, face_layer)
    cam_of   = GradCAMPlusPlus(model, of_layer)

    # ── 数据集 ────────────────────────────────────────────────────────────────
    dataset = LOSOMicroExpressionDataset(
        dataset_group=dataset_group,
        test_subjects=[subject_id],
        processed_root=processed_root,
        mode="test",
        verbose=False,
        casme3_num_classes=casme3_num_classes,
    )

    if len(dataset) == 0:
        print(f"  [skip] {subject_id}: 测试集为空")
        return []

    n_cls   = model_cfg["num_classes"]
    en_names = CLASS_NAMES_EN.get(n_cls, [str(i) for i in range(n_cls)])
    cn_names = CLASS_NAMES_CN.get(n_cls, [str(i) for i in range(n_cls)])

    out_dir.mkdir(parents=True, exist_ok=True)
    panels = []

    for idx in range(len(dataset)):
        features, label = dataset[idx]
        info = dataset.get_sample_info(idx)

        face_feat = features["face_features"].unsqueeze(0).to(device)
        of_feat   = features["optical_flow"].unsqueeze(0).to(device)
        video     = info["video_name"]
        apex      = info.get("apex_frame", 0)
        ds_name   = info["dataset"]

        # ── 人脸底图（apex 帧）──────────────────────────────────────────────────
        face_crop = load_face(video, apex, ds_name, subject=info.get("subject"))
        if face_crop is not None:
            face_base = cv2.resize(face_crop, (224, 224))
        else:
            face_base = cv2.resize(feat_bgr(face_feat[0, 0]), (224, 224))
        H, W = face_base.shape[:2]

        # ── 起始帧（onset 帧）──────────────────────────────────────────────────
        onset      = info.get("onset_frame", 0)
        onset_crop = load_onset(video, onset, ds_name, subject=info.get("subject"))
        if onset_crop is not None:
            onset_base = cv2.resize(onset_crop, (224, 224))
        else:
            onset_base = face_base.copy()  # 找不到则用 apex 帧代替

        # ── 光流 ──────────────────────────────────────────────────────────────
        flow_np   = of_feat[0].cpu().numpy()
        flow_img  = cv2.resize(flow_bgr(flow_np), (W, H))

        # ── Grad-CAM++ ────────────────────────────────────────────────────────
        cam_f_map, pred_cls, pred_prob = cam_face.compute(face_feat.clone(), of_feat.clone())
        cam_o_map, _,        _         = cam_of.compute(face_feat.clone(), of_feat.clone())

        ok_str = "OK" if pred_cls == label else "WRONG"

        # ── 5 列 ──────────────────────────────────────────────────────────────
        col0 = onset_base.copy()
        col1 = face_base.copy()
        col2 = overlay(face_base, flow_img, alpha=0.45)
        col3 = overlay(face_base, cam_heatmap(cam_o_map, (W, H)), alpha=0.50)
        col4 = overlay(face_base, cam_heatmap(cam_f_map, (W, H)), alpha=0.50)

        col0 = title_bar(rh(col0, h_target), "Onset Frame")
        col1 = title_bar(rh(col1, h_target), "Face (Apex)")
        col2 = title_bar(rh(col2, h_target), "Face + Flow")
        col3 = title_bar(rh(col3, h_target), "Face + OF Grad-CAM++")
        col4 = title_bar(rh(col4, h_target), "Face + Face Grad-CAM++")

        panel = np.hstack([col0, col1, col2, col3, col4])

        # 底部信息栏
        info_line = (f"  {video}  True:{en_names[label]}  "
                     f"Pred:{en_names[pred_cls]}({pred_prob:.2f})  [{ok_str}]")
        bar = np.zeros((26, panel.shape[1], 3), np.uint8)
        color = (100, 255, 100) if ok_str == "OK" else (80, 80, 255)
        cv2.putText(bar, info_line, (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        panel = np.vstack([panel, bar])

        # 保存单张
        fname = f"{video}_gradcampp.jpg"
        cv2.imwrite(str(out_dir / fname), panel)
        panels.append(panel)

    # ── 被试汇总图 ────────────────────────────────────────────────────────────
    if panels:
        max_w = max(p.shape[1] for p in panels)
        big = np.vstack([
            np.hstack([p, np.zeros((p.shape[0], max_w - p.shape[1], 3), np.uint8)])
            if p.shape[1] < max_w else p
            for p in panels
        ])
        cv2.imwrite(str(out_dir / "_all.jpg"), big)

    return panels


# ──────────────────────────────────────────────────────────────────────────────
# CLI & Main
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_group",      required=True, choices=["composite", "casme3"])
    p.add_argument("--config",             required=True, help="yaml 配置文件路径")
    p.add_argument("--ckpt_root",          required=True,
                   help="权重根目录，下级子目录为 subject_<id>/best_model.pth")
    p.add_argument("--output",             default="docs/gradcam_output")
    p.add_argument("--casme3_num_classes", type=int, default=3, choices=[3, 4, 7])
    p.add_argument("--processed_root",     default="data/processed")
    p.add_argument("--h_target",           type=int, default=224)
    p.add_argument("--subjects",           nargs="*", default=None,
                   help="只处理指定被试（不填则处理所有可用权重）")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cpu")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # ── 扫描可用权重目录 ──────────────────────────────────────────────────────
    ckpt_root = ROOT / args.ckpt_root
    if not ckpt_root.exists():
        print(f"❌ 权重根目录不存在: {ckpt_root}")
        print("   请先确认权重已经放到该目录下，子目录格式：subject_<id>/best_model.pth")
        return

    # 扫描 subject_* 子目录
    subject_dirs = sorted(ckpt_root.glob("subject_*/best_model.pth"))
    if not subject_dirs:
        print(f"❌ 未找到任何 best_model.pth in {ckpt_root}")
        return

    # 解析 subject id
    available = {}
    for p in subject_dirs:
        subj_dir = p.parent.name                    # e.g. "subject_6" or "subject_spNO.1"
        subj_id  = subj_dir.replace("subject_", "") # e.g. "6" or "spNO.1"
        available[subj_id] = p

    if args.subjects:
        targets = {s: available[s] for s in args.subjects if s in available}
        missing = [s for s in args.subjects if s not in available]
        if missing:
            print(f"⚠️  以下被试没有权重文件，跳过: {missing}")
    else:
        targets = available

    print(f"\n找到 {len(targets)} 个被试的权重，开始批量可视化...\n")

    # ── 确定输出子目录 ────────────────────────────────────────────────────────
    group_tag = args.dataset_group
    if args.dataset_group == "casme3":
        group_tag = f"casme3_{args.casme3_num_classes}class"
    base_out = ROOT / args.output / group_tag

    total_samples = 0
    for i, (subj_id, ckpt_path) in enumerate(targets.items()):
        print(f"[{i+1}/{len(targets)}] subject: {subj_id} — {ckpt_path}")
        subj_out = base_out / f"subject_{subj_id}"

        panels = process_subject(
            subject_id       = subj_id,
            ckpt_path        = ckpt_path,
            config           = config,
            dataset_group    = args.dataset_group,
            casme3_num_classes = args.casme3_num_classes,
            processed_root   = args.processed_root,
            out_dir          = subj_out,
            h_target         = args.h_target,
            device           = device,
        )
        total_samples += len(panels)
        print(f"  → {len(panels)} 张样本图  ✓\n")

    print(f"\n✅ 完成！共处理 {len(targets)} 个被试，{total_samples} 个样本")
    print(f"   输出目录: {base_out}")
    print(f"   每个被试子目录下有：")
    print(f"     - 各样本单独 jpg（文件名 = video_name_gradcampp.jpg）")
    print(f"     - _all.jpg（该被试所有样本纵向拼接）")


if __name__ == "__main__":
    main()
