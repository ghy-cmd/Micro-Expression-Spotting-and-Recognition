"""
Grad-CAM++ Visualization for Micro-Expression Recognition
==========================================================
对 ProgressiveGuidedCrossAttentionNet 使用 Grad-CAM++，以人脸图为统一底图，
输出 4 列对比图：

  Col 1: Face          — 原始人脸输入（onset 帧）
  Col 2: Face + Flow   — 人脸叠加光流伪彩色
  Col 3: Face + OF Grad  — 人脸叠加光流分支 Grad-CAM++ 热力图
  Col 4: Face + Face Grad — 人脸叠加人脸分支 Grad-CAM++ 热力图

目标层：face_stages[-2] / of_stages[-2]（倒数第二 Stage，分辨率更高）

使用方式：
    conda run -n pytorch python docs/gradcam_visualization.py \\
        --checkpoint checkpoints/ablations/ablation_face_input_onset/composite/subject_6/best_model.pth \\
        --subject 6 \\
        --config  configs/ablations/ablation_face_input_onset.yaml \\
        --output  docs/gradcam_output \\
        --max_samples 6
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

from datasets.loso_dataset import LOSOMicroExpressionDataset
from models import build_guided_cross_attention_net

CLASS_NAMES_EN = ["Positive", "Negative", "Surprise"]
CLASS_NAMES_CN = ["积极",     "消极",     "惊讶"]


# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM++
# ──────────────────────────────────────────────────────────────────────────────
class GradCAMPlusPlus:
    """
    Grad-CAM++ (Chattopadhay et al., 2018)
    权重使用二/三阶梯度修正，比 Grad-CAM 对局部细节定位更精准。
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients:   torch.Tensor | None = None
        target_layer.register_forward_hook(
            lambda m, inp, out: setattr(self, "_activations", out.detach())
        )
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "_gradients", go[0].detach())
        )

    def compute(
        self,
        face_features: torch.Tensor,
        optical_flow:  torch.Tensor,
        target_class:  int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """
        返回:
            cam       : (H, W) float32，归一化到 [0, 1]
            pred_class: 预测类别
            pred_prob : 预测置信度
        """
        self.model.eval()
        logits, _ = self.model(face_features, optical_flow)
        probs      = F.softmax(logits, dim=1)
        pred_class = int(logits.argmax(dim=1).item())
        pred_prob  = float(probs[0, pred_class].item())

        cls = target_class if target_class is not None else pred_class
        self.model.zero_grad()
        logits[0, cls].backward()

        grads = self._gradients   # (1, C, H, W)
        acts  = self._activations # (1, C, H, W)

        # Grad-CAM++ 权重
        grad2 = grads ** 2
        grad3 = grads ** 3
        denom = 2.0 * grad2 + (acts * grad3).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha   = grad2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)  # (1,C,1,1)

        cam = F.relu((weights * acts).sum(dim=1).squeeze(0))  # (H, W)
        cam = cam.cpu().numpy().astype(np.float32)
        cam -= cam.min()
        if cam.max() > 1e-8:
            cam /= cam.max()
        return cam, pred_class, pred_prob


# ──────────────────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────────────────
def cam_to_heatmap(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """CAM (H,W) [0,1] → BGR JET 热力图，resize 到 (W, H)"""
    cam_r = cv2.resize((cam * 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap(cam_r, cv2.COLORMAP_JET)


def overlay(base: np.ndarray, heat: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    """热力图叠加到底图"""
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)


def flow_to_bgr(flow: np.ndarray) -> np.ndarray:
    """光流 (3, H, W) → HSV 伪彩色 BGR"""
    u, v = flow[0], flow[1]
    angle    = (np.arctan2(v, u) + np.pi) / (2 * np.pi)
    mag_norm = np.clip(np.sqrt(u**2 + v**2) / (np.sqrt(u**2 + v**2).max() + 1e-8), 0, 1)
    hsv = np.zeros((*u.shape, 3), dtype=np.float32)
    hsv[..., 0] = angle * 179
    hsv[..., 1] = mag_norm * 255
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def face_feat_to_bgr(feat: torch.Tensor) -> np.ndarray:
    """人脸特征 (256, 64, 64) → channel-mean 伪彩色 BGR"""
    fm = feat.cpu().numpy().mean(axis=0)
    fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
    return cv2.applyColorMap((fm * 255).astype(np.uint8), cv2.COLORMAP_BONE)


def _load_frame(video_name: str, frame_no: int, frame_prefix: str, dataset: str, subject: str | None = None) -> np.ndarray | None:
    """通用帧加载：frame_prefix 为 'apex_frame' 或 'onset_frame'"""
    base_map = {
        "SAMM":    ROOT / "data/processed/samm_cropped_faces",
        "CASME2":  ROOT / "data/processed/casme2_cropped_faces",
        "SMIC_HS": ROOT / "data/processed/smic_hs_cropped_faces",
        "CASME3":  ROOT / "data/processed/casme3_cropped_faces",
    }
    base = base_map.get(dataset)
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


def load_face_crop(video_name: str, apex_frame: int, dataset: str, subject: str | None = None) -> np.ndarray | None:
    """从裁剪人脸目录加载 apex 帧，找不到返回 None"""
    base_map = {
        "SAMM":    ROOT / "data/processed/samm_cropped_faces",
        "CASME2":  ROOT / "data/processed/casme2_cropped_faces",
        "SMIC_HS": ROOT / "data/processed/smic_hs_cropped_faces",
        "CASME3":  ROOT / "data/processed/casme3_cropped_faces",
    }
    return _load_frame(video_name, apex_frame, "apex_frame", dataset, subject)


def load_onset_crop(video_name: str, onset_frame: int, dataset: str, subject: str | None = None) -> np.ndarray | None:
    """从裁剪人脸目录加载 onset 帧，找不到返回 None"""
    return _load_frame(video_name, onset_frame, "onset_frame", dataset, subject)


def add_title(img: np.ndarray, title: str, bar_h: int = 30) -> np.ndarray:
    bar = np.zeros((bar_h, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, title, (6, bar_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def resize_h(img: np.ndarray, h: int) -> np.ndarray:
    r = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * r)), h))


def last_conv(module: torch.nn.Module) -> torch.nn.Conv2d | None:
    convs = [m for m in module.modules() if isinstance(m, torch.nn.Conv2d)]
    return convs[-1] if convs else None


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",     required=True)
    p.add_argument("--subject",        required=True)
    p.add_argument("--config",         required=True)
    p.add_argument("--output",         default="docs/gradcam_output")
    p.add_argument("--max_samples",    type=int, default=6)
    p.add_argument("--processed_root", default="data/processed")
    p.add_argument("--h_target",       type=int, default=224)
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = torch.device("cpu")

    # ── 模型 ──────────────────────────────────────────────────────────────────
    with open(args.config) as f:
        config = yaml.safe_load(f)

    model = build_guided_cross_attention_net(**config["model"]).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd    = ckpt.get("model_state_dict", ckpt)
    sd    = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"✅ 权重加载: {args.checkpoint}")

    # ── 目标层（倒数第二 Stage）──────────────────────────────────────────────
    face_layer = last_conv(model.face_stages[-2])
    of_layer   = last_conv(model.of_stages[-2])
    print(f"人脸目标层（倒数第二 Stage）: {face_layer}")
    print(f"光流目标层（倒数第二 Stage）: {of_layer}")

    cam_face = GradCAMPlusPlus(model, face_layer)
    cam_of   = GradCAMPlusPlus(model, of_layer)

    # ── 数据集 ────────────────────────────────────────────────────────────────
    dataset = LOSOMicroExpressionDataset(
        dataset_group="composite",
        test_subjects=[str(args.subject)],
        processed_root=args.processed_root,
        mode="test",
        verbose=True,
    )
    n = min(args.max_samples, len(dataset))
    print(f"\n开始 Grad-CAM++ 可视化，共 {n} 个样本...\n")

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    all_panels = []

    for idx in range(n):
        features, label = dataset[idx]
        info = dataset.get_sample_info(idx)

        face_feat = features["face_features"].unsqueeze(0).to(device)  # (1,2,256,64,64)
        of_feat   = features["optical_flow"].unsqueeze(0).to(device)   # (1,3,H,W)

        video   = info["video_name"]
        apex    = info.get("apex_frame", 0)
        ds_name = info["dataset"]
        h       = args.h_target

        # ── 人脸底图（apex 帧）────────────────────────────────────────────────
        face_crop = load_face_crop(video, apex, ds_name, subject=info.get("subject"))
        if face_crop is not None:
            face_base = cv2.resize(face_crop, (224, 224))
        else:
            face_base = cv2.resize(face_feat_to_bgr(face_feat[0, 0]), (224, 224))
        H_fc, W_fc = face_base.shape[:2]

        # ── 起始帧（onset 帧）────────────────────────────────────────────────────
        onset      = info.get("onset_frame", 0)
        onset_crop = load_onset_crop(video, onset, ds_name, subject=info.get("subject"))
        if onset_crop is not None:
            onset_base = cv2.resize(onset_crop, (224, 224))
        else:
            onset_base = face_base.copy()  # 找不到则用 apex 帧代替

        # ── 光流伪彩色（resize 到人脸尺寸）──────────────────────────────────
        flow_np  = of_feat[0].cpu().numpy()
        flow_bgr = cv2.resize(flow_to_bgr(flow_np), (W_fc, H_fc))

        # ── Grad-CAM++ ────────────────────────────────────────────────────────
        cam_face_map, pred_cls, pred_prob = cam_face.compute(face_feat.clone(), of_feat.clone())
        cam_of_map,   _,        _         = cam_of.compute(face_feat.clone(), of_feat.clone())

        ok_str = "OK" if pred_cls == label else "WRONG"
        print(f"[{idx+1}/{n}] {video}  true={CLASS_NAMES_CN[label]}  "
              f"pred={CLASS_NAMES_CN[pred_cls]}({pred_prob:.2f})  [{ok_str}]")

        # ── 5 列图像合成 ──────────────────────────────────────────────────────
        # Col 0: 起始帧
        col0 = onset_base.copy()

        # Col 1: 原始人脸（apex 帧）
        col1 = face_base.copy()

        # Col 2: 人脸 + 光流叠加
        col2 = overlay(face_base, flow_bgr, alpha=0.45)

        # Col 3: 人脸 + 光流分支 Grad-CAM++ 热力图
        heat_of   = cam_to_heatmap(cam_of_map,   (W_fc, H_fc))
        col3 = overlay(face_base, heat_of, alpha=0.50)

        # Col 4: 人脸 + 人脸分支 Grad-CAM++ 热力图
        heat_face = cam_to_heatmap(cam_face_map, (W_fc, H_fc))
        col4 = overlay(face_base, heat_face, alpha=0.50)

        # 加标题栏
        col0 = add_title(resize_h(col0, h), "Onset Frame")
        col1 = add_title(resize_h(col1, h), "Face (Apex)")
        col2 = add_title(resize_h(col2, h), "Face + Flow")
        col3 = add_title(resize_h(col3, h), "Face + OF Grad-CAM++")
        col4 = add_title(resize_h(col4, h), "Face + Face Grad-CAM++")

        panel = np.hstack([col0, col1, col2, col3, col4])

        # 底部信息栏
        info_line = (f"  {video}   True:{CLASS_NAMES_EN[label]}  "
                     f"Pred:{CLASS_NAMES_EN[pred_cls]}({pred_prob:.2f})  [{ok_str}]")
        info_bar = np.zeros((26, panel.shape[1], 3), dtype=np.uint8)
        cv2.putText(info_bar, info_line, (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 255), 1, cv2.LINE_AA)
        panel = np.vstack([panel, info_bar])

        single_path = out_dir / f"{video}_gradcampp.jpg"
        cv2.imwrite(str(single_path), panel)
        print(f"  → {single_path}")

        all_panels.append(panel)

    # ── 汇总大图 ──────────────────────────────────────────────────────────────
    if all_panels:
        max_w = max(p.shape[1] for p in all_panels)
        padded = [np.hstack([p, np.zeros((p.shape[0], max_w - p.shape[1], 3), np.uint8)])
                  if p.shape[1] < max_w else p for p in all_panels]
        big = np.vstack(padded)
        big_path = out_dir / "gradcampp_all.jpg"
        cv2.imwrite(str(big_path), big)
        print(f"\n✅ 汇总图: {big_path}  ({big.shape[1]}×{big.shape[0]} px)")
        print("   列说明: [Face | Face+Flow | Face+OF Grad-CAM++ | Face+Face Grad-CAM++]")


if __name__ == "__main__":
    main()
