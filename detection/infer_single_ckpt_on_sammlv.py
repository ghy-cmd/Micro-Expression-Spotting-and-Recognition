"""detection/infer_single_ckpt_on_sammlv.py

用单个 checkpoint 对 SAMM-LV 全部视频进行推理 + 后处理 + 可视化，
并输出全局 TP/FP/FN/Precision/Recall/F1 指标。

典型用途：跨数据集泛化评估——例如用 CASME3LV 训练的模型推 SAMM-LV。

用法示例
─────────────────────────────────────────────────────────────────
# 用 casme3lv_full epoch_5 模型推 SAMM-LV（CASME3LV 训练时 fps=30）
python detection/infer_single_ckpt_on_sammlv.py \\
    --ckpt checkpoints/detection_ablation_casme3lv_full/subject_spNO.1/epoch_5.pth \\
    --output results/visualize_spotting/casme3lv_full_on_sammlv \\
    --device cuda

# 指定外部 config（ckpt 内无嵌入 config 时使用）
python detection/infer_single_ckpt_on_sammlv.py \\
    --ckpt checkpoints/detection_ablation_casme3lv_full/subject_spNO.1/epoch_5.pth \\
    --config results/detection_ablations_casme3lv/configs/full.yaml \\
    --output results/visualize_spotting/casme3lv_full_on_sammlv

# 强制重新推理（覆盖缓存）
python detection/infer_single_ckpt_on_sammlv.py --ckpt ... --force_infer

# 调试：只处理前 3 个视频
python detection/infer_single_ckpt_on_sammlv.py --ckpt ... --limit_videos 3
─────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml

# ── 项目根目录加入 sys.path ────────────────────────────────────────────────
_SCRIPT_DIR   = Path(__file__).resolve().parent   # detection/
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── 各模块的真实 import 路径 ───────────────────────────────────────────────
from detection.multiscale_detector import MultiScaleTemporalDetector
from detection.sammlv_longvideo_infer import scan_video_frame_ranges_from_cropped
from detection.sammlv_gt import load_sammlv_micro_gt_intervals          # 真实来源
from detection.sammlv_gt_all import load_sammlv_all_gt_intervals        # 真实来源
from detection.spotting_eval import (
    Interval,
    compute_k_p_from_gt,
    eval_iou05,
    eval_with_overlap,
    filter_macro_only_intervals,
)
from detection.visualize_spotting_results import (
    _infer_one_video,
    _visualize_video,
    _visualize_summary,
    # 后处理常量（SAMM-LV 200fps 标准参数，来自 visualize_spotting_results）
    POST_P, POST_EXTEND_BEFORE, POST_EXTEND_AFTER,
    POST_MAX_DUR_SEC, POST_SMOOTH_MULT,
    FPS, WINDOW_SEC, STRIDE_SEC,
    PROCESSED_ROOT, DATA_ROOT, OUTPUT_DIR,
)
from models.feature_extractor import FeatureExtractorWrapper


# ── 默认 face model 路径 ──────────────────────────────────────────────────
_DEFAULT_FACE_MODEL = str(
    _PROJECT_ROOT / "weights/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl"
)


def _load_model_from_ckpt(ckpt_path: Path, config_path: Optional[Path], device: str):
    """加载 MultiScaleTemporalDetector，自动推导 num_classes 和推理配置。

    Returns:
        (model, fps, window_sec, stride_sec)
    """
    print(f"[INFO] 加载 checkpoint: {ckpt_path}")
    ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    # 优先使用 ckpt 内嵌 config，其次外部指定，最后退回默认
    cfg = ckpt_obj.get("config", None)
    if cfg is not None:
        print(f"[INFO] 使用 ckpt 内嵌 config")
    elif config_path is not None and config_path.exists():
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        print(f"[INFO] 使用外部 config: {config_path}")
    else:
        fallback = _PROJECT_ROOT / "results/detection_ablations_sammlv_new/configs/full.yaml"
        with open(fallback, "r") as f:
            cfg = yaml.safe_load(f)
        print(f"[WARN] 未找到 config，退回默认: {fallback}")

    model_cfg = cfg.get("model", {})
    sp_cfg    = cfg.get("spotting_eval", {})
    data_cfg  = cfg.get("data", {})

    # 从 state_dict 直接读 num_classes，避免 config 与 ckpt 不一致
    state = ckpt_obj.get("model_state_dict", ckpt_obj)
    _cls_key = None
    if isinstance(state, dict):
        if "classifier.3.weight" in state:
            _cls_key = "classifier.3.weight"
        elif "guided_net.classifier.3.weight" in state:
            _cls_key = "guided_net.classifier.3.weight"
    num_classes = int(state[_cls_key].shape[0]) if _cls_key else model_cfg.get("num_classes", 4)

    model = MultiScaleTemporalDetector(
        num_classes=num_classes,
        guided_net_config={
            "num_classes":         num_classes,
            "stage_channels":      model_cfg.get("stage_channels",      [64, 96, 192, 384]),
            "stage_blocks":        model_cfg.get("stage_blocks",         [2, 2, 3, 2]),
            "guidance_layers":     model_cfg.get("guidance_layers",      [1, 1, 1, 1]),
            "num_heads":           model_cfg.get("num_heads",            16),
            "transformer_dropout": model_cfg.get("transformer_dropout",  0.0),
            "sr_ratios":           model_cfg.get("sr_ratios",            [4, 2, 1, 1]),
            "cnn_dropout":         model_cfg.get("cnn_dropout",          0.0),
            "classifier_dropout":  model_cfg.get("classifier_dropout",   0.0),
            "ablation":            model_cfg.get("ablation",             {}),
        },
        scales        = model_cfg.get("scales",        [0.025, 0.1, 0.2, 0.4]),
        share_weights = model_cfg.get("share_weights", True),
        fusion_type   = model_cfg.get("fusion_type",   "attention"),
        use_dual_task = model_cfg.get("use_dual_task", True),
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    fps        = int(data_cfg.get("fps", FPS))
    window_sec = float(sp_cfg.get("window_sec", WINDOW_SEC))
    stride_sec = float(sp_cfg.get("stride_sec", STRIDE_SEC))

    print(f"[INFO] 模型加载完成  classes={num_classes}  ckpt_fps={fps}  "
          f"window={window_sec}s  stride={stride_sec}s")
    return model, fps, window_sec, stride_sec


def _write_csv_row(
    csv_path: Path,
    ckpt_path: Path,
    cls_filter: bool,
    fps: int,
    m_overlap: dict,
    m_iou05: dict,
) -> None:
    """将本次评估结果追加写入 CSV（首次运行自动写表头）。

    每行对应一次 infer_single_ckpt_on_sammlv.py 的完整运行，包含：
    - 基本信息：checkpoint、cls_filter、fps
    - overlap 指标：F1 / P / R / TP / FP / FN、情绪 Acc / Macro-F1
    - iou05 指标：F1 / P / R / TP / FP / FN、情绪 Acc / Macro-F1
    - per-class F1（iou05）：positive / negative / surprise / others / neutral
    """
    # ── 表头定义（与 row 中 key 顺序一致）──────────────────────────────
    CLS_NAMES = ["positive", "negative", "surprise", "others", "neutral"]
    header = [
        "checkpoint", "cls_filter", "fps",
        # overlap
        "ov_f1", "ov_p", "ov_r", "ov_tp", "ov_fp", "ov_fn",
        "ov_emo_n", "ov_emo_acc", "ov_emo_macro_f1",
        # iou05
        "iou_f1", "iou_p", "iou_r", "iou_tp", "iou_fp", "iou_fn",
        "iou_mean_iou", "iou_fp_macro",
        "iou_emo_n", "iou_emo_acc", "iou_emo_macro_f1",
        # per-class F1 (iou05)
        *[f"iou_f1_{c}" for c in CLS_NAMES],
        *[f"iou_p_{c}"  for c in CLS_NAMES],
        *[f"iou_r_{c}"  for c in CLS_NAMES],
    ]

    pc = m_iou05.get("emotion_per_class", {})

    row: dict = {
        "checkpoint":       str(ckpt_path),
        "cls_filter":       cls_filter,
        "fps":              fps,
        # overlap
        "ov_f1":            round(m_overlap["f1"],        4),
        "ov_p":             round(m_overlap["precision"],  4),
        "ov_r":             round(m_overlap["recall"],     4),
        "ov_tp":            m_overlap["tp"],
        "ov_fp":            m_overlap["fp"],
        "ov_fn":            m_overlap["fn"],
        "ov_emo_n":         m_overlap.get("emotion_n",   0),
        "ov_emo_acc":       round(m_overlap["emotion_acc"], 4) if m_overlap.get("emotion_acc") is not None else "",
        "ov_emo_macro_f1":  round(m_overlap["emotion_f1"],  4) if m_overlap.get("emotion_f1")  is not None else "",
        # iou05
        "iou_f1":           round(m_iou05["f1"],          4),
        "iou_p":            round(m_iou05["precision"],    4),
        "iou_r":            round(m_iou05["recall"],       4),
        "iou_tp":           m_iou05["tp"],
        "iou_fp":           m_iou05["fp"],
        "iou_fn":           m_iou05["fn"],
        "iou_mean_iou":     round(m_iou05.get("mean_iou", 0.0), 4),
        "iou_fp_macro":     m_iou05.get("fp_macro", 0),
        "iou_emo_n":        m_iou05.get("emotion_n",  0),
        "iou_emo_acc":      round(m_iou05["emotion_acc"], 4) if m_iou05.get("emotion_acc") is not None else "",
        "iou_emo_macro_f1": round(m_iou05["emotion_f1"],  4) if m_iou05.get("emotion_f1")  is not None else "",
        # per-class F1 (iou05)
        **{f"iou_f1_{c}": round(pc[c]["f1"],        3) if c in pc else "" for c in CLS_NAMES},
        **{f"iou_p_{c}":  round(pc[c]["precision"],  3) if c in pc else "" for c in CLS_NAMES},
        **{f"iou_r_{c}":  round(pc[c]["recall"],     3) if c in pc else "" for c in CLS_NAMES},
    }

    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="用单个 checkpoint 对 SAMM-LV 全部视频推理 + 评估",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ckpt", required=True,
        help="checkpoint 路径，例如 checkpoints/detection_ablation_casme3lv_full/subject_spNO.1/epoch_5.pth",
    )
    parser.add_argument(
        "--config", default=None,
        help="外部 config yaml 路径（ckpt 内无嵌入 config 时使用）",
    )
    parser.add_argument(
        "--output",
        default=str(_PROJECT_ROOT / "results/visualize_spotting/single_ckpt_on_sammlv"),
        help="输出目录",
    )
    parser.add_argument("--processed_root", default=PROCESSED_ROOT,      help="预处理数据根目录")
    parser.add_argument("--data_root",      default=DATA_ROOT,           help="原始数据集根目录")
    parser.add_argument("--device",         default="cpu",               help="推理设备（cpu / cuda）")
    parser.add_argument("--face_model",     default=_DEFAULT_FACE_MODEL, help="人脸特征提取器权重路径")
    parser.add_argument("--force_infer",    action="store_true",         help="强制重新推理（覆盖缓存）")
    parser.add_argument("--limit_videos",   type=int, default=None,      help="调试：最多处理 N 个视频")
    parser.add_argument(
        "--fps", type=int, default=200,
        help="推理时使用的帧率（默认 200，即 SAMM-LV 实际帧率）；"
             "会覆盖 ckpt config 中的训练 fps",
    )
    cls_filter_group = parser.add_mutually_exclusive_group()
    cls_filter_group.add_argument(
        "--cls_filter",    dest="cls_filter", action="store_true",
        help="开启 neutral 类过滤（默认开启）：丢弃区间内 neutral 概率最高的预测区间",
    )
    cls_filter_group.add_argument(
        "--no_cls_filter", dest="cls_filter", action="store_false",
        help="关闭 neutral 类过滤（适用于不含 neutral 类的 4 类 ckpt）",
    )
    parser.set_defaults(cls_filter=True)   # 互斥组 default 必须用 set_defaults
    args = parser.parse_args()

    ckpt_path   = Path(args.ckpt)
    config_path = Path(args.config) if args.config else None
    output_dir  = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载模型 ──────────────────────────────────────────────────────────
    model, ckpt_fps, window_sec, stride_sec = _load_model_from_ckpt(
        ckpt_path, config_path, args.device
    )
    # 推理 fps 使用目标数据集的实际帧率（而非训练时的 fps）
    fps = args.fps
    print(f"[INFO] 推理 fps={fps}（ckpt 训练 fps={ckpt_fps}，已覆盖）")

    # ── 加载 GT 和帧范围 ───────────────────────────────────────────────────
    print("\n[Step 1/3] 加载 SAMM-LV GT...")
    gt_micro = load_sammlv_micro_gt_intervals(
        data_root=args.data_root, processed_root=args.processed_root)
    gt_all   = load_sammlv_all_gt_intervals(
        data_root=args.data_root, processed_root=args.processed_root)
    video_ranges = scan_video_frame_ranges_from_cropped(processed_root=args.processed_root)

    global_k_p = compute_k_p_from_gt(gt_micro)
    print(f"  GT micro 区间: {sum(len(v) for v in gt_micro.values())}  "
          f"k_p={global_k_p}  视频数: {len(video_ranges)}")

    # ── 初始化 feature extractor ──────────────────────────────────────────
    print("\n[Step 2/3] 初始化 feature extractor...")
    feature_extractor = FeatureExtractorWrapper(args.face_model, device=args.device)

    # _infer_one_video 内部用 visualize_spotting_results.USE_CLS_FILTER 控制 neutral 过滤。
    # 通过 --cls_filter / --no_cls_filter 开关在运行时覆盖该全局常量，必须在推理前设置。
    import detection.visualize_spotting_results as _vsr
    _vsr.USE_CLS_FILTER = args.cls_filter
    print(f"[INFO] USE_CLS_FILTER={args.cls_filter}"
          f"{'（neutral 类过滤开启）' if args.cls_filter else '（neutral 类过滤关闭）'}")

    # ── 逐视频推理 ─────────────────────────────────────────────────────────
    video_list = sorted(gt_micro.keys())
    if args.limit_videos:
        video_list = video_list[:args.limit_videos]
    print(f"\n[Step 3/3] 开始推理 / 读取缓存（{len(video_list)} 个视频）...\n")

    # subject 统一用 "all"（仅影响缓存子目录命名）
    SUBJECT = "all"

    pred_by_video:      Dict[str, List[Interval]] = {}
    cls_probs_by_video: Dict[str, tuple]          = {}

    for vid_name in video_list:
        frame_range = video_ranges.get(vid_name)
        if frame_range is None:
            print(f"  [SKIP] {vid_name}: 找不到裁剪帧目录")
            continue

        try:
            per_frame_det, per_frame_cls, pred_global, frame_offset = _infer_one_video(
                model=model,
                subject=SUBJECT,
                video_name=vid_name,
                frame_range=frame_range,
                feature_extractor=feature_extractor,
                k_p=global_k_p,
                device=args.device,
                output_dir=output_dir,
                force_infer=args.force_infer,
                fps=fps,
                window_sec=window_sec,
                stride_sec=stride_sec,
                p=POST_P,
                max_duration_sec=POST_MAX_DUR_SEC,
                cropped_subdir="sammlv_cropped_faces",
                processed_root=args.processed_root,
                post_p=POST_P,
                post_extend_before=POST_EXTEND_BEFORE,
                post_extend_after=POST_EXTEND_AFTER,
                post_max_duration_sec=POST_MAX_DUR_SEC,
                post_smooth_mult=POST_SMOOTH_MULT,
            )
        except Exception as e:
            print(f"  [ERR] {vid_name} 推理失败: {e}")
            traceback.print_exc()
            continue

        # 宏表情 GT
        all_info = gt_all.get(vid_name, {})
        micro_gt = gt_micro.get(vid_name, [])
        macro_gt = [
            Interval(onset=iv.onset, offset=iv.offset)
            for iv in all_info.get("macro", [])
        ]

        # 过滤掉只与宏表情重叠、不与微表情重叠的预测区间
        pred_global = filter_macro_only_intervals(
            pred_intervals=pred_global,
            micro_gt=micro_gt,
            macro_gt=macro_gt,
        )

        pred_by_video[vid_name]      = pred_global
        cls_probs_by_video[vid_name] = (per_frame_cls, frame_offset)

        # 可视化
        vis_out = output_dir / f"subject_{SUBJECT}" / f"{vid_name}.png"
        _visualize_video(
            video_name=vid_name,
            per_frame_det=per_frame_det,
            per_frame_cls=per_frame_cls,
            frame_offset=frame_offset,
            pred_intervals=pred_global,
            micro_intervals=micro_gt,
            macro_intervals=macro_gt,
            subject=SUBJECT,
            output_path=vis_out,
            k_p=global_k_p,
        )

        print(f"  {vid_name:22s}  pred={len(pred_global):3d}  gt={len(micro_gt):3d}")

    # ── 评估：overlap + IoU≥0.5 双指标 ───────────────────────────────────
    gt_typed_by_video = {
        vn: gt_all.get(vn, {}).get("micro", []) + gt_all.get(vn, {}).get("other", [])
        for vn in pred_by_video
    }
    macro_gt_by_video = {
        vn: [Interval(onset=iv.onset, offset=iv.offset)
             for iv in gt_all.get(vn, {}).get("macro", [])]
        for vn in pred_by_video
    }
    gt_micro_filtered = {vn: gt_micro[vn] for vn in pred_by_video}

    m_overlap = eval_with_overlap(
        pred_by_video=pred_by_video,
        gt_by_video=gt_micro_filtered,
        gt_typed_by_video=gt_typed_by_video,
        cls_probs_by_video=cls_probs_by_video,
    )
    m_iou05 = eval_iou05(
        pred_by_video=pred_by_video,
        gt_by_video=gt_micro_filtered,
        macro_gt_by_video=macro_gt_by_video,
        gt_typed_by_video=gt_typed_by_video,
        cls_probs_by_video=cls_probs_by_video,
    )

    # 汇总可视化图
    _visualize_summary(
        subject_metrics={SUBJECT: m_overlap},
        output_path=output_dir / "summary.png",
    )

    # ── 打印结果 ───────────────────────────────────────────────────────────
    print()
    print("=" * 64)
    print(f"SAMM-LV 全局评估结果")
    print(f"  checkpoint : {ckpt_path}")
    print(f"  [overlap]  F1={m_overlap['f1']:.4f}  P={m_overlap['precision']:.4f}  "
          f"R={m_overlap['recall']:.4f}  TP={m_overlap['tp']} FP={m_overlap['fp']} FN={m_overlap['fn']}")
    print(f"  [iou≥0.5]  F1={m_iou05['f1']:.4f}  P={m_iou05['precision']:.4f}  "
          f"R={m_iou05['recall']:.4f}  TP={m_iou05['tp']} FP={m_iou05['fp']} FN={m_iou05['fn']}")

    # ── 情绪识别指标（仅 TP 样本） ──────────────────────────────────────────
    if m_iou05.get("emotion_n", 0) > 0:
        print(f"\n  [情绪识别 on TP, IoU≥0.5]  n={m_iou05['emotion_n']}")
        print(f"    Accuracy   = {m_iou05['emotion_acc']:.4f}")
        print(f"    Macro-F1   = {m_iou05['emotion_f1']:.4f}")
        print(f"    Per-class F1:")
        for cls_name, v in m_iou05.get("emotion_per_class", {}).items():
            print(f"      {cls_name:10s}  P={v['precision']:.3f}  R={v['recall']:.3f}  "
                  f"F1={v['f1']:.3f}  support={v['support']}")
        print(f"    混淆矩阵 (top):")
        for entry in m_iou05.get("emotion_confusion", [])[:8]:
            print(f"      GT={entry['gt']:10s} → Pred={entry['pred']:10s}  count={entry['count']}")
    if m_overlap.get("emotion_n", 0) > 0:
        print(f"\n  [情绪识别 on TP, overlap]  n={m_overlap['emotion_n']}")
        print(f"    Accuracy   = {m_overlap['emotion_acc']:.4f}")
        print(f"    Macro-F1   = {m_overlap['emotion_f1']:.4f}")

    print(f"\n  输出目录   : {output_dir.resolve()}")
    print("=" * 64)

    # ── 保存 JSON ─────────────────────────────────────────────────────────
    metrics_out = output_dir / "emotion_metrics.json"
    save_data = {
        "checkpoint": str(ckpt_path),
        "cls_filter": args.cls_filter,
        "fps": fps,
        "iou05": {
            "f1":           m_iou05["f1"],
            "precision":    m_iou05["precision"],
            "recall":       m_iou05["recall"],
            "tp":           m_iou05["tp"],
            "fp":           m_iou05["fp"],
            "fn":           m_iou05["fn"],
            "fp_macro":     m_iou05.get("fp_macro", 0),
            "mean_iou":     m_iou05.get("mean_iou", 0.0),
            "emotion_n":    m_iou05.get("emotion_n", 0),
            "emotion_acc":  m_iou05.get("emotion_acc", None),
            "emotion_f1":   m_iou05.get("emotion_f1", None),
            "emotion_per_class":  m_iou05.get("emotion_per_class", {}),
            "emotion_confusion":  m_iou05.get("emotion_confusion", []),
        },
        "overlap": {
            "f1":           m_overlap["f1"],
            "precision":    m_overlap["precision"],
            "recall":       m_overlap["recall"],
            "tp":           m_overlap["tp"],
            "fp":           m_overlap["fp"],
            "fn":           m_overlap["fn"],
            "emotion_n":    m_overlap.get("emotion_n", 0),
            "emotion_acc":  m_overlap.get("emotion_acc", None),
            "emotion_f1":   m_overlap.get("emotion_f1", None),
            "emotion_per_class":  m_overlap.get("emotion_per_class", {}),
            "emotion_confusion":  m_overlap.get("emotion_confusion", []),
        },
    }
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"  情绪识别指标已保存: {metrics_out}")

    # ── 保存 / 追加 CSV ───────────────────────────────────────────────────
    # CSV 固定路径（--output 目录下），每次运行追加一行，方便跨实验汇总对比。
    # 若需要写到其他位置，可加 --csv_path 参数（此处暂用输出目录下固定名）。
    csv_out = output_dir / "results.csv"
    _write_csv_row(csv_out, ckpt_path, args.cls_filter, fps, m_overlap, m_iou05)
    print(f"  CSV 结果已追加: {csv_out}")


if __name__ == "__main__":
    main()
