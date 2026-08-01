"""detection/run_ablation_visualize.py

批量对 checkpoints/ 下所有消融实验配置运行 visualize_spotting_results.run_all()。

自动发现逻辑：
  扫描 --ckpt_root（默认 checkpoints/）下的所有直接子目录，
  若该目录下存在至少一个 subject_*/{ckpt_name}，则认为是一个有效的实验配置，
  对其调用 run_all()，输出到 --output_root/{实验配置名}/。

用法示例
─────────────────────────────────────────────────────────────────
# 运行所有实验（跳过已有缓存的视频）
python detection/run_ablation_visualize.py --device cuda

# 使用 epoch_5.pth 进行推理
python detection/run_ablation_visualize.py --device cuda --ckpt_name epoch_5.pth

# 跑 casme3lv 相关的消融（使用 epoch_5.pth）
python detection/run_ablation_visualize.py --device cuda --dataset casme3lv \
    --ckpt_name epoch_5.pth --filter casme3lv

# 只跑 sammlv 相关的消融
python detection/run_ablation_visualize.py --device cuda:3 --filter sammlv

# 只跑指定实验（子串匹配目录名）
python detection/run_ablation_visualize.py --device cuda \
    --filter scales_02_04_08_12 single_task

# 跳过指定实验
python detection/run_ablation_visualize.py --device cuda \
    --exclude ablations casme3lv

# 强制重新推理（覆盖已有缓存）
python detection/run_ablation_visualize.py --device cuda --force_infer

# 调试：每个实验只处理前2条视频，只跑某几个被试
python detection/run_ablation_visualize.py --device cuda --limit_videos 2 \
    --subjects 006 007 --filter sammlv_full
─────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# ── 项目根目录加入 sys.path ────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent   # detection/
_PROJECT_ROOT = _SCRIPT_DIR.parent              # micro-expression/
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from detection.visualize_spotting_results import run_all


# ────────────────────────────────────────────────
# 工具：发现所有有效的实验配置目录
# ────────────────────────────────────────────────
def discover_experiments(
    ckpt_root: Path,
    filter_keywords: Optional[List[str]] = None,
    exclude_keywords: Optional[List[str]] = None,
    ckpt_name: str = 'best_model.pth',
) -> List[Path]:
    """扫描 ckpt_root 下的直接子目录，返回所有含 subject_*/{ckpt_name} 的目录。

    Args:
        filter_keywords : 若指定，目录名必须包含其中至少一个关键词（子串匹配）
        exclude_keywords: 若指定，目录名包含其中任意一个关键词则跳过
        ckpt_name       : 权重文件名，默认 best_model.pth
    """
    valid: List[Path] = []
    for exp_dir in sorted(ckpt_root.iterdir()):
        if not exp_dir.is_dir():
            continue

        # 至少有一个 subject_*/{ckpt_name}
        has_ckpt = any(
            (subj_dir / ckpt_name).exists()
            for subj_dir in exp_dir.iterdir()
            if subj_dir.is_dir()
        )
        if not has_ckpt:
            continue

        name = exp_dir.name

        # 过滤（白名单）
        if filter_keywords:
            if not any(kw in name for kw in filter_keywords):
                continue

        # 排除（黑名单）
        if exclude_keywords:
            if any(kw in name for kw in exclude_keywords):
                continue

        valid.append(exp_dir)

    return valid


# ────────────────────────────────────────────────
# 主流程
# ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='批量对 checkpoints/ 下所有消融实验运行 visualize_spotting_results',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--ckpt_root',      default='checkpoints',
                        help='checkpoints 根目录（扫描其直接子目录）')
    parser.add_argument('--output_root',    default='results/visualize_spotting',
                        help='输出根目录，每个实验生成 {output_root}/{实验名}/ 子目录')
    parser.add_argument('--processed_root', default='data/processed',
                        help='预处理数据根目录')
    parser.add_argument('--data_root',      default='datasets',
                        help='原始数据根目录')
    parser.add_argument('--device',         default='cpu',
                        help='推理设备（cpu / cuda）')
    parser.add_argument('--dataset',        default='sammlv',
                        choices=['sammlv', 'casme3lv'],
                        help='数据集名称，影响 GT 加载和推理帧目录')
    parser.add_argument('--limit_videos',   type=int, default=None,
                        help='每个被试最多处理的视频数（调试用）')
    parser.add_argument('--subjects',       nargs='+', default=None,
                        help='只处理指定被试，例如 --subjects 006 007')
    parser.add_argument('--force_infer',    action='store_true',
                        help='强制重新推理（即使缓存存在也覆盖）')
    parser.add_argument('--filter',         nargs='+', default=None,
                        metavar='KW',
                        help='只跑目录名包含指定关键词的实验（子串，可多个）')
    parser.add_argument('--exclude',        nargs='+', default=None,
                        metavar='KW',
                        help='跳过目录名包含指定关键词的实验（子串，可多个）')
    parser.add_argument('--ckpt_name',      default='best_model.pth',
                        help='每个被试目录下使用的权重文件名（如 epoch_5.pth）')
    parser.add_argument('--dry_run',        action='store_true',
                        help='只列出将要处理的实验目录，不实际运行')
    args = parser.parse_args()

    ckpt_root  = Path(args.ckpt_root)
    output_root = Path(args.output_root)

    if not ckpt_root.exists():
        print(f"[ERR] checkpoints 根目录不存在: {ckpt_root}")
        sys.exit(1)

    # ── 发现实验目录 ──────────────────────────────────────────────────────
    experiments = discover_experiments(
        ckpt_root,
        filter_keywords=args.filter,
        exclude_keywords=args.exclude,
        ckpt_name=args.ckpt_name,
    )

    if not experiments:
        print(f"[WARN] 未发现任何有效实验目录（在 {ckpt_root} 下）")
        sys.exit(0)

    print(f"发现 {len(experiments)} 个实验配置：")
    for i, exp in enumerate(experiments, 1):
        print(f"  [{i:2d}] {exp.name}")

    if args.dry_run:
        print("\n[dry_run] 仅列出，不实际运行。")
        sys.exit(0)

    print()

    # ── 记录汇总结果 ──────────────────────────────────────────────────────
    summary_records: List[dict] = []
    start_ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    for idx, exp_dir in enumerate(experiments, 1):
        exp_name   = exp_dir.name                  # checkpoint 目录名，即实验标识
        output_dir = output_root                   # run_all 内部会自动追加 exp_name 子目录

        print(f"\n{'='*70}")
        print(f"[{idx}/{len(experiments)}]  实验: {exp_name}")
        print(f"  ckpt  → {exp_dir}")
        print(f"  output→ {output_dir / exp_name}")
        print(f"{'='*70}")

        try:
            result = run_all(
                ckpt_root=str(exp_dir),
                processed_root=args.processed_root,
                data_root=args.data_root,
                output_dir=str(output_dir),
                device=args.device,
                limit_videos=args.limit_videos,
                subjects_filter=args.subjects,
                force_infer=args.force_infer,
                ckpt_name=args.ckpt_name,
                dataset=args.dataset,
            )
            status = 'ok'
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\n[ERR] 实验 {exp_name} 运行失败: {e}")
            status = f'error: {e}'
            result = None

        record: dict = {
            'experiment': exp_name,
            'ckpt_dir':   str(exp_dir),
            'output_dir': str(output_dir / exp_name),
            'status':     status,
        }
        # 把全局指标也带入汇总
        if result is not None:
            record['metrics'] = result.get('global', {})
        summary_records.append(record)

    # ── 写汇总 JSON ───────────────────────────────────────────────────────
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / f'batch_summary_{start_ts}.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_records, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}")
    ok_count  = sum(1 for r in summary_records if r['status'] == 'ok')
    err_count = len(summary_records) - ok_count
    print(f"批量运行完成：{ok_count} 成功 / {err_count} 失败\n")
    # 打印汇总表格
    header = f"{'实验配置':<52} {'Micro-F1':>8} {'P':>7} {'R':>7} {'TP':>5} {'FP':>5} {'FN':>5}  状态"
    print(header)
    print('-' * len(header))
    for r in summary_records:
        flag = '✓' if r['status'] == 'ok' else '✗'
        m = r.get('metrics', {})
        if m:
            print(
                f"{r['experiment']:<52} "
                f"{m.get('micro_f1', 0):>8.4f} "
                f"{m.get('micro_precision', 0):>7.4f} "
                f"{m.get('micro_recall', 0):>7.4f} "
                f"{m.get('total_tp', 0):>5} "
                f"{m.get('total_fp', 0):>5} "
                f"{m.get('total_fn', 0):>5}  {flag}"
            )
        else:
            print(f"{r['experiment']:<52} {'—':>8} {'—':>7} {'—':>7} {'—':>5} {'—':>5} {'—':>5}  {flag} {r['status']}")
    print(f"\n汇总记录 → {summary_path}")


if __name__ == '__main__':
    main()
