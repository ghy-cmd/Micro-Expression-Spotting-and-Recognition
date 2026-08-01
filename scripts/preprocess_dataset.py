"""
数据集预处理脚本
支持CASME2、SAMM、CASME3、SMIC_HS、SAMM-LV等数据集的预处理

多尺度说明（消融实验工作流）
----------------------------
预处理与训练的 scales 是独立配置的，无需保持一致：

  预处理 (--scales)：提取「超集」特征，一次性落盘。
  训练   (config.model.scales)：从超集中选「子集」训练，随意切换，无需重跑预处理。

推荐工作流：
  # 第一步：一次性提取超集（覆盖所有想要实验的尺度）
  python scripts/preprocess_dataset.py --dataset sammlv --stage extract_features \\
      --scales 0.025 0.05 0.1 0.2 0.4

  # 之后随意修改 config 做消融，不需要重新预处理：
  #   configs/sammlv_detection.yaml:
  #     model:
  #       precomputed_scales: [0.025, 0.05, 0.1, 0.2, 0.4]   # 与 --scales 一致
  #       scales: [0.025, 0.4]                                # 子集，改这里即可
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.processors.casme2_processor import CASME2Processor
from scripts.processors.samm_processor import SAMMProcessor
from scripts.processors.sammlv_processor import SAMMLVProcessor
from scripts.processors.casme3_processor import CASME3Processor
from scripts.processors.casme3lv_processor import CASME3LVProcessor
from scripts.processors.smic_hs_processor import SMICHSProcessor


PROCESSORS = {
    'casme2':    CASME2Processor,
    'samm':      SAMMProcessor,
    'sammlv':    SAMMLVProcessor,
    'casme3':    CASME3Processor,
    'casme3lv':  CASME3LVProcessor,
    'smic_hs':   SMICHSProcessor,
}

# 支持多尺度 extract_features 的数据集（其他数据集暂不涉及长视频检测）
MULTISCALE_DATASETS = {'sammlv', 'casme3lv'}

DEFAULT_SCALES = [0.025, 0.1, 0.2, 0.4]


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='数据集预处理脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument('--dataset', type=str, required=True,
                        choices=list(PROCESSORS.keys()),
                        help='数据集名称')

    parser.add_argument('--stage', type=str, default='all',
                        choices=['annotations', 'detect_apex', 'crop_face', 'extract_features', 'all'],
                        help='预处理阶段')

    parser.add_argument('--data_root', type=str, default='data',
                        help='数据根目录')

    parser.add_argument('--output_root', type=str, default='data/processed',
                        help='输出根目录')

    parser.add_argument('--num_workers', type=int, default=4,
                        help='并行处理的worker数量')

    parser.add_argument(
        '--scales', type=float, nargs='+', default=None,
        metavar='SEC',
        help=(
            f'多尺度时间偏移（秒），仅对 {MULTISCALE_DATASETS} 的 extract_features 阶段有效。'
            f'默认: {DEFAULT_SCALES}。'
            '建议提取「超集」（如 0.025 0.05 0.1 0.2 0.4），'
            '之后在 config 中用 scales 指定训练子集，无需重新预处理。'
        ),
    )

    return parser.parse_args()


def _run_stage(processor, stage: str, scales_sec: List[float]):
    """统一执行各阶段，隔离 SMIC_HS 的特殊逻辑。"""
    dataset_name = type(processor).__name__.replace('Processor', '').lower()
    needs_apex = dataset_name == 'smichs'

    if stage == 'all':
        if hasattr(processor, 'process_annotations'):
            if dataset_name in ('sammlv', 'casme3lv'):
                processor.process_annotations(neutral_ratio=1.5, neutral_sampling_window_sec=max(scales_sec))
            else:
                processor.process_annotations()
        if needs_apex:
            processor.detect_apex_frames()
        processor.crop_faces()
        if dataset_name in MULTISCALE_DATASETS:
            processor.extract_features(scales_sec=scales_sec)
        else:
            processor.extract_features()

    elif stage == 'annotations':
        if dataset_name in ('sammlv', 'casme3lv'):
            processor.process_annotations(neutral_ratio=1.5, neutral_sampling_window_sec=max(scales_sec))
        else:
            processor.process_annotations()

    elif stage == 'detect_apex':
        if needs_apex:
            processor.detect_apex_frames()
        else:
            print(f"[INFO] {dataset_name} 不需要 detect_apex 阶段，跳过。")

    elif stage == 'crop_face':
        processor.crop_faces()

    elif stage == 'extract_features':
        if dataset_name in MULTISCALE_DATASETS:
            processor.extract_features(scales_sec=scales_sec)
        else:
            processor.extract_features()


def main():
    args = parse_args()

    if args.dataset not in PROCESSORS:
        print(f"错误: {args.dataset} 处理器尚未实现")
        sys.exit(1)

    # 多尺度参数
    scales_sec: List[float] = sorted(args.scales) if args.scales else DEFAULT_SCALES

    # 创建处理器实例
    processor = PROCESSORS[args.dataset](
        data_root=args.data_root,
        output_root=args.output_root,
        num_workers=args.num_workers,
    )

    print(f"\n{'='*60}")
    print(f"开始处理 {args.dataset.upper()} 数据集")
    print(f"阶段: {args.stage}")
    if args.dataset in MULTISCALE_DATASETS and args.stage in ('extract_features', 'all'):
        print(f"多尺度 scales: {scales_sec} 秒")
    print(f"{'='*60}\n")

    _run_stage(processor, args.stage, scales_sec)

    print(f"\n{'='*60}")
    print(f"{args.dataset.upper()} 数据集处理完成!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
