"""
顶点帧检测验证脚本
验证ApexDetector算法在CASME2、SAMM、CASME3数据集上的性能
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.processors.casme2_processor import CASME2Processor
from scripts.processors.samm_processor import SAMMProcessor
from scripts.processors.casme3_processor import CASME3Processor


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='顶点帧检测验证脚本')
    
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['casme2', 'samm', 'casme3', 'all'],
                        help='数据集名称 (all表示验证所有数据集)')
    
    parser.add_argument('--data_root', type=str, default='data',
                        help='数据根目录')
    
    parser.add_argument('--output_root', type=str, default='data/processed',
                        help='输出根目录')
    
    parser.add_argument('--lambda_param', type=float, default=0.4,
                        help='UPC宽度限制的超参数λ (默认0.4)')
    
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最多验证的样本数 (None表示全部)')
    
    return parser.parse_args()


def validate_dataset(dataset_name, data_root, output_root, lambda_param, max_samples):
    """
    验证单个数据集
    
    Args:
        dataset_name: 数据集名称 ('casme2', 'samm', 'casme3')
        data_root: 数据根目录
        output_root: 输出根目录
        lambda_param: UPC宽度限制的超参数λ
        max_samples: 最多验证的样本数
        
    Returns:
        验证结果字典
    """
    print(f"\n{'='*60}")
    print(f"开始验证 {dataset_name.upper()} 数据集")
    print(f"{'='*60}\n")
    
    # 创建处理器
    if dataset_name == 'casme2':
        processor = CASME2Processor(
            data_root=data_root,
            output_root=output_root,
            num_workers=4
        )
    elif dataset_name == 'samm':
        processor = SAMMProcessor(
            data_root=data_root,
            output_root=output_root,
            num_workers=4
        )
    elif dataset_name == 'casme3':
        processor = CASME3Processor(
            data_root=data_root,
            output_root=output_root,
            num_workers=4
        )
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    # 执行验证
    result = processor.validate_apex_detection(
        lambda_param=lambda_param,
        max_samples=max_samples
    )
    
    return result


def generate_summary_report(results):
    """
    生成综合验证报告
    
    Args:
        results: 各数据集验证结果的字典
    """
    print(f"\n{'='*60}")
    print("综合验证报告")
    print(f"{'='*60}\n")
    
    # 汇总统计
    total_samples = 0
    total_success = 0
    total_failed = 0
    
    print("各数据集验证结果:")
    print(f"{'数据集':<10} {'总样本':<10} {'成功':<10} {'失败':<10} {'平均误差':<12} {'中位误差':<12} "
          f"{'NMAE':<12} {'完全匹配':<12} {'≤3帧':<12} {'≤10帧':<12}")
    print("-" * 130)
    
    for dataset_name, result in results.items():
        total_samples += result['total_samples']
        total_success += result['success_count']
        total_failed += result['failed_count']
        
        print(f"{dataset_name.upper():<10} "
              f"{result['total_samples']:<10} "
              f"{result['success_count']:<10} "
              f"{result['failed_count']:<10} "
              f"{result['mean_error']:<12.2f} "
              f"{result['median_error']:<12.2f} "
              f"{result['nmae']:<12.4f} "
              f"{result['exact_accuracy']:<12.2f}% "
              f"{result['accuracy_within_3']:<12.2f}% "
              f"{result['accuracy_within_10']:<12.2f}%")
    
    print("-" * 130)
    print(f"{'总计':<10} {total_samples:<10} {total_success:<10} {total_failed:<10}")
    
    # 打印详细信息
    print("\n详细准确率统计 (不同容错范围):")
    for dataset_name, result in results.items():
        print(f"\n{dataset_name.upper()}:")
        print(f"  - NMAE (归一化平均绝对误差): {result['nmae']:.4f}")
        print(f"  - 完全匹配 (error=0): {result['exact_accuracy']:.2f}%")
        print(f"  - 1帧以内 (error<=1): {result['accuracy_within_1']:.2f}%")
        print(f"  - 2帧以内 (error<=2): {result['accuracy_within_2']:.2f}%")
        print(f"  - 3帧以内 (error<=3): {result['accuracy_within_3']:.2f}%")
        print(f"  - 5帧以内 (error<=5): {result['accuracy_within_5']:.2f}%")
        print(f"  - 10帧以内 (error<=10): {result['accuracy_within_10']:.2f}%")
        print(f"  - 15帧以内 (error<=15): {result['accuracy_within_15']:.2f}%")
        print(f"  - 20帧以内 (error<=20): {result['accuracy_within_20']:.2f}%")
    
    print(f"\n{'='*60}")


def main():
    """主函数"""
    args = parse_args()
    
    # 确定要验证的数据集列表
    if args.dataset == 'all':
        datasets = ['casme2', 'samm', 'casme3']
    else:
        datasets = [args.dataset]
    
    # 验证各数据集
    results = {}
    for dataset_name in datasets:
        try:
            result = validate_dataset(
                dataset_name=dataset_name,
                data_root=args.data_root,
                output_root=args.output_root,
                lambda_param=args.lambda_param,
                max_samples=args.max_samples
            )
            results[dataset_name] = result
        except Exception as e:
            print(f"\n错误: {dataset_name.upper()} 数据集验证失败")
            print(f"  {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 如果验证了多个数据集，生成综合报告
    if len(results) > 1:
        generate_summary_report(results)
    
    print(f"\n{'='*60}")
    print("验证完成!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
