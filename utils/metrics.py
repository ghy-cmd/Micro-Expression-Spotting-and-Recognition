"""
评估指标计算模块
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)


def _default_class_names(num_classes: int) -> list:
    """根据分类数返回默认的类别名称列表。
    
    与 utils/confusion_matrix.py 中的 _default_class_names 保持一致。
    """
    if num_classes == 3:
        return ['Positive', 'Negative', 'Surprise']
    elif num_classes == 4:
        return ['Positive', 'Negative', 'Surprise', 'Others']
    elif num_classes == 7:
        return ['Happiness', 'Anger', 'Disgust', 'Fear', 'Sadness', 'Surprise', 'Others']
    else:
        return [f'Class_{i}' for i in range(num_classes)]


class MetricsCalculator:
    """评估指标计算器"""
    
    def __init__(self, num_classes=3, class_names=None):
        self.num_classes = num_classes
        if class_names is None:
            self.class_names = _default_class_names(num_classes)
        else:
            self.class_names = class_names
    
    def calculate(self, predictions, labels):
        """
        计算各种指标
        
        Args:
            predictions: 预测结果 (numpy array or torch tensor)
            labels: 真实标签 (numpy array or torch tensor)
        
        Returns:
            metrics: 指标字典
        """
        # 转为numpy
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        # 计算基础指标
        accuracy = accuracy_score(labels, predictions)
        
        # 只按 present 类别计算（不把测试集中缺失的类别算进 macro 平均）
        # 说明：
        # - present_labels 只取 y_true(=GT) 实际出现的类别（不把测试集中缺失的类别算进 macro 平均）
        # - 这样当模型预测出“GT缺失的新类”时：该新类不会参与 macro 平均，但会在混淆矩阵里体现为误判
        # - average='macro' 即 UF1/UAR 的 macro 口径，但这里是对 present_labels 做 macro
        # - zero_division=0 避免某类没有正样本/预测样本时报错
        present_labels = sorted(set(labels.tolist()))
        precision, recall, f1, support = precision_recall_fscore_support(
            labels,
            predictions,
            labels=present_labels,
            average='macro',
            zero_division=0,
        )
        
        # 混淆矩阵：仍按全类输出，方便你看缺类情况
        cm = confusion_matrix(labels, predictions, labels=list(range(self.num_classes)))
        
        # 组织结果（只保留加权平均指标）
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }
        
        return metrics
    
    def format_metrics(self, metrics):
        """格式化指标为字符串"""
        lines = []
        lines.append(f"Accuracy: {metrics['accuracy']:.4f}")
        lines.append(f"Present-macro Precision: {metrics['precision']:.4f}")
        lines.append(f"Present-macro Recall (UAR): {metrics['recall']:.4f}")
        lines.append(f"Present-macro F1 (UF1): {metrics['f1']:.4f}")
        
        lines.append("\nConfusion Matrix:")
        cm = metrics['confusion_matrix']
        lines.append("        " + "  ".join([f"{name:>10}" for name in self.class_names]))
        for i, class_name in enumerate(self.class_names):
            row = [f"{cm[i][j]:>10}" for j in range(self.num_classes)]
            lines.append(f"{class_name:>10}  " + "  ".join(row))
        
        return "\n".join(lines)


class LOSOResultsAggregator:
    """LOSO结果聚合器
    
    同时支持两种统计口径：
    1. Present-label Macro（训练选模型用）：每个被试独立计算 present-label macro F1/Recall，最终取算术平均
    2. MEGC 2019 标准（论文报告用）：累加所有被试的全类别混淆矩阵，再计算 macro F1/Recall
    """
    
    def __init__(self, num_classes=3, class_names=None):
        self.num_classes = num_classes
        if class_names is None:
            self.class_names = _default_class_names(num_classes)
        else:
            self.class_names = class_names
        
        self.subject_results = []
        
        # MEGC 标准：全局混淆矩阵累加器
        self.global_cm = np.zeros((num_classes, num_classes), dtype=int)
    
    def add_subject_result(self, subject_id, metrics, dataset_name=None):
        """添加一个被试的结果
        
        Args:
            subject_id: 被试ID
            metrics: 评估指标字典（必须包含 'confusion_matrix' 键）
            dataset_name: 数据集名称 (CASME2, SMIC_HS, SAMM, CASME3等)
        """
        self.subject_results.append({
            'subject_id': subject_id,
            'metrics': metrics,
            'dataset': dataset_name
        })
        
        # MEGC 标准：累加该被试的全类别混淆矩阵
        if 'confusion_matrix' in metrics:
            self.global_cm += metrics['confusion_matrix']
    
    def compute_statistics(self):
        """计算所有被试的统计指标"""
        if not self.subject_results:
            raise ValueError("No subject results to aggregate")
        
        # 收集所有被试的指标
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        
        # 按数据集分组统计
        dataset_f1_scores = {}      # {dataset_name: [f1_scores]}
        dataset_recall_scores = {}  # {dataset_name: [recall_scores]}
        
        for result in self.subject_results:
            metrics = result['metrics']
            accuracies.append(metrics['accuracy'])
            precisions.append(metrics['precision'])
            recalls.append(metrics['recall'])
            f1_scores.append(metrics['f1'])
            
            # 按数据集分组
            dataset = result.get('dataset', 'Unknown')
            if dataset not in dataset_f1_scores:
                dataset_f1_scores[dataset] = []
            if dataset not in dataset_recall_scores:
                dataset_recall_scores[dataset] = []

            dataset_f1_scores[dataset].append(metrics['f1'])
            dataset_recall_scores[dataset].append(metrics['recall'])
        
        # 计算均值和标准差（直接平均，不考虑样本数权重）
        stats = {
            'accuracy': {
                'mean': np.mean(accuracies),  # 直接平均
                'std': np.std(accuracies),
                'values': accuracies
            },
            'precision': {
                'mean': np.mean(precisions),  # 直接平均
                'std': np.std(precisions),
                'values': precisions
            },
            'recall': {
                'mean': np.mean(recalls),  # 直接平均
                'std': np.std(recalls),
                'values': recalls
            },
            'f1': {
                'mean': np.mean(f1_scores),  # 直接平均（不加权）
                'std': np.std(f1_scores),
                'values': f1_scores
            },
            'dataset_f1': {},      # 每个数据集的F1统计
            'dataset_recall': {},  # 每个数据集的Recall统计
        }
        
        # 计算每个数据集的F1统计
        dataset_f1_means = []  # 用于计算数据集F1均值的均值
        for dataset_name, f1_list in dataset_f1_scores.items():
            stats['dataset_f1'][dataset_name] = {
                'mean': np.mean(f1_list),
                'std': np.std(f1_list),
                'values': f1_list,
                'count': len(f1_list)
            }
            dataset_f1_means.append(np.mean(f1_list))

        # 计算每个数据集的Recall统计
        dataset_recall_means = []
        for dataset_name, recall_list in dataset_recall_scores.items():
            stats['dataset_recall'][dataset_name] = {
                'mean': np.mean(recall_list),
                'std': np.std(recall_list),
                'values': recall_list,
                'count': len(recall_list)
            }
            dataset_recall_means.append(np.mean(recall_list))
        
        # 计算数据集F1均值的均值
        stats['dataset_f1_mean_of_means'] = np.mean(dataset_f1_means) if dataset_f1_means else 0.0

        # 计算数据集Recall均值的均值
        stats['dataset_recall_mean_of_means'] = np.mean(dataset_recall_means) if dataset_recall_means else 0.0
        
        # ====== MEGC 2019 标准指标（从全局累加混淆矩阵计算） ======
        eps = 1e-10
        tp = np.diag(self.global_cm).astype(float)
        fp = self.global_cm.sum(axis=0).astype(float) - tp
        fn = self.global_cm.sum(axis=1).astype(float) - tp
        
        megc_precision_per_class = tp / (tp + fp + eps)
        megc_recall_per_class = tp / (tp + fn + eps)
        megc_f1_per_class = 2 * tp / (2 * tp + fp + fn + eps)
        
        stats['megc'] = {
            'global_cm': self.global_cm.copy(),
            'accuracy': float(np.trace(self.global_cm)) / max(float(np.sum(self.global_cm)), 1),
            'precision_per_class': megc_precision_per_class,
            'recall_per_class': megc_recall_per_class,
            'f1_per_class': megc_f1_per_class,
            'macro_precision': float(np.mean(megc_precision_per_class)),
            'macro_recall': float(np.mean(megc_recall_per_class)),   # UAR
            'macro_f1': float(np.mean(megc_f1_per_class)),           # UF1
            'tp': tp, 'fp': fp, 'fn': fn,
        }
        
        # MEGC 按数据集统计
        megc_dataset = {}
        for dataset_name in dataset_f1_scores.keys():
            ds_cm = np.zeros((self.num_classes, self.num_classes), dtype=int)
            for result in self.subject_results:
                if result.get('dataset') == dataset_name and 'confusion_matrix' in result['metrics']:
                    ds_cm += result['metrics']['confusion_matrix']
            ds_tp = np.diag(ds_cm).astype(float)
            ds_fp = ds_cm.sum(axis=0).astype(float) - ds_tp
            ds_fn = ds_cm.sum(axis=1).astype(float) - ds_tp
            ds_f1 = 2 * ds_tp / (2 * ds_tp + ds_fp + ds_fn + eps)
            ds_rec = ds_tp / (ds_tp + ds_fn + eps)
            megc_dataset[dataset_name] = {
                'uf1': float(np.mean(ds_f1)),
                'uar': float(np.mean(ds_rec)),
                'accuracy': float(np.trace(ds_cm)) / max(float(np.sum(ds_cm)), 1),
                'n_samples': int(np.sum(ds_cm)),
            }
        stats['megc']['per_dataset'] = megc_dataset
        
        return stats
    
    def format_statistics(self, stats):
        """格式化统计结果"""
        lines = []
        lines.append("="*80)
        lines.append("LOSO Cross-Validation Results")
        lines.append("="*80)
        
        lines.append(f"\nNumber of subjects: {len(self.subject_results)}")
        
        lines.append(f"\nOverall Metrics (Mean ± Std, 直接平均):")
        lines.append(f"  Accuracy:  {stats['accuracy']['mean']:.4f} ± {stats['accuracy']['std']:.4f}")
        lines.append(f"  Precision: {stats['precision']['mean']:.4f} ± {stats['precision']['std']:.4f}")
        lines.append(f"  Recall:    {stats['recall']['mean']:.4f} ± {stats['recall']['std']:.4f}")
        lines.append(f"  F1 Score:  {stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f}")
        lines.append(f"\n注: 单个被试使用 present-macro (只对测试集出现的类做macro平均)，最终为所有被试的直接平均")
        
        # 按数据集统计
        if 'dataset_f1' in stats and stats['dataset_f1']:
            lines.append(f"\nPer-dataset F1 Scores:")
            for dataset_name, dataset_stats in stats['dataset_f1'].items():
                lines.append(
                    f"  {dataset_name}: {dataset_stats['mean']:.4f} ± {dataset_stats['std']:.4f} "
                    f"(n={dataset_stats['count']})"
                )
            if 'dataset_f1_mean_of_means' in stats:
                lines.append(f"\nDataset F1 Mean of Means: {stats['dataset_f1_mean_of_means']:.4f}")
        
        # MEGC 2019 标准指标
        if 'megc' in stats:
            megc = stats['megc']
            lines.append(f"\n{'='*80}")
            lines.append(f"MEGC 2019 标准指标（累加所有被试混淆矩阵后计算）")
            lines.append(f"{'='*80}")
            lines.append(f"  UF1 (Macro F1):     {megc['macro_f1']:.4f}")
            lines.append(f"  UAR (Macro Recall): {megc['macro_recall']:.4f}")
            lines.append(f"  Accuracy:           {megc['accuracy']:.4f}")
            
            lines.append(f"\n  Per-class:")
            for i, name in enumerate(self.class_names):
                lines.append(
                    f"    {name}: P={megc['precision_per_class'][i]:.4f}, "
                    f"R={megc['recall_per_class'][i]:.4f}, "
                    f"F1={megc['f1_per_class'][i]:.4f}"
                )
            
            if 'per_dataset' in megc:
                lines.append(f"\n  Per-dataset (MEGC):")
                for ds_name, ds_stats in megc['per_dataset'].items():
                    lines.append(
                        f"    {ds_name}: UF1={ds_stats['uf1']:.4f}, "
                        f"UAR={ds_stats['uar']:.4f}, "
                        f"ACC={ds_stats['accuracy']:.4f} "
                        f"(n={ds_stats['n_samples']})"
                    )
            
            lines.append(f"\n  Global Confusion Matrix:")
            cm = megc['global_cm']
            lines.append("        " + "  ".join([f"{name:>10}" for name in self.class_names]))
            for i, class_name in enumerate(self.class_names):
                row = [f"{cm[i][j]:>10}" for j in range(self.num_classes)]
                lines.append(f"{class_name:>10}  " + "  ".join(row))
        
        lines.append(f"\n{'='*80}")
        
        lines.append(f"\nPer-subject Results:")
        lines.append(f"{'Subject':<15} {'Dataset':<10} {'Accuracy':<10} {'Precision':<12} {'Recall':<10} {'F1':<10}")
        lines.append("-"*80)
        for result in self.subject_results:
            subject_id = result['subject_id']
            dataset = result.get('dataset', 'Unknown')
            m = result['metrics']
            lines.append(
                f"{subject_id:<15} {dataset:<10} {m['accuracy']:<10.4f} {m['precision']:<12.4f} "
                f"{m['recall']:<10.4f} {m['f1']:<10.4f}"
            )
        
        lines.append("="*80)
        
        return "\n".join(lines)
    
    def save_to_csv(self, filepath, stats):
        """保存结果到CSV文件
        
        Args:
            filepath: CSV文件路径
            stats: 统计结果字典
        """
        import csv
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 写入每个被试的详细结果
            writer.writerow(['Subject_ID', 'Dataset', 'Accuracy', 'Precision', 'Recall', 'F1'])
            for result in self.subject_results:
                subject_id = result['subject_id']
                dataset = result.get('dataset', 'Unknown')
                m = result['metrics']
                writer.writerow([
                    subject_id,
                    dataset,
                    f"{m['accuracy']:.4f}",
                    f"{m['precision']:.4f}",
                    f"{m['recall']:.4f}",
                    f"{m['f1']:.4f}"
                ])
            
            # 空行分隔
            writer.writerow([])
            
            # 写入总体统计
            writer.writerow(['Overall Statistics'])
            writer.writerow(['Metric', 'Mean', 'Std'])
            writer.writerow(['Accuracy', f"{stats['accuracy']['mean']:.4f}", f"{stats['accuracy']['std']:.4f}"])
            writer.writerow(['Precision', f"{stats['precision']['mean']:.4f}", f"{stats['precision']['std']:.4f}"])
            writer.writerow(['Recall', f"{stats['recall']['mean']:.4f}", f"{stats['recall']['std']:.4f}"])
            writer.writerow(['F1', f"{stats['f1']['mean']:.4f}", f"{stats['f1']['std']:.4f}"])
            
            # 空行分隔
            writer.writerow([])
            
            # 写入按数据集统计
            if 'dataset_f1' in stats and stats['dataset_f1']:
                writer.writerow(['Per-Dataset F1 Statistics'])
                writer.writerow(['Dataset', 'Mean', 'Std', 'Count'])
                for dataset_name, dataset_stats in stats['dataset_f1'].items():
                    writer.writerow([
                        dataset_name,
                        f"{dataset_stats['mean']:.4f}",
                        f"{dataset_stats['std']:.4f}",
                        dataset_stats['count']
                    ])
                
                # 数据集F1均值的均值
                if 'dataset_f1_mean_of_means' in stats:
                    writer.writerow([])
                    writer.writerow(['Dataset F1 Mean of Means', f"{stats['dataset_f1_mean_of_means']:.4f}"])
            
            # ====== MEGC 2019 标准指标 ======
            if 'megc' in stats:
                megc = stats['megc']
                writer.writerow([])
                writer.writerow(['MEGC 2019 Standard (aggregate CM then compute macro)'])
                writer.writerow(['Metric', 'Value'])
                writer.writerow(['UF1 (Macro F1)', f"{megc['macro_f1']:.4f}"])
                writer.writerow(['UAR (Macro Recall)', f"{megc['macro_recall']:.4f}"])
                writer.writerow(['Accuracy', f"{megc['accuracy']:.4f}"])
                
                writer.writerow([])
                writer.writerow(['MEGC Per-class'])
                writer.writerow(['Class', 'Precision', 'Recall', 'F1'])
                for i, name in enumerate(self.class_names):
                    writer.writerow([
                        name,
                        f"{megc['precision_per_class'][i]:.4f}",
                        f"{megc['recall_per_class'][i]:.4f}",
                        f"{megc['f1_per_class'][i]:.4f}"
                    ])
                
                if 'per_dataset' in megc:
                    writer.writerow([])
                    writer.writerow(['MEGC Per-dataset'])
                    writer.writerow(['Dataset', 'UF1', 'UAR', 'Accuracy', 'Samples'])
                    for ds_name, ds_stats in megc['per_dataset'].items():
                        writer.writerow([
                            ds_name,
                            f"{ds_stats['uf1']:.4f}",
                            f"{ds_stats['uar']:.4f}",
                            f"{ds_stats['accuracy']:.4f}",
                            ds_stats['n_samples']
                        ])

