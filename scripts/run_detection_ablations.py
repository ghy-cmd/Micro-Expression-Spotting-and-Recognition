"""scripts/run_detection_ablations.py

批量运行端到端检测(detection)的消融实验，并汇总结果。

消融维度：
1. scales: 不同的时间尺度组合
2. fusion_type: attention vs concat
3. use_dual_task: true vs false  
4. neutral_in_classification: true vs false

支持多GPU并行：
--parallel 8 --gpus 0,1,2,3,4,5,6,7
每张卡运行一个实验配置

记录指标：
- Classification: Val Acc/UF1/UAR（短clip分类任务）
注：spotting eval 已禁用（eval_interval=0），消融结果以分类指标为准

用法示例：

# 8卡并行运行所有消融实验
conda run -n pytorch python scripts/run_detection_ablations.py \\
  --parallel 8 --gpus 0,1,2,3,4,5,6,7 \\
  --dataset sammlv \\
  --out-dir results/detection_ablations_sammlv

# 串行运行（调试）
python scripts/run_detection_ablations.py --dataset sammlv

# 强制重跑
python scripts/run_detection_ablations.py --force

输出：
- results/detection_ablations/logs/{exp_name}.log
- results/detection_ablations/summary.json
- results/detection_ablations/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
import itertools


DEFAULT_OUT_DIR = Path("results/detection_ablations")


@dataclass
class AblationConfig:
    """消融实验配置"""
    name: str
    scales: List[float]
    fusion_type: str  # attention / concat
    use_dual_task: bool
    neutral_in_classification: bool


@dataclass
class RunResult:
    """单个实验的运行结果（不含 spotting eval）"""
    exp_name: str
    config: Dict[str, Any]
    status: str  # ok / skipped / failed

    # Classification结果（短clip分类任务）
    avg_val_acc: Optional[float] = None
    avg_val_uf1: Optional[float] = None
    avg_val_uar: Optional[float] = None

    duration_sec: Optional[float] = None
    results_json: Optional[str] = None
    error: Optional[str] = None


def generate_ablation_configs(dataset: str = "sammlv") -> List[AblationConfig]:
    """生成所有消融实验配置
    
    消融维度：
    1. scales: baseline vs single-scale vs ablated
    2. fusion_type: attention vs concat
    3. use_dual_task: true vs false
    4. neutral_in_classification: true vs false (仅当use_dual_task=true时)
    """
    
    if dataset == "sammlv":
        # SAMM-LV (200fps)
        all_scales = [0.025, 0.1, 0.2, 0.4]
        base_scales = [0.025, 0.1, 0.2, 0.4]
    elif dataset == "casme3lv":
        # CASME3-LV (30fps)
        all_scales = [0.025, 0.1, 0.2, 0.4]
        base_scales = [0.025, 0.1, 0.2, 0.4]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    configs = []
    
    # 1. 完整模型（baseline）
    configs.append(AblationConfig(
        name="full",
        scales=base_scales,
        fusion_type="attention",
        use_dual_task=True,
        neutral_in_classification=True,
    ))
    
    # 2. Fusion type消融
    configs.append(AblationConfig(
        name="fusion_concat",
        scales=base_scales,
        fusion_type="concat",
        use_dual_task=True,
        neutral_in_classification=True,
    ))
    
    # 3. 单任务（只检测，不分类）
    configs.append(AblationConfig(
        name="single_task",
        scales=base_scales,
        fusion_type="attention",
        use_dual_task=False,
        neutral_in_classification=False,  # 单任务时无分类
    ))
    
    # 4. 不包含neutral的分类
    configs.append(AblationConfig(
        name="no_neutral_cls",
        scales=base_scales,
        fusion_type="attention",
        use_dual_task=True,
        neutral_in_classification=False,
    ))
    
    # 5. 多尺度组合消融
    multiscale_combos = [
        ([0.1, 0.2, 0.4, 0.8],  "scales_01_02_04_08"),
        ([0.2, 0.4, 0.8, 1.2],  "scales_02_04_08_12"),
    ]
    for combo_scales, combo_name in multiscale_combos:
        configs.append(AblationConfig(
            name=combo_name,
            scales=combo_scales,
            fusion_type="attention",
            use_dual_task=True,
            neutral_in_classification=True,
        ))

    # 6. 单尺度消融
    single_scales = [0.1, 0.2, 0.4, 0.8]
    for scale in single_scales:
        configs.append(AblationConfig(
            name=f"scale_{str(scale).replace('.', '')}",
            scales=[scale],
            fusion_type="attention",
            use_dual_task=True,
            neutral_in_classification=True,
        ))
    
    return configs


def create_config_file(
    base_config_path: Path,
    ablation: AblationConfig,
    out_dir: Path,
) -> Path:
    """基于base config创建消融实验的config文件"""
    
    # 读取base config
    with open(base_config_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # 修改消融参数
    cfg["model"]["scales"] = ablation.scales
    cfg["model"]["fusion_type"] = ablation.fusion_type
    cfg["model"]["use_dual_task"] = ablation.use_dual_task
    cfg["training"]["neutral_in_classification"] = ablation.neutral_in_classification
    
    # 修改run_tag和results_dir
    dataset_group = cfg["data"]["dataset_group"]
    run_tag = f"detection_ablation_{dataset_group}_{ablation.name}"
    cfg["logging"]["run_tag"] = run_tag

    # 禁用时间戳子目录，确保每个实验有唯一且固定的路径
    cfg["loso"]["results_dir"] = f"results/loso/{run_tag}"
    cfg["loso"]["use_timestamp_subdir"] = False
    cfg["logging"]["use_timestamp_subdir"] = False

    # 禁用 spotting eval（本次消融不做 spot 评估）
    if "spotting_eval" not in cfg:
        cfg["spotting_eval"] = {}
    cfg["spotting_eval"]["enabled"] = False
    cfg["spotting_eval"]["eval_interval"] = 0
    
    # 保存临时config
    tmp_config = out_dir / "configs" / f"{ablation.name}.yaml"
    tmp_config.parent.mkdir(parents=True, exist_ok=True)
    
    with open(tmp_config, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    
    return tmp_config


def parse_loso_summary(results_json_path: Path) -> Dict[str, Any]:
    """解析LOSO汇总结果JSON（仅分类指标，不含 spotting）"""
    with open(results_json_path, "r") as f:
        data = json.load(f)

    # 从 all_results 中计算平均 UF1/UAR
    all_results = data.get("all_results", [])
    avg_val_uf1 = None
    avg_val_uar = None

    if all_results:
        uf1_values = [r.get("val_uf1", 0) for r in all_results if r.get("val_uf1") is not None]
        uar_values = [r.get("val_uar", 0) for r in all_results if r.get("val_uar") is not None]
        if uf1_values:
            avg_val_uf1 = float(sum(uf1_values) / len(uf1_values))
        if uar_values:
            avg_val_uar = float(sum(uar_values) / len(uar_values))

    return {
        "avg_val_acc": data.get("avg_val_acc"),
        "avg_val_uf1": avg_val_uf1,
        "avg_val_uar": avg_val_uar,
    }


def find_latest_loso_summary(run_tag: str) -> Optional[Path]:
    """查找LOSO汇总结果
    
    由于消融实验禁用了时间戳子目录，结果直接保存在:
    results/loso/{run_tag}/loso_summary.json
    """
    summary_file = Path("results/loso") / run_tag / "loso_summary.json"
    
    if summary_file.exists():
        return summary_file
    
    return None


def run_one_experiment(
    base_config_path: Path,
    ablation: AblationConfig,
    out_dir: Path,
    force: bool,
    cuda_device: Optional[str],
    python_cmd: str = "python",
) -> RunResult:
    """运行单个消融实验"""
    
    exp_name = ablation.name
    log_file = out_dir / "logs" / f"{exp_name}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 创建config文件
    config_path = create_config_file(base_config_path, ablation, out_dir)
    
    # 读取config获取run_tag
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    run_tag = cfg["logging"]["run_tag"]
    
    # 检查是否已有结果
    existing_results = find_latest_loso_summary(run_tag)
    if existing_results and not force:
        print(f"[{exp_name}] 已有结果，跳过: {existing_results}")
        parsed = parse_loso_summary(existing_results)
        return RunResult(
            exp_name=exp_name,
            config=asdict(ablation),
            status="skipped",
            results_json=str(existing_results),
            **parsed,
        )
    
    # 运行训练
    cmd = [python_cmd, "detection/train_detection.py", "--config", str(config_path)]
    
    start_time = time.time()
    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    
    print(f"[{exp_name}] 开始训练 (GPU={cuda_device})")
    print(f"  Config: {config_path}")
    print(f"  Log: {log_file}")
    
    with open(log_file, "w") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\n")
        if cuda_device is not None:
            lf.write(f"CUDA_VISIBLE_DEVICES={cuda_device}\n")
        lf.write(f"Config: {asdict(ablation)}\n")
        lf.write("\n")
        lf.flush()
        
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        ret = p.wait()
    
    duration = time.time() - start_time
    
    if ret != 0:
        print(f"[{exp_name}] ❌ 失败 (exit code {ret}, {duration:.1f}s)")
        return RunResult(
            exp_name=exp_name,
            config=asdict(ablation),
            status="failed",
            duration_sec=duration,
            error=f"训练失败，退出码={ret}，详见 {log_file}",
        )
    
    # 查找结果
    results_file = find_latest_loso_summary(run_tag)
    if not results_file:
        print(f"[{exp_name}] ⚠️ 训练完成但未找到结果文件")
        return RunResult(
            exp_name=exp_name,
            config=asdict(ablation),
            status="failed",
            duration_sec=duration,
            error=f"未找到结果文件: results/loso/{run_tag}/loso_summary.json",
        )
    
    # 解析结果
    parsed = parse_loso_summary(results_file)
    print(f"[{exp_name}] ✅ 完成 ({duration:.1f}s)")
    print(f"  Val UF1={parsed.get('avg_val_uf1') or 0:.4f}  UAR={parsed.get('avg_val_uar') or 0:.4f}")
    
    return RunResult(
        exp_name=exp_name,
        config=asdict(ablation),
        status="ok",
        duration_sec=duration,
        results_json=str(results_file),
        **parsed,
    )


def save_summary(results: List[RunResult], out_dir: Path):
    """保存汇总结果"""
    
    # JSON
    summary_json = out_dir / "summary.json"
    with open(summary_json, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\n📄 汇总结果已保存: {summary_json}")
    
    # CSV
    summary_csv = out_dir / "summary.csv"
    if not results:
        return
    
    fieldnames = [
        "exp_name", "status",
        "scales", "fusion_type", "use_dual_task", "neutral_in_classification",
        "avg_val_acc", "avg_val_uf1", "avg_val_uar",
        "duration_sec", "error",
    ]
    
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for r in results:
            row = {
                "exp_name": r.exp_name,
                "status": r.status,
                "scales": str(r.config.get("scales", [])),
                "fusion_type": r.config.get("fusion_type", ""),
                "use_dual_task": r.config.get("use_dual_task", ""),
                "neutral_in_classification": r.config.get("neutral_in_classification", ""),
                "avg_val_acc": r.avg_val_acc,
                "avg_val_uf1": r.avg_val_uf1,
                "avg_val_uar": r.avg_val_uar,
                "duration_sec": f"{r.duration_sec:.1f}" if r.duration_sec else "",
                "error": r.error or "",
            }
            writer.writerow(row)
    
    print(f"📊 CSV已保存: {summary_csv}")


def main():
    parser = argparse.ArgumentParser(description="运行detection消融实验")
    parser.add_argument("--dataset", type=str, default="sammlv",
                        choices=["sammlv", "casme3lv"],
                        help="数据集")
    parser.add_argument("--base-config", type=str, default=None,
                        help="基础配置文件路径（默认：configs/{dataset}_detection.yaml）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="输出目录（默认：results/detection_ablations_{dataset}）")
    parser.add_argument("--parallel", type=int, default=1,
                        help="并行数（默认1=串行）")
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU列表，逗号分隔（例如：0,1,2,3,4,5,6,7）")
    parser.add_argument("--force", action="store_true",
                        help="强制重跑（忽略已有结果）")
    parser.add_argument("--only", type=str, default=None,
                        help="只运行指定实验（逗号分隔）")
    parser.add_argument("--exclude", type=str, default=None,
                        help="排除指定实验（逗号分隔）")
    parser.add_argument("--python", type=str, default="python3",
                        help="Python命令（默认：python）")
    
    args = parser.parse_args()
    
    # 路径设置
    if args.base_config:
        base_config_path = Path(args.base_config)
    else:
        base_config_path = Path(f"configs/{args.dataset}_detection.yaml")
    
    if not base_config_path.exists():
        print(f"❌ 配置文件不存在: {base_config_path}")
        return 1
    
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = DEFAULT_OUT_DIR / args.dataset
    
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    
    # 生成消融配置
    all_configs = generate_ablation_configs(args.dataset)
    
    # 过滤
    if args.only:
        only_set = set(args.only.split(","))
        all_configs = [c for c in all_configs if c.name in only_set]
    
    if args.exclude:
        exclude_set = set(args.exclude.split(","))
        all_configs = [c for c in all_configs if c.name not in exclude_set]
    
    if not all_configs:
        print("❌ 没有实验配置需要运行")
        return 1
    
    print(f"{'='*80}")
    print(f"Detection消融实验")
    print(f"{'='*80}")
    print(f"数据集: {args.dataset}")
    print(f"基础配置: {base_config_path}")
    print(f"输出目录: {out_dir}")
    print(f"实验数量: {len(all_configs)}")
    print(f"并行数: {args.parallel}")
    print(f"GPUs: {args.gpus}")
    print(f"{'='*80}\n")
    
    # 解析GPU列表
    gpu_list = [g.strip() for g in args.gpus.split(",")]
    if len(gpu_list) < args.parallel:
        print(f"⚠️ GPU数量({len(gpu_list)})少于并行数({args.parallel})，调整并行数为{len(gpu_list)}")
        args.parallel = len(gpu_list)
    
    # 运行实验
    results = []
    
    if args.parallel == 1:
        # 串行
        for ablation in all_configs:
            result = run_one_experiment(
                base_config_path=base_config_path,
                ablation=ablation,
                out_dir=out_dir,
                force=args.force,
                cuda_device=gpu_list[0],
                python_cmd=args.python,
            )
            results.append(result)
    else:
        # 并行
        with ProcessPoolExecutor(max_workers=args.parallel) as executor:
            futures = {}
            for i, ablation in enumerate(all_configs):
                gpu_id = gpu_list[i % len(gpu_list)]
                future = executor.submit(
                    run_one_experiment,
                    base_config_path,
                    ablation,
                    out_dir,
                    args.force,
                    gpu_id,
                    args.python,
                )
                futures[future] = ablation.name
            
            for future in as_completed(futures):
                exp_name = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"[{exp_name}] ❌ 异常: {e}")
                    results.append(RunResult(
                        exp_name=exp_name,
                        config={},
                        status="failed",
                        error=str(e),
                    ))
    
    # 保存汇总
    save_summary(results, out_dir)
    
    # 打印统计
    print(f"\n{'='*80}")
    print(f"实验完成统计")
    print(f"{'='*80}")
    ok_count = sum(1 for r in results if r.status == "ok")
    skip_count = sum(1 for r in results if r.status == "skipped")
    fail_count = sum(1 for r in results if r.status == "failed")
    print(f"✅ 成功: {ok_count}")
    print(f"⏭️  跳过: {skip_count}")
    print(f"❌ 失败: {fail_count}")
    print(f"📊 总计: {len(results)}")
    print(f"{'='*80}\n")
    
    # 打印结果表格
    if results:
        print("\n最佳结果（按 Val UF1 排序）:")
        print(f"{'='*80}")
        sorted_results = sorted(
            [r for r in results if r.status in ["ok", "skipped"] and r.avg_val_uf1 is not None],
            key=lambda x: x.avg_val_uf1 or 0,
            reverse=True
        )
        for r in sorted_results[:10]:
            print(f"{r.exp_name:30s}  UF1={r.avg_val_uf1:.4f}  UAR={r.avg_val_uar:.4f}  Acc={r.avg_val_acc:.2f}%")
        print(f"{'='*80}\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
