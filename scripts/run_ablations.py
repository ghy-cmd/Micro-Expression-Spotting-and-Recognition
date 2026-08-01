"""scripts/run_ablations.py

批量运行 configs/ablations 下的消融实验，并汇总每个实验的 LOSO 结果。

设计目标：
- 一键跑全套消融（或指定子集）
- 每个配置单独落盘日志
- 训练结束后自动从 results_dir 中找到“最新的 *_loso_results_*.json”并解析关键指标
- 支持断点续跑：如果该实验已有汇总结果则跳过

新增：多卡并发（每张卡跑一个实验）
- 默认串行：--parallel 1
- 两卡并行：--parallel 2 --gpus 0,1
  脚本会为每个实验子进程设置 CUDA_VISIBLE_DEVICES=0/1

用法示例：

# 跑全部 ablation_*.yaml（默认 dataset 使用 config 里的 dataset_group）
conda run -n pytorch python scripts/run_ablations.py

# 两卡并行（每卡一个实验）
conda run -n pytorch python scripts/run_ablations.py --parallel 2 --gpus 0,1

# 只跑某几个
conda run -n pytorch python scripts/run_ablations.py --only ablation_full,ablation_no_guidance

# 排除某几个
conda run -n pytorch python scripts/run_ablations.py --exclude ablation_full

# 指定数据集（覆盖 config）
conda run -n pytorch python scripts/run_ablations.py --dataset composite

# 强制重跑（不跳过）
conda run -n pytorch python scripts/run_ablations.py --force

输出（默认路径，可通过 --out-dir 覆盖）：
- results/ablations/logs/{exp_name}.log
- results/ablations/summary.json
- results/ablations/summary.csv

# casme3 消融（与 composite 完全隔离）：
conda run -n pytorch python scripts/run_ablations.py \\
  --parallel 8 --gpus 0,1,2,3,4,5,6,7 --force \\
  --dataset casme3 \\
  --results-dir-base results/loso/ablations_casme3 \\
  --checkpoints-dir-base checkpoints/ablations_casme3 \\
  --out-dir results/ablations_casme3 \\
  --exclude ablation_casme3_train_loso_3,ablation_casme3_train_loso_4,ablation_casme3_train_loso_7
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


ABLATION_DIR = Path("configs/ablations")
DEFAULT_RESULTS_DIR = Path("results/loso")
DEFAULT_OUT_DIR = Path("results/ablations")


@dataclass
class RunResult:
    exp_name: str
    config_path: str
    status: str  # ok / skipped / failed
    results_json: Optional[str] = None

    # MEGC 2019 标准指标（累加所有被试混淆矩阵后计算）
    megc_uf1: Optional[float] = None       # 合并数据集 UF1
    megc_uar: Optional[float] = None       # 合并数据集 UAR

    # per-dataset MEGC 指标（composite: CASME2/SAMM/SMIC; casme3: CASME3）
    casme2_uf1: Optional[float] = None
    casme2_uar: Optional[float] = None
    samm_uf1: Optional[float] = None
    samm_uar: Optional[float] = None
    smic_uf1: Optional[float] = None
    smic_uar: Optional[float] = None
    casme3_uf1: Optional[float] = None
    casme3_uar: Optional[float] = None

    error: Optional[str] = None


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _list_ablation_configs() -> List[Path]:
    if not ABLATION_DIR.exists():
        raise FileNotFoundError(f"Ablation dir not found: {ABLATION_DIR}")

    cfgs = sorted([p for p in ABLATION_DIR.glob("ablation_*.yaml") if p.is_file()])
    return cfgs


def _normalize_name(p: Path) -> str:
    return p.stem  # ablation_full


def _pick_latest_results_json(results_dir: Path, dataset_group: str) -> Optional[Path]:
    # train_loso.py 保存文件名：{dataset_group}_loso_results_{timestamp}.json
    candidates = sorted(results_dir.glob(f"{dataset_group}_loso_results_*.json"), key=lambda x: x.stat().st_mtime)
    return candidates[-1] if candidates else None


def _parse_loso_results_json(path: Path) -> Dict[str, Any]:
    """解析 train_loso.py 输出的 json，提取 MEGC 2019 标准指标。

    返回结构：
    - megc_uf1 / megc_uar: 合并数据集的 UF1/UAR
    - casme2_uf1/uar, samm_uf1/uar, smic_uf1/uar: 各子数据集的 UF1/UAR
    """
    with open(path, "r") as f:
        obj = json.load(f)

    megc = obj.get("megc", {})
    if not megc:
        import warnings
        warnings.warn(
            f"JSON结果文件中没有 'megc' 字段（可能是旧版本训练的结果）: {path}\n"
            "  → MEGC 指标将全部为 None。若需要 MEGC 指标，请用 --force 重新训练。",
            stacklevel=2,
        )
    per_ds = megc.get("per_dataset", {})

    # 数据集名称映射（JSON中可能是 CASME2/SAMM/SMIC_HS）
    def _ds_metric(ds_key: str, metric: str) -> Optional[float]:
        d = per_ds.get(ds_key, {})
        v = d.get(metric, None)
        return float(v) if v is not None else None

    return {
        "megc_uf1": float(megc["uf1"]) if "uf1" in megc else None,
        "megc_uar": float(megc["uar"]) if "uar" in megc else None,
        "casme2_uf1": _ds_metric("CASME2", "uf1"),
        "casme2_uar": _ds_metric("CASME2", "uar"),
        "samm_uf1": _ds_metric("SAMM", "uf1"),
        "samm_uar": _ds_metric("SAMM", "uar"),
        "smic_uf1": _ds_metric("SMIC_HS", "uf1"),
        "smic_uar": _ds_metric("SMIC_HS", "uar"),
        "casme3_uf1": _ds_metric("CASME3", "uf1"),
        "casme3_uar": _ds_metric("CASME3", "uar"),
    }


def _ensure_dirs(out_dir: Path):
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)


def _prepare_cfg_with_results_dir(
    cfg_path: Path,
    exp_name: str,
    results_dir: Path,
    checkpoint_root: Optional[Path] = None,
    num_classes_override: Optional[int] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    """为并行运行生成临时 config（覆盖 loso.results_dir / logging.save_dir），避免并发写同一目录导致串扰。

    - results_dir: 用于存放 *_loso_results_*.json
    - checkpoint_root: 若提供，则将 config['logging']['save_dir'] 改为 {checkpoint_root}/{exp_name}
      这样每个实验的 best_model.pth/last_model.pth 都会隔离，避免损坏（EOFError）。
    - num_classes_override: 若提供，覆盖 model.num_classes
    """
    cfg_obj = _load_yaml(cfg_path)

    loso = cfg_obj.get("loso", {}) or {}
    loso["results_dir"] = str(results_dir)
    cfg_obj["loso"] = loso

    if checkpoint_root is not None:
        ckpt_dir = checkpoint_root / exp_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        logging_cfg = cfg_obj.get("logging", {}) or {}
        logging_cfg["save_dir"] = str(ckpt_dir)
        cfg_obj["logging"] = logging_cfg

    if num_classes_override is not None:
        model_cfg = cfg_obj.get("model", {}) or {}
        model_cfg["num_classes"] = num_classes_override
        cfg_obj["model"] = model_cfg

    tmp_dir = (out_dir or DEFAULT_OUT_DIR) / "tmp_configs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg = tmp_dir / f"{exp_name}.yaml"
    with open(tmp_cfg, "w") as f:
        yaml.safe_dump(cfg_obj, f, sort_keys=False, allow_unicode=True)
    return tmp_cfg


def _run_one(
    cfg_path: Path,
    dataset_override: Optional[str],
    force: bool,
    python_cmd: str,
    out_dir: Path,
    cuda_visible_devices: Optional[str] = None,
    results_dir_override: Optional[Path] = None,
    num_classes_override: Optional[int] = None,
    checkpoint_root: Optional[Path] = None,
) -> RunResult:
    exp_name = _normalize_name(cfg_path)
    log_file = out_dir / "logs" / f"{exp_name}.log"

    cfg = _load_yaml(cfg_path)
    dataset_group = dataset_override or cfg.get("data", {}).get("dataset_group", None)
    if not dataset_group:
        dataset_group = "composite"

    # results_dir 从配置里读；没有就用默认。并行时可用 results_dir_override 强制独立目录。
    results_dir = results_dir_override or Path(cfg.get("loso", {}).get("results_dir", str(DEFAULT_RESULTS_DIR)))

    # 如果已经有结果文件，并且不强制重跑，则跳过
    existing = _pick_latest_results_json(results_dir, dataset_group)
    if existing is not None and (not force):
        parsed = _parse_loso_results_json(existing)
        return RunResult(
            exp_name=exp_name,
            config_path=str(cfg_path),
            status="skipped",
            results_json=str(existing),
            **parsed,
        )

    # 运行训练
    # 强制单卡/单进程：批量跑消融时避免DDP卡住
    run_cfg_path = cfg_path
    if results_dir_override is not None or num_classes_override is not None or checkpoint_root is not None:
        run_cfg_path = _prepare_cfg_with_results_dir(
            cfg_path,
            exp_name,
            results_dir_override or results_dir,
            checkpoint_root=checkpoint_root,
            num_classes_override=num_classes_override,
            out_dir=out_dir,
        )

    cmd = [python_cmd, "train_loso.py", "--no-ddp", "--gpus", "1", "--config", str(run_cfg_path)]
    if dataset_override:
        cmd += ["--dataset", dataset_override]

    start = time.time()
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    with open(log_file, "w") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n")
        if cuda_visible_devices is not None:
            lf.write(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices}\n")
        lf.write("\n")
        lf.flush()

        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        ret = p.wait()

    duration = time.time() - start

    if ret != 0:
        return RunResult(
            exp_name=exp_name,
            config_path=str(cfg_path),
            status="failed",
            error=f"train_loso.py exit code {ret} (see {log_file}), duration={duration:.1f}s",
        )

    latest = _pick_latest_results_json(results_dir, dataset_group)
    if latest is None:
        return RunResult(
            exp_name=exp_name,
            config_path=str(cfg_path),
            status="failed",
            error=f"training finished but no results json found in {results_dir} for dataset={dataset_group}",
        )

    parsed = _parse_loso_results_json(latest)
    return RunResult(
        exp_name=exp_name,
        config_path=str(cfg_path),
        status="ok",
        results_json=str(latest),
        **parsed,
    )


def _save_summary(results: List[RunResult], out_dir: Path):
    # json
    summary_json = out_dir / "summary.json"
    with open(summary_json, "w") as f:
        json.dump([r.__dict__ for r in results], f, indent=2, ensure_ascii=False)

    # csv — 只记录 MEGC 标准的 UF1/UAR：合并数据集 + CASME II + SAMM + SMIC
    summary_csv = out_dir / "summary.csv"

    fields = [
        "exp_name",
        "status",
        "megc_uf1",
        "megc_uar",
        "casme2_uf1",
        "casme2_uar",
        "samm_uf1",
        "samm_uar",
        "smic_uf1",
        "smic_uar",
        "casme3_uf1",
        "casme3_uar",
        "config_path",
        "error",
    ]

    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {k: getattr(r, k, None) for k in fields}
            w.writerow(row)


def _parse_gpus_arg(gpus: str) -> List[str]:
    items = [x.strip() for x in gpus.split(",") if x.strip()]
    if not items:
        raise ValueError("--gpus must be a non-empty comma-separated list, e.g. 0,1")
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="comma-separated exp names, e.g. ablation_full,ablation_no_guidance")
    parser.add_argument("--exclude", default=None, help="comma-separated exp names")
    parser.add_argument("--dataset", default=None, help="override dataset_group passed to train_loso.py")
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        choices=[3, 4, 7],
        help="override model.num_classes in config (for CASME3 3/4/7 classification)",
    )
    parser.add_argument("--force", action="store_true", help="force rerun even if results exist")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", default=sys.executable, help="python executable (default: current)")
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="how many experiments to run concurrently (default: 1)",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="comma-separated GPU ids used for scheduling, e.g. 0,1. Each job will set CUDA_VISIBLE_DEVICES to one id.",
    )
    parser.add_argument(
        "--results-dir-base",
        default=str(DEFAULT_RESULTS_DIR / "ablations"),
        help="base directory for per-experiment results_dir when running in parallel; actual dir will be {base}/{exp_name}",
    )
    parser.add_argument(
        "--checkpoints-dir-base",
        default="checkpoints/ablations",
        help="base directory for per-experiment checkpoints when running in parallel; actual dir will be {base}/{exp_name}",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="directory for summary.json/summary.csv and logs (default: results/ablations). "
             "Use different values for composite vs casme3 to avoid overwriting each other.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"

    _ensure_dirs(out_dir)

    cfgs = _list_ablation_configs()
    only = set([s.strip() for s in args.only.split(",") if s.strip()]) if args.only else None
    exclude = set([s.strip() for s in args.exclude.split(",") if s.strip()]) if args.exclude else set()

    selected: List[Path] = []
    for p in cfgs:
        name = _normalize_name(p)
        if only is not None and name not in only:
            continue
        if name in exclude:
            continue
        selected.append(p)

    gpu_pool: Optional[List[str]] = None
    if args.gpus is not None:
        gpu_pool = _parse_gpus_arg(args.gpus)

    if args.parallel < 1:
        raise ValueError("--parallel must be >= 1")

    if gpu_pool is not None and args.parallel > len(gpu_pool):
        raise ValueError(f"--parallel={args.parallel} is larger than number of --gpus ({len(gpu_pool)})")

    if args.dry_run:
        print("Will run ablations:")
        for p in selected:
            print(" -", p)
        print("Logs dir:", log_dir)
        print("Summary dir:", out_dir)
        print("Parallel:", args.parallel)
        print("GPUs:", gpu_pool if gpu_pool is not None else "(not set)")
        print("results_dir_base:", args.results_dir_base)
        print("checkpoints_dir_base:", args.checkpoints_dir_base)
        return

    # serial
    if args.parallel == 1:
        all_results: List[RunResult] = []
        for p in selected:
            print(f"\n=== Running {p.name} ===")
            rr = _run_one(
                p,
                dataset_override=args.dataset,
                force=args.force,
                python_cmd=args.python,
                out_dir=out_dir,
                cuda_visible_devices=(gpu_pool[0] if gpu_pool is not None else None),
                results_dir_override=(Path(args.results_dir_base) / _normalize_name(p)),
                num_classes_override=args.num_classes,
                checkpoint_root=Path(args.checkpoints_dir_base),
            )
            print(f"[{rr.status}] {rr.exp_name} results={rr.results_json or '-'}")
            if rr.error:
                print("  error:", rr.error)
            all_results.append(rr)
            _save_summary(all_results, out_dir)

        print(f"\nDone. Summary saved to {out_dir}/summary.json and summary.csv")
        return

    # parallel scheduling (one job per GPU)
    if gpu_pool is None:
        raise ValueError("When --parallel > 1, you must provide --gpus, e.g. --gpus 0,1")

    pending = list(selected)
    running: Dict[subprocess.Popen, Dict[str, Any]] = {}
    free_gpus: List[str] = list(gpu_pool)
    all_results: List[RunResult] = []

    def _start_one(cfg: Path, gpu_id: str) -> subprocess.Popen:
        exp_name = _normalize_name(cfg)
        log_file = log_dir / f"{exp_name}.log"
        cfg_obj = _load_yaml(cfg)
        dataset_group = args.dataset or cfg_obj.get("data", {}).get("dataset_group", None) or "composite"
        results_dir = Path(cfg_obj.get("loso", {}).get("results_dir", str(DEFAULT_RESULTS_DIR)))

        # skip if existing and not force
        existing = _pick_latest_results_json(results_dir, dataset_group)
        if existing is not None and (not args.force):
            parsed = _parse_loso_results_json(existing)
            rr = RunResult(
                exp_name=exp_name,
                config_path=str(cfg),
                status="skipped",
                results_json=str(existing),
                **parsed,
            )
            all_results.append(rr)
            _save_summary(all_results, out_dir)
            print(f"[{rr.status}] {rr.exp_name} results={rr.results_json or '-'}")
            return None  # type: ignore

        exp_results_dir = Path(args.results_dir_base) / exp_name
        exp_results_dir.mkdir(parents=True, exist_ok=True)

        run_cfg_path = _prepare_cfg_with_results_dir(
            cfg,
            exp_name,
            exp_results_dir,
            checkpoint_root=Path(args.checkpoints_dir_base),
            num_classes_override=args.num_classes,
            out_dir=out_dir,
        )

        cmd = [args.python, "train_loso.py", "--no-ddp", "--gpus", "1", "--config", str(run_cfg_path)]
        if args.dataset:
            cmd += ["--dataset", args.dataset]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        lf = open(log_file, "w")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.write(f"CUDA_VISIBLE_DEVICES={gpu_id}\n\n")
        lf.flush()

        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        running[p] = {
            "cfg": cfg,
            "gpu": gpu_id,
            "log_file": str(log_file),
            "results_dir": str(exp_results_dir),
            "dataset_group": dataset_group,
            "start": time.time(),
            "log_handle": lf,
        }
        print(f"[running] {exp_name} on GPU {gpu_id}")
        return p

    while pending or running:
        # start as many as possible
        while pending and free_gpus and len(running) < args.parallel:
            cfg = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            p = _start_one(cfg, gpu_id)
            if p is None:
                # skipped immediately, release gpu
                free_gpus.append(gpu_id)

        # poll running
        finished: List[subprocess.Popen] = []
        for p, meta in list(running.items()):
            ret = p.poll()
            if ret is None:
                continue
            finished.append(p)

            meta["log_handle"].close()
            duration = time.time() - meta["start"]
            cfg = meta["cfg"]
            exp_name = _normalize_name(cfg)

            if ret != 0:
                rr = RunResult(
                    exp_name=exp_name,
                    config_path=str(cfg),
                    status="failed",
                    error=f"train_loso.py exit code {ret} (see {meta['log_file']}), duration={duration:.1f}s",
                )
                all_results.append(rr)
                _save_summary(all_results, out_dir)
                print(f"[{rr.status}] {rr.exp_name}")
            else:
                latest = _pick_latest_results_json(Path(meta["results_dir"]), meta["dataset_group"])
                if latest is None:
                    rr = RunResult(
                        exp_name=exp_name,
                        config_path=str(cfg),
                        status="failed",
                        error=f"training finished but no results json found in {meta['results_dir']} for dataset={meta['dataset_group']}",
                    )
                else:
                    parsed = _parse_loso_results_json(latest)
                    rr = RunResult(
                        exp_name=exp_name,
                        config_path=str(cfg),
                        status="ok",
                        results_json=str(latest),
                        **parsed,
                    )
                all_results.append(rr)
                _save_summary(all_results, out_dir)
                print(f"[{rr.status}] {rr.exp_name} results={rr.results_json or '-'}")

            free_gpus.append(meta["gpu"])

        for p in finished:
            running.pop(p, None)

        if running:
            time.sleep(3)

    print(f"\nDone. Summary saved to {out_dir}/summary.json and summary.csv")


if __name__ == "__main__":
    main()
