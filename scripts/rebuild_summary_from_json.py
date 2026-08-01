"""scripts/rebuild_summary_from_json.py

从 train_loso.py 生成的 *_loso_results_*.json 重新构建 summary.csv。

使用场景：你不想重新训练，但需要把新增字段（例如 per_dataset_recall / dataset_recall_mean_of_means）重新写入 CSV。

默认行为：
- 从 docs/summary_composite.csv 读取每行的 results_json 和 config_path（如果存在）
- 逐个加载 json，提取 overall_metrics + per_dataset_f1/per_dataset_recall
- 输出一个新的 CSV（默认覆盖原文件，建议先指定 --out 另存）

用法示例：
  python scripts/rebuild_summary_from_json.py \
    --in-csv docs/summary_composite.csv \
    --out-csv docs/summary_composite.rebuilt.csv

  # 也可以直接覆盖：
  python scripts/rebuild_summary_from_json.py --in-csv docs/summary_composite.csv --out-csv docs/summary_composite.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _get_metric(overall: Dict[str, Any], name: str) -> Dict[str, Optional[float]]:
    v = overall.get(name, {}) or {}
    return {
        "mean": float(v.get("mean")) if v.get("mean") is not None else None,
        "std": float(v.get("std")) if v.get("std") is not None else None,
    }


def _load_results_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _collect_dataset_names(rows: List[Dict[str, Any]]) -> List[str]:
    ds_set = set()
    for row in rows:
        for key in ("per_dataset_f1", "per_dataset_recall"):
            d = row.get(key) or {}
            for ds in d.keys():
                ds_set.add(ds)
    return sorted(ds_set)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-csv", required=True, help="existing summary csv containing results_json column")
    parser.add_argument("--out-csv", required=True, help="output csv path")
    args = parser.parse_args()

    in_csv = Path(args.in_csv)
    out_csv = Path(args.out_csv)

    if not in_csv.exists():
        raise FileNotFoundError(f"Input csv not found: {in_csv}")

    # 读取原 csv 的行（我们以 results_json 为准重建指标）
    base_rows: List[Dict[str, Any]] = []
    with open(in_csv, newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None:
            raise ValueError(f"Empty csv: {in_csv}")
        for row in r:
            base_rows.append(row)

    rebuilt: List[Dict[str, Any]] = []

    for row in base_rows:
        results_json = row.get("results_json")
        if not results_json:
            # 保持原样
            rebuilt.append(row)
            continue

        jp = Path(results_json)
        if not jp.exists():
            # 找不到 json，保留原行但打标
            new_row = dict(row)
            new_row["status"] = row.get("status") or "failed"
            new_row["error"] = (row.get("error") or "") + f" | results_json not found: {results_json}"
            rebuilt.append(new_row)
            continue

        obj = _load_results_json(jp)
        overall = obj.get("overall_metrics", {}) or {}

        acc = _get_metric(overall, "accuracy")
        prec = _get_metric(overall, "precision")
        rec = _get_metric(overall, "recall")
        f1 = _get_metric(overall, "f1")

        per_dataset_f1 = obj.get("per_dataset_f1") or {}
        dataset_f1_mean_of_means = obj.get("dataset_f1_mean_of_means")

        per_dataset_recall = obj.get("per_dataset_recall") or {}
        dataset_recall_mean_of_means = obj.get("dataset_recall_mean_of_means")

        new_row = dict(row)
        # overall
        new_row["accuracy_mean"] = acc["mean"]
        new_row["accuracy_std"] = acc["std"]
        new_row["precision_mean"] = prec["mean"]
        new_row["precision_std"] = prec["std"]
        new_row["recall_mean"] = rec["mean"]
        new_row["recall_std"] = rec["std"]
        new_row["f1_mean"] = f1["mean"]
        new_row["f1_std"] = f1["std"]

        # composite per-dataset
        new_row["dataset_f1_mean_of_means"] = float(dataset_f1_mean_of_means) if dataset_f1_mean_of_means is not None else None
        new_row["dataset_recall_mean_of_means"] = (
            float(dataset_recall_mean_of_means) if dataset_recall_mean_of_means is not None else None
        )

        # stash dicts for later column expansion
        new_row["per_dataset_f1"] = per_dataset_f1
        new_row["per_dataset_recall"] = per_dataset_recall

        rebuilt.append(new_row)

    dataset_names = _collect_dataset_names(rebuilt)

    # 输出字段：对齐 run_ablations.py 的 summary.csv
    fields: List[str] = [
        "exp_name",
        "status",
        "results_json",
        "accuracy_mean",
        "accuracy_std",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "dataset_f1_mean_of_means",
        "dataset_recall_mean_of_means",
    ]

    for ds in dataset_names:
        fields += [
            f"{ds}_f1_mean",
            f"{ds}_f1_std",
            f"{ds}_count",
            f"{ds}_recall_mean",
            f"{ds}_recall_std",
            f"{ds}_recall_count",
        ]

    # 原 csv 常见的附加列
    for extra in ("config_path", "error"):
        if any(extra in r for r in rebuilt):
            fields.append(extra)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        for r in rebuilt:
            row_out: Dict[str, Any] = {}
            for k in fields:
                row_out[k] = r.get(k)

            # 展开 per-dataset 列
            pdf1 = r.get("per_dataset_f1") or {}
            pdrec = r.get("per_dataset_recall") or {}

            for ds in dataset_names:
                # init
                row_out[f"{ds}_f1_mean"] = None
                row_out[f"{ds}_f1_std"] = None
                row_out[f"{ds}_count"] = None
                row_out[f"{ds}_recall_mean"] = None
                row_out[f"{ds}_recall_std"] = None
                row_out[f"{ds}_recall_count"] = None

                if ds in pdf1:
                    d = pdf1.get(ds, {}) or {}
                    row_out[f"{ds}_f1_mean"] = d.get("mean")
                    row_out[f"{ds}_f1_std"] = d.get("std")
                    row_out[f"{ds}_count"] = d.get("count")

                if ds in pdrec:
                    d = pdrec.get(ds, {}) or {}
                    row_out[f"{ds}_recall_mean"] = d.get("mean")
                    row_out[f"{ds}_recall_std"] = d.get("std")
                    row_out[f"{ds}_recall_count"] = d.get("count")

            w.writerow(row_out)

    print(f"Wrote rebuilt csv to: {out_csv}")


if __name__ == "__main__":
    main()
