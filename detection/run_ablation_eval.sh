#!/bin/bash
# 对 results/visualize_spotting/ 下所有消融实验
# 使用固定的最优后处理配置（sammlv_full 最优，iou05 F1 最高）跑可视化，
# 并将所有实验的双指标结果汇总到 CSV。
#
# 后处理参数（已硬编码在 visualize_spotting_results.py 的 POST_* 常量中）：
#   p=0.20  extend_before=5  extend_after=50  max_duration=0.5s
#   smooth_mult=0  use_cls_filter=True

set -e
cd "$(dirname "$0")/.."   # 确保在项目根目录运行

SCORE_ROOT="results/visualize_spotting"
CSV_OUT="results/ablation_spotting_results.csv"
# 汇总所有实验（含情绪指标、per-subject F1）的统一 CSV
ALL_CSV_OUT="results/ablation_spotting_results_full.csv"

echo "========================================"
echo " 消融实验统一评估（固定最优后处理参数）"
echo "  score_root  : $SCORE_ROOT"
echo "  简洁 CSV    : $CSV_OUT"
echo "  完整 CSV    : $ALL_CSV_OUT"
echo "========================================"
echo ""

# 写 CSV 表头（简洁版）
echo "exp_name,overlap_f1,overlap_p,overlap_r,overlap_tp,overlap_fp,overlap_fn,iou05_f1,iou05_p,iou05_r,iou05_tp,iou05_fp,iou05_fn,iou05_fp_macro" > "$CSV_OUT"

# 完整版 CSV：首次运行前先删除旧文件，让 Python 自动写表头
# （因为 per-subject 列数因实验而异，Python 端 extrasaction="ignore" 可兼容）
rm -f "$ALL_CSV_OUT"

for exp_dir in "$SCORE_ROOT"/*/; do
    npz_count=$(find "$exp_dir/scores" -name "*.npz" 2>/dev/null | wc -l)
    if [ "$npz_count" -eq 0 ]; then
        echo "[SKIP] $exp_dir （无 .npz 缓存）"
        continue
    fi

    exp_name=$(basename "$exp_dir")
    echo "----------------------------------------"
    echo "[RUN] $exp_name  ($npz_count 个视频)"

    # 跑可视化（不需要 ckpt_root，直接读缓存）
    # --csv_path 指向统一汇总文件，每个实验追加一行
    conda run -n pytorch python detection/visualize_spotting_results.py \
        --score_dir "$exp_dir" \
        --csv_path  "$ALL_CSV_OUT"

    # 从生成的 spotting_metrics.json 提取指标写入简洁版 CSV
    metrics_json="$exp_dir/spotting_metrics.json"
    if [ ! -f "$metrics_json" ]; then
        echo "  [WARN] 未找到 $metrics_json，跳过"
        continue
    fi

    python3 - "$metrics_json" "$exp_name" "$CSV_OUT" <<'PYEOF'
import sys, json

path, name, csv_out = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path))

ov = d.get("global_overlap", {})
i5 = d.get("global_iou05",   {})

row = ",".join(str(x) for x in [
    name,
    round(ov.get("micro_f1",        0), 6),
    round(ov.get("micro_precision",  0), 6),
    round(ov.get("micro_recall",     0), 6),
    int(ov.get("total_tp", 0)),
    int(ov.get("total_fp", 0)),
    int(ov.get("total_fn", 0)),
    round(i5.get("micro_f1",        0), 6),
    round(i5.get("micro_precision",  0), 6),
    round(i5.get("micro_recall",     0), 6),
    int(i5.get("total_tp", 0)),
    int(i5.get("total_fp", 0)),
    int(i5.get("total_fn", 0)),
    int(i5.get("fp_macro", 0)),   # iou05 中宏表情豁免数
])
with open(csv_out, "a") as f:
    f.write(row + "\n")
print(f"  → 已写入简洁 CSV: overlap_f1={ov.get('micro_f1',0):.4f}  iou05_f1={i5.get('micro_f1',0):.4f}")
PYEOF

    echo ""
done

echo "========================================"
echo " 汇总完成"
echo "  简洁版 CSV → $CSV_OUT"
echo "  完整版 CSV → $ALL_CSV_OUT"
echo "========================================"
echo ""
echo "=== 简洁版 ==="
cat "$CSV_OUT"
