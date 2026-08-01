#!/bin/bash
# 对 results/visualize_spotting/ 下所有有 .npz 缓存的实验配置
# 运行超参数搜索（IoU≥0.5 F1，不平滑，使用分类概率），最后汇总最优结果

set -e
cd "$(dirname "$0")/.."   # 确保在项目根目录运行

SCORE_ROOT="results/visualize_spotting"
MODE="v3"
METRIC="iou05"
TOP_K=5

echo "========================================"
echo " 批量超参数搜索"
echo "  score_root : $SCORE_ROOT"
echo "  mode       : $MODE"
echo "  metric     : $METRIC"
echo "========================================"
echo ""

best_f1=0
best_exp=""
best_json=""

for exp_dir in "$SCORE_ROOT"/*/; do
    # 必须有 scores/*.npz
    npz_count=$(find "$exp_dir/scores" -name "*.npz" 2>/dev/null | wc -l)
    if [ "$npz_count" -eq 0 ]; then
        echo "[SKIP] $exp_dir （无 .npz 缓存）"
        continue
    fi

    exp_name=$(basename "$exp_dir")
    echo "----------------------------------------"
    echo "[RUN] $exp_name  ($npz_count 个视频)"

    conda run -n pytorch python detection/search_postprocess_params.py \
        --score_dir "$exp_dir" \
        --mode "$MODE" \
        --metric "$METRIC" \
        --top_k "$TOP_K"

    echo ""
done

# ── 汇总：读取各实验保存的 JSON，找全局最优 ─────────────────────────
echo "========================================"
echo " 汇总各实验最优 F1（IoU≥0.5）"
echo "========================================"
printf "%-55s  %8s  %5s  %5s  %5s  %5s  %5s  %5s\n" \
    "实验配置" "F1" "P" "R" "TP" "FP" "FN" "mIoU"
echo "------------------------------------------------------------------------"

for exp_dir in "$SCORE_ROOT"/*/; do
    json="$exp_dir/postprocess_search_${MODE}_${METRIC}.json"
    [ -f "$json" ] || continue
    exp_name=$(basename "$exp_dir")

    # 用 python 读 JSON 第一条（最优）
    python3 - "$json" "$exp_name" <<'PYEOF'
import sys, json
path, name = sys.argv[1], sys.argv[2]
data = json.load(open(path))
top = data["top_results"][0]
m = top["metrics"]
p = top["params"]
print(f"{name:<55}  {m['f1']:8.4f}  {m['precision']:5.4f}  {m['recall']:5.4f}  "
      f"{m['tp']:5d}  {m['fp']:5d}  {m['fn']:5d}  {m.get('mean_iou',0):5.4f}")
print(f"  └─ params: p={p['p']}  bef={p['extend_before']}  aft={p['extend_after']}  "
      f"maxDur={p['max_duration_sec']}  smMul={p['smooth_mult']}  cls={p['use_cls_filter']}")
PYEOF
done

echo ""
echo "搜索完成。"
