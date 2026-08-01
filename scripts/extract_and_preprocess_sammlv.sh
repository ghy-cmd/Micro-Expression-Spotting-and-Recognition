#!/usr/bin/env bash
# 解压 SAMM-LV 分卷并执行预处理特征提取
# 用法：bash scripts/extract_and_preprocess_sammlv.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

# ── 1. 解压 ──────────────────────────────────────────────────────────────────
echo "=================================="
echo "解压 SAMM_longvideos 到 ${DATA_DIR}"
echo "=================================="

cd "${DATA_DIR}"

if [[ ! -f "SAMM_longvideos.zip" ]]; then
    echo "[错误] 未找到 ${DATA_DIR}/SAMM_longvideos.zip" >&2
    exit 1
fi

7z x SAMM_longvideos.zip -o"${DATA_DIR}" -y

echo "解压完成"

# ── 2. 回到项目根目录 ────────────────────────────────────────────────────────
cd "${ROOT_DIR}"

echo ""
echo "=================================="
echo "开始预处理：特征提取（SAMM-LV）"
echo "=================================="

python scripts/preprocess_dataset.py \
    --dataset sammlv \
    --stage all \
    --scales 0.025 0.1 0.2 0.4 0.8 1.2

echo ""
echo "=================================="
echo "全部完成"
echo "=================================="
