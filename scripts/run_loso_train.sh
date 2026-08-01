#!/bin/bash
# LOSO训练启动脚本 - 禁用TensorFlow警告

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 禁用TensorFlow警告
export TF_CPP_MIN_LOG_LEVEL=3  # 0=全部, 1=INFO, 2=WARNING, 3=ERROR
export TF_ENABLE_ONEDNN_OPTS=0  # 禁用oneDNN提示

# GPU设置（根据需要调整）
export CUDA_VISIBLE_DEVICES=0

# 配置参数
CONFIG="configs/train_loso.yaml"
DATASET="composite"  # 或 "casme3"
GPUS=1  # 使用的GPU数量

echo "========================================"
echo "LOSO Training Script"
echo "========================================"
echo "Config: $CONFIG"
echo "Dataset: $DATASET"
echo "GPUs: $GPUS"
echo "TensorFlow warnings: DISABLED"
echo "========================================"

# 运行训练
python3 train_loso.py \
    --config $CONFIG \
    --dataset $DATASET \
    --gpus $GPUS

echo "========================================"
echo "Training completed!"
echo "========================================"
