#!/bin/bash
# 完整的超参数搜索脚本

echo "=================================="
echo "微表情识别超参数搜索"
echo "=================================="
echo ""

# 配置参数
CONFIG="configs/train_loso.yaml"
DATASET="composite"
N_TRIALS=50

echo "配置信息："
echo "  配置文件: $CONFIG"
echo "  数据集: $DATASET"
echo "  Trial数量: $N_TRIALS"
echo ""
echo "目标：最大化三个数据集（CASME2, SMIC_HS, SAMM）的平均F1分数"
echo ""
echo "=================================="
echo ""

# 询问用户确认
read -p "开始超参数搜索? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "开始搜索..."
    echo ""
    
    # 运行超参数搜索
    python hyperparameter_search.py \
        --config "$CONFIG" \
        --dataset "$DATASET" \
        --n-trials $N_TRIALS
    
    echo ""
    echo "=================================="
    echo "搜索完成！"
    echo "=================================="
    echo ""
    echo "结果文件："
    echo "  - 最佳配置: results/loso/best_config_*.yaml"
    echo "  - 详细结果: results/loso/study_results_*.json"
    echo ""
    echo "使用最佳配置训练："
    echo "  python train_loso.py --config results/loso/best_config_*.yaml"
    echo ""
else
    echo "已取消"
fi
