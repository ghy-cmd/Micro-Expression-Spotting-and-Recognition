#!/bin/bash

# SAMM Long Videos 数据集预处理脚本
# 用途：裁剪人脸并统一到256x256尺寸

echo "=================================="
echo "SAMM Long Videos 数据集预处理"
echo "=================================="
echo ""

# 设置参数
DATA_ROOT="data"
OUTPUT_ROOT="data/processed"
SCALE_FACTOR=1.5  # 缩放因子，适应长视频的头部运动

echo "参数配置:"
echo "  数据根目录: ${DATA_ROOT}"
echo "  输出目录: ${OUTPUT_ROOT}"
echo "  缩放因子: ${SCALE_FACTOR} (适应头部运动，比标准1.15更大)"
echo ""

# 运行预处理
python -c "
from scripts.processors.samm_lv_processor import SAMMLVProcessor

processor = SAMMLVProcessor(
    data_root='${DATA_ROOT}',
    output_root='${OUTPUT_ROOT}',
    scale_factor=${SCALE_FACTOR}
)

# 1. 处理标注
processor.process_annotations()

# 2. 裁剪人脸
processor.crop_faces()
"

echo ""
echo "=================================="
echo "预处理完成！"
echo "=================================="
