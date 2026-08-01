#!/bin/bash
# scripts/plot_all_subjects_spotting.sh
#
# 批量对 SAMM-LV 所有被试的所有视频绘制置信度曲线
#
# 用法：
#   bash scripts/plot_all_subjects_spotting.sh
#
# 输出：
#   results/spotting_debug_sammlv_full/{subject}/{video}.png
#
# 说明：
#   - 自动扫描 checkpoints/detection_ablation_sammlv_full/ 下所有 subject_XXX 目录
#   - 自动匹配 data/processed/sammlv_cropped_faces/ 下属于该被试的视频
#   - 跳过不存在 best_model.pth 的被试
#   - 单个视频失败不影响后续视频继续运行

CKPT_ROOT="checkpoints/detection_ablation_sammlv_full"
CROPPED_ROOT="data/processed/sammlv_cropped_faces"
OUT_DIR="results/spotting_debug_sammlv_full"
DEVICE="cuda"
CUDA_VISIBLE_DEVICES="3"  # 指定使用第 3 块显卡
FPS=200
WINDOW_SEC=0.4
STRIDE_SEC=0.2
P=0.45

echo "========================================"
echo "  SAMM-LV 全被试置信度曲线批量绘制"
echo "  输出目录: ${OUT_DIR}"
echo "========================================"

total_ok=0
total_skip=0
total_fail=0

# 遍历所有 subject_XXX 目录
for subj_dir in ${CKPT_ROOT}/subject_*/; do
    subj_name=$(basename "$subj_dir")       # subject_006
    subject=${subj_name#subject_}           # 006

    # 去掉末尾斜杠，规范拼接路径
    ckpt="${subj_dir%/}/best_model.pth"

    if [ ! -f "$ckpt" ]; then
        echo "[SKIP] subject_${subject}: 未找到 best_model.pth (${ckpt})"
        total_skip=$((total_skip + 1))
        continue
    fi

    echo ""
    echo "----------------------------------------"
    echo "[Subject ${subject}]  ckpt: ${ckpt}"

    # 找该被试的所有视频（sammlv_cropped_faces 下以 subject 开头的目录）
    videos=$(ls "${CROPPED_ROOT}" | grep "^${subject}_" 2>/dev/null)
    if [ -z "$videos" ]; then
        echo "  [WARN] 未找到属于被试 ${subject} 的视频，跳过"
        total_skip=$((total_skip + 1))
        continue
    fi

    for video in $videos; do
        echo -n "  [${video}] 绘图中..."
        CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} python3 detection/debug_spotting.py \
            --ckpt       "${ckpt}" \
            --subject    "${subject}" \
            --out-dir    "${OUT_DIR}" \
            --device     "${DEVICE}" \
            --fps        "${FPS}" \
            --p          "${P}" \
            2>&1
        if [ $? -eq 0 ]; then
            echo "  ✓ ${subject} 完成"
            total_ok=$((total_ok + 1))
        else
            echo "  ✗ ${subject} 失败"
            total_fail=$((total_fail + 1))
        fi
        # debug_spotting 对该被试所有视频一次性生成一张汇总图，无需逐视频循环
        break
    done
done

echo ""
echo "========================================"
echo "  完成! 成功: ${total_ok}  跳过: ${total_skip}  失败: ${total_fail}"
echo "  图片保存在: ${OUT_DIR}/"
echo "========================================"

# 汇总所有图片路径
echo ""
echo "生成图片列表 (共 $(find "${OUT_DIR}" -name "*.png" 2>/dev/null | wc -l) 张):"
find "${OUT_DIR}" -name "*.png" 2>/dev/null | sort
