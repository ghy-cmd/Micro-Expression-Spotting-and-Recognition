# Spotting评估统一：有重叠即TP

## 📋 修改概览

所有spotting评估相关代码已统一为"有重叠即TP"的评估标准，不再使用IoU@0.5阈值。

---

## 🔧 修改文件列表

### 1. **detection/spotting_eval.py**
- ✅ 新增 `eval_with_overlap()` 函数
- ✅ 保留 `eval_iou_map()` 函数（向后兼容）

### 2. **detection/debug_spotting.py**
- ✅ 使用 `eval_with_overlap()`
- ✅ 输出格式：`F1 / Precision / Recall / TP / FP / FN`
- ✅ 移除 mAP 指标

### 3. **detection/sammlv_spotting_pipeline.py**
- ✅ 导入改为 `eval_with_overlap`
- ✅ 调用改为 `eval_with_overlap(pred_by_video, gt_by_video)`
- ✅ 移除 `iou_threshold` 参数

### 4. **detection/casme3lv_spotting_pipeline.py**
- ✅ 导入改为 `eval_with_overlap`
- ✅ 调用改为 `eval_with_overlap(pred_by_video, gt_by_video)`
- ✅ 移除 `iou_threshold` 参数

### 5. **detection/train_detection.py**
- ✅ 训练时spotting评估使用F1代替mAP作为主要指标
- ✅ 输出格式统一：`F1 / P / R / TP / FP / FN`
- ✅ Best model 选择基于 F1 分数
- ✅ TensorBoard 记录 F1 / P / R
- ✅ 函数注释改为"有重叠即TP"

---

## 📊 核心函数：eval_with_overlap

### 定义位置
`detection/spotting_eval.py` (第278行开始)

### 函数签名
```python
def eval_with_overlap(
    pred_by_video: Dict[str, List[Interval]],
    gt_by_video: Dict[str, List[Interval]],
) -> Dict[str, float]:
```

### 匹配规则
1. **贪心匹配**：每个GT区间最多匹配一个Pred区间
2. **优先策略**：优先匹配重叠帧数最多的Pred
3. **TP条件**：只要有任何帧重叠（overlap > 0）即算TP
4. **FP计算**：未匹配的Pred区间都算FP
5. **FN计算**：未匹配的GT区间都算FN

### 返回指标
```python
{
    "tp": int,         # True Positives
    "fp": int,         # False Positives
    "fn": int,         # False Negatives
    "precision": float,  # TP / (TP + FP)
    "recall": float,     # TP / (TP + FN)
    "f1": float,         # 2 * P * R / (P + R)
}
```

### 匹配算法伪代码
```python
for each GT interval:
    best_overlap = 0
    best_pred = None
    
    for each Pred interval (not already matched):
        overlap = calculate_overlap(GT, Pred)
        if overlap > best_overlap:
            best_overlap = overlap
            best_pred = Pred
    
    if best_pred is not None:
        TP += 1
        mark_as_matched(best_pred)

FP = total_preds - matched_preds
FN = total_GT - TP
```

---

## 🔄 评估标准对比

### 旧标准：IoU@0.5
```
条件：IoU = Intersection / Union >= 0.5
示例：
  GT:   [1911, 1987] (77帧)
  Pred: [1881, 1955] (75帧)
  重叠: [1911, 1955] = 45帧
  IoU:  45 / 107 = 0.421 ❌ 不算TP
```

### 新标准：有重叠即TP
```
条件：Overlap > 0
示例：
  GT:   [1911, 1987] (77帧)
  Pred: [1881, 1955] (75帧)
  重叠: [1911, 1955] = 45帧
  ✅ 算TP
```

---

## 📈 输出格式统一

### 训练时（train_detection.py）
```
[Spotting] Epoch 10: F1=0.6250  P=0.7143  R=0.5556  TP=5  FP=2  FN=4
✓ Best model updated: Epoch 10, F1=0.6250
```

### 调试时（debug_spotting.py）
```
================================================================================
Spotting 评估结果  (subject=006, only micro, 有重叠即TP)
================================================================================
  F1:        0.6250
  Precision: 0.7143
  Recall:    0.5556
  TP=5  FP=2  FN=4
================================================================================
```

### Pipeline返回（sammlv_spotting_pipeline.py）
```python
metrics = {
    "tp": 5,
    "fp": 2,
    "fn": 4,
    "precision": 0.7143,
    "recall": 0.5556,
    "f1": 0.6250,
    "k_p": 41.0,
    "num_videos": 4.0,
    "num_gt": 11.0
}
```

---

## 🎯 后处理配置

### 超阈值区间扩展（v2）
使用 `spotting_postprocess_v2` 代替原来的 `spotting_postprocess`：
- 找到所有超阈值的连续区间
- 对每个区间的起止点扩展 ±k_p 帧
- 合并重叠区间
- 过滤掉超过1秒的长区间

### 参数配置
```yaml
# configs/sammlv_detection.yaml
spotting_eval:
  p: 0.45                # Moilanen阈值参数（降低）
  max_duration_sec: 1.0  # 最大区间长度（新增）
```

---

## ⚠️ 注意事项

### 1. 与论文标准的差异
- **论文标准**：通常使用 IoU@0.5
- **当前标准**：有重叠即TP
- **说明**：需要在论文方法部分明确说明评估标准的修改理由

### 2. 指标命名
- **旧代码**：`best_spotting_map`（虽然现在存的是F1）
- **新语义**：这个变量现在实际存储的是 F1 分数
- **建议**：可以重命名为 `best_spotting_f1`（可选）

### 3. 向后兼容
- `eval_iou_map()` 函数仍保留在代码中
- 如需切换回IoU@0.5评估，只需修改调用点

---

## 🚀 使用方式

### 调试单个被试
```bash
python detection/debug_spotting.py --subject 006
```

### 训练（自动使用新评估）
```bash
python detection/train_detection.py
```

### 手动调用评估
```python
from detection.spotting_eval import eval_with_overlap

metrics = eval_with_overlap(
    pred_by_video={'006_1': [Interval(100, 200)]},
    gt_by_video={'006_1': [Interval(150, 250)]}
)
print(f"F1: {metrics['f1']:.4f}")
```

---

## ✅ 验证清单

- [x] spotting_eval.py 添加 eval_with_overlap
- [x] debug_spotting.py 使用新评估
- [x] sammlv_spotting_pipeline.py 使用新评估
- [x] casme3lv_spotting_pipeline.py 使用新评估
- [x] train_detection.py 使用新评估
- [x] 所有文件语法检查通过
- [x] 输出格式统一（F1 / P / R / TP / FP / FN）
- [x] 移除 mAP 相关输出
- [x] 更新函数注释和文档字符串

---

## 📝 后续工作

1. **论文撰写**：在方法部分说明评估标准修改
2. **实验对比**：可选择性保留IoU@0.5结果作为对比实验
3. **代码重命名**：考虑将 `best_spotting_map` 重命名为 `best_spotting_f1`
4. **文档完善**：更新README和其他相关文档

---

最后更新：2026-03-26
