# Spotting 后处理方法对比

## 方法对比

### V1: 峰值点扩展（原方法，ME-TST标准）

```python
def spotting_postprocess(per_frame_score, k_p, p):
    score_sm = smooth(per_frame_score, k_p * 2)
    thr = moilanen_threshold(score_sm, p)
    peaks, _ = find_peaks(score_sm, height=thr, distance=k_p)
    return peaks_to_intervals(peaks, k_p)  # [peak-k_p, peak+k_p]
```

**流程：**
1. 平滑：box filter，窗口大小 = k_p × 2
2. 阈值：threshold = mean + p × (max - mean)
3. 找峰值：scipy.signal.find_peaks
4. 扩展：每个峰值点 → [peak - k_p, peak + k_p]

**示例：**
```
score_sm:  [0.1, 0.2, 0.3, 0.5, 0.6, 0.5, 0.3, 0.2, 0.1]
index:      [  0,   1,   2,   3,   4,   5,   6,   7,   8]
threshold:  0.4
peaks:      [4]  # 只找到峰值点
扩展(k_p=2): [4-2, 4+2] = [2, 6]
```

**优点：**
- 与ME-TST标准一致
- 简单直接

**缺点：**
- 只用峰值点信息，忽略了其他超阈值的帧
- 如果峰值偏离GT中心，扩展后的区间也会偏离

---

### V2: 超阈值区间扩展（改进方法）

```python
def spotting_postprocess_v2(per_frame_score, k_p, p):
    score_sm = smooth(per_frame_score, k_p * 2)
    thr = moilanen_threshold(score_sm, p)
    
    # 找所有超阈值的连续区间
    above = score_sm > thr
    intervals = find_continuous_regions(above)
    
    # 对每个区间扩展 ±k_p
    expanded = [Interval(itv.onset - k_p, itv.offset + k_p) for itv in intervals]
    
    # 合并重叠区间
    return merge_intervals(expanded)
```

**流程：**
1. 平滑：同V1
2. 阈值：同V1
3. 找超阈值区间：所有 score > threshold 的连续帧段
4. 扩展：对每个区间的起止点分别扩展 ±k_p
5. 合并：处理扩展后可能产生的重叠

**示例：**
```
score_sm:  [0.1, 0.2, 0.3, 0.5, 0.6, 0.5, 0.3, 0.2, 0.1]
index:      [  0,   1,   2,   3,   4,   5,   6,   7,   8]
threshold:  0.4
超阈值:                    [3,  4,  5]  # 连续区间
扩展(k_p=2): [3-2, 5+2] = [1, 7]
```

**优点：**
- 利用了所有超阈值帧的信息
- 区间更长，覆盖更全面
- 对于宽峰或平顶峰效果更好

**缺点：**
- 可能产生更长的区间，增加FP风险
- 与ME-TST标准不完全一致

---

## 对比案例

### 案例1：窄峰（V1和V2效果接近）

```
GT:        [1911, 1987] (77帧)
score曲线:      /\
            ___/  \___
阈值:       ----xx----
```

**V1 (峰值点):**
```
peaks = [1949]
区间 = [1949-41, 1949+41] = [1908, 1990]
IoU = 79/80 = 0.988 ✅
```

**V2 (超阈值区间):**
```
超阈值区间 = [1948, 1950]
扩展 = [1948-41, 1950+41] = [1907, 1991]
IoU = 80/82 = 0.976 ✅
```

结论：效果相近

---

### 案例2：宽峰（V2优势明显）

```
GT:        [1911, 1987] (77帧)
score曲线:     /‾‾‾‾\
            __/      \__
阈值:       ---xxxxxx---
```

**V1 (峰值点):**
```
peaks = [1930]  # 峰值偏早
区间 = [1930-41, 1930+41] = [1889, 1971]
IoU = 61/93 = 0.656 ✅ (刚好过阈值)
```

**V2 (超阈值区间):**
```
超阈值区间 = [1920, 1960]
扩展 = [1920-41, 1960+41] = [1879, 2001]
IoU = 77/107 = 0.720 ✅ (更好)
```

结论：V2利用了整个宽峰信息，效果更好

---

### 案例3：双峰（V2可能合并）

```
GT:        [100, 150] 和 [200, 250]
score曲线:   /\      /\
          __/  \____/  \__
阈值:     ---xx----xx---
```

**V1 (峰值点):**
```
peaks = [120, 230]
区间 = [79, 161] 和 [189, 271]
结果：2个预测区间，正确匹配2个GT
```

**V2 (超阈值区间):**
```
超阈值区间 = [115, 125] 和 [225, 235]
扩展 = [74, 166] 和 [184, 276]
结果：2个预测区间，正确匹配2个GT
```

结论：两者都能正确分离双峰

---

## 参数调整

### p值对比

| p值 | 阈值高低 | V1效果 | V2效果 |
|-----|---------|--------|--------|
| 0.55 | 高（保守） | 可能漏检 | 可能漏检 |
| 0.50 | 中等 | 较平衡 | 覆盖更全 |
| 0.45 | 低（敏感） | 更多FP | 更好覆盖，但FP风险增加 |

### 当前设置

- **p = 0.45**（降低阈值，更敏感）
- **使用 V2 方法**（超阈值区间扩展）
- **k_p = 41**（保持不变）

预期效果：
- ✅ Recall提升（减少漏检）
- ⚠️ Precision可能下降（可能更多误报）
- 🎯 F1可能提升（如果之前Recall太低）

---

## 运行测试

```bash
# 使用新方法测试被试006
python detection/debug_spotting.py --subject 006

# 对比结果
# 查看生成的图像：results/spotting_debug/spotting_debug_subject006.png
# 查看详细输出：包含每个视频的GT/Pred区间对比和IoU计算
```
