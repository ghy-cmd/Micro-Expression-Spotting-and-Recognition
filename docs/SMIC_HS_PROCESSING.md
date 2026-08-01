# SMIC_HS数据集处理指南

## 数据集特点

SMIC_HS数据集具有以下特殊性：
1. **没有标注文件**：标签信息通过目录结构组织
2. **没有顶点帧标注**：需要使用算法自动检测
3. **目录结构**：`{subject}/micro/{emotion}/{video}/`

## 处理流程

SMIC_HS数据集需要4个阶段的处理：

### 阶段1：扫描数据集结构 (annotations)
```bash
python scripts/preprocess_dataset.py \
    --dataset smic_hs \
    --stage annotations
```

**功能**：
- 扫描`data/SMIC_HS`目录结构
- 从路径解析情绪标签（positive/negative/surprise）
- 提取起始帧编号（从第一个帧文件名）
- 生成初步标注文件（apex_frame设为-1）

**输出**：
- `data/processed/smic_hs_annotations.csv`

### 阶段2：检测顶点帧 (detect_apex) ⭐新增⭐
```bash
python scripts/preprocess_dataset.py \
    --dataset smic_hs \
    --stage detect_apex
```

**功能**：
- 使用**光流+光应变+RoI**方法检测顶点帧
- 关键技术：
  - 只需首帧检测68个landmark（降低成本）
  - 使用鼻子作为参考点进行头部运动补偿
  - 计算7个RoI的光流和光应变特征
  - 通过峰值统计找到apex帧
- 如果检测失败，使用中间帧作为备选

**输出**：
- 更新`data/processed/smic_hs_annotations.csv`（填充apex_frame）

### 阶段3：裁剪人脸 (crop_face)
```bash
python scripts/preprocess_dataset.py \
    --dataset smic_hs \
    --stage crop_face
```

**功能**：
- 裁剪onset和apex帧
- 人脸对齐和归一化到256×256

**输出**：
- `data/processed/smic_hs_cropped_faces/{subject}/{video}/onset_frame_{idx}.jpg`
- `data/processed/smic_hs_cropped_faces/{subject}/{video}/apex_frame_{idx}.jpg`

### 阶段4：提取特征 (extract_features)
```bash
python scripts/preprocess_dataset.py \
    --dataset smic_hs \
    --stage extract_features
```

**功能**：
- 提取人脸特征（landmarks + deep features）
- 提取光流特征（u + v + strain）

**输出**：
- `data/processed/smic_hs_features/face_features/`
- `data/processed/smic_hs_features/optical_flow/`

## 一键处理

```bash
python scripts/preprocess_dataset.py \
    --dataset smic_hs \
    --stage all
```

这将依次执行：annotations → detect_apex → crop_face → extract_features

## 顶点帧检测方法说明

### 采用方法：光流+应变+RoI

**核心思路**：
1. 在首帧检测68个面部landmark
2. 定义7个RoI区域：
   - 右眉、左眉
   - 右嘴角、左嘴角
   - 右眼、左眼
   - 全局（除去眼、眉、嘴）
3. 对每一帧计算光流和光应变
4. 使用鼻尖作为参考点，去除头部运动
5. 计算每个RoI的特征序列
6. 通过峰值统计找到apex

**优势**：
- ✅ 只需首帧检测（比逐帧检测快10-20倍）
- ✅ 头部运动补偿（鼻子参考点）
- ✅ 多RoI融合（更准确）
- ✅ 光应变特征（捕捉形变）

**相关代码**：
- `scripts/utils/apex_detector.py`：顶点帧检测器
- `scripts/processors/smic_hs_processor.py`：SMIC_HS处理器

## 数据集统计

运行后会输出：
- 样本总数
- 情绪分布（positive/negative/surprise）
- 3分类标签分布
- 跳过/失败的样本详情

## 注意事项

1. **依赖模型文件**：
   - `weights/dlib/shape_predictor_68_face_landmarks.dat`
   - 下载：http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

2. **顶点帧检测失败**：
   - 如果人脸检测失败，会自动使用中间帧作为备选
   - 失败样本会详细记录在日志中

3. **计算时间**：
   - detect_apex阶段最耗时（需要计算光流）
   - 使用Farneback算法（快速，约15倍于TVL1）
   - 单个视频约10-30秒

## 与其他数据集的对比

| 数据集 | 阶段数 | 特殊处理 |
|--------|--------|----------|
| CASME2 | 3 | 有标注文件，有apex标注 |
| SAMM | 3 | 有标注文件，有apex标注 |
| CASME3 | 3 | 有标注文件，有apex标注 |
| SMIC_HS | **4** | **需要detect_apex阶段** |

SMIC_HS是唯一需要自动检测顶点帧的数据集。
