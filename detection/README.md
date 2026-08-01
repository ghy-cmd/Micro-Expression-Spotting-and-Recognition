# Detection Module

微表情检测模块，支持长视频中的微表情定位（spotting）和识别。
当前支持 **SAMM-LV** 和 **CASME3-LV** 数据集。

## 目录结构

```
detection/
├── loaders/                      # 数据加载器
│   ├── base_dataset.py           # 基础数据集类（支持 LOSO）
│   ├── sammlv_dataset.py         # SAMM-LV 数据集
│   ├── casme3lv_dataset.py       # CASME3-LV 数据集
│   └── __init__.py
├── train_detection.py            # 通用训练脚本（LOSO，支持多数据集）
├── multiscale_detector.py        # 多尺度时间检测器（双任务：detection + classification）
├── sammlv_spotting_pipeline.py   # SAMM-LV spotting 评估流水线
├── casme3lv_spotting_pipeline.py # CASME3-LV spotting 评估流水线
├── spotting_eval.py              # IoU/mAP 评估工具（严格对齐 ME-TST）
├── sammlv_gt.py                  # SAMM-LV GT 区间加载
├── casme3lv_gt.py                # CASME3-LV GT 区间加载
├── sammlv_longvideo_infer.py     # 长视频滑窗推理（通用，支持多数据集）
├── test_dataset.py               # 数据集加载验证脚本
└── README.md                     # 本文件
```

---

## 支持的数据集

| 数据集 | `dataset_group` | fps | 窗口 | 步长 | 标注文件 |
|--------|----------------|-----|------|------|----------|
| SAMM Long Videos | `sammlv` | 200 | 0.4s | 0.2s | `SAMM_LongVideos_V3_Release.xlsx` |
| CASME3 Part A (LV) | `casme3lv` | 30 | 1.0s | 0.5s | `CAS(ME)3_part_A_v2.xls` |

---

## 完整训练流程

### Step 0：环境 & 数据准备

**依赖**（在项目根目录安装）：

```bash
pip install -r requirements.txt
```

#### SAMM-LV 数据目录

```
datasets/
└── SAMM_longvideos/                      # 原始视频帧
annotations/
├── SAMM_LongVideos_V3_Release.xlsx       # 区间标注（Onset/Apex/Offset/Type）
└── SAMM_Micro_FACS_Codes_v2.xlsx        # 情绪标注
```

#### CASME3-LV 数据目录

```
data/processed/casme3_lv/
└── spNO.1/
    ├── a/
    │   └── color/          # 只取 color 模态
    │       ├── 37.jpg      # 帧文件名 = JpgIndex（标注中的帧号）
    │       ├── 38.jpg
    │       └── ...
    ├── b/color/
    └── ...
annotations/
├── CAS(ME)3_part_A_v2.xls                       # 区间标注（含 Micro/Macro）
└── cas(me)3_part_A_ME_label_JpgIndex_v2.xlsx    # 微表情情绪标注
```

> **CASME3-LV 帧号说明**：标注文件中的 Onset/Offset 是 JpgIndex，即直接对应 `{n}.jpg` 文件名，无需 ±1 转换。

---

### Step 1：数据预处理（只需跑一次）

#### SAMM-LV

```bash
python scripts/preprocess_dataset.py --dataset sammlv --stage all \
    --scales 0.025 0.1 0.2 0.4
```

#### CASME3-LV

```bash
python scripts/preprocess_dataset.py --dataset casme3lv --stage all \
    --scales 0.025 0.1 0.2 0.4
```

分阶段运行（若部分阶段已完成）：

```bash
python scripts/preprocess_dataset.py --dataset casme3lv --stage annotations
python scripts/preprocess_dataset.py --dataset casme3lv --stage crop_face
python scripts/preprocess_dataset.py --dataset casme3lv --stage extract_features \
    --scales 0.025 0.1 0.2 0.4
```

> **多尺度消融工作流**
>
> `--scales` 是「超集」，建议一次性提取所有想实验的尺度，后续切换消融无需重跑：
> ```bash
> python scripts/preprocess_dataset.py --dataset casme3lv --stage extract_features \
>     --scales 0.025 0.05 0.1 0.2 0.4
> ```
> 之后只需在 config 中修改 `model.scales` 即可，**无需重新预处理**。

---

### Step 2：确认配置

#### SAMM-LV（`configs/sammlv_detection.yaml`）

```yaml
data:
  dataset_group: sammlv
  processed_root: data/processed
  data_root: datasets
  fps: 200                         # SAMM-LV 帧率，勿改

model:
  precomputed_scales: [0.025, 0.1, 0.2, 0.4]  # 与预处理 --scales 一致（超集）
  scales: [0.025, 0.1, 0.2, 0.4]              # 本次训练使用的尺度（子集）

training:
  neutral_in_classification: true  # true=4分类(含中性), false=3分类(仅微表情)

spotting_eval:
  enabled: true
  window_sec: 0.4
  stride_sec: 0.2
  p: 0.55
  eval_interval: 5
  limit_videos: null
```

#### CASME3-LV（`configs/casme3lv_detection.yaml`）

```yaml
data:
  dataset_group: casme3lv
  processed_root: data/processed
  data_root: data/processed        # casme3_lv 帧在此目录下
  fps: 30                          # CASME3-LV color 视频帧率

model:
  precomputed_scales: [0.025, 0.1, 0.2, 0.4]
  scales: [0.025, 0.1, 0.2, 0.4]

spotting_eval:
  enabled: true
  window_sec: 1.0                  # 30fps × 1.0s = 30帧窗口
  stride_sec: 0.5
  p: 0.55
  eval_interval: 5
  limit_videos: null
```

> **注意**：`model.scales` 必须是 `model.precomputed_scales` 的子集，否则 Dataset 初始化时会立刻报错提示。

---

### Step 3：训练

```bash
# SAMM-LV（默认配置）
python detection/train_detection.py

# CASME3-LV
python detection/train_detection.py --config configs/casme3lv_detection.yaml
```

训练会自动进行 LOSO（Leave-One-Subject-Out）交叉验证，对每个被试依次：

1. 该被试作为测试集，其余作为训练集
2. 训练开始前，用**全量所有 subject 的 GT** 一次性计算全局 `k_p`（严格对齐 ME-TST）
3. 每隔 `spotting_eval.eval_interval` 个 epoch 在长视频上做 spotting 评估
4. 以 **mAP@0.5** 为标准保存 best model（首次 spotting eval 前 fallback 用 val_acc）

**训练过程输出示例（CASME3-LV）**：

```
[Spotting CASME3-LV] Global k_p = 12  (computed from all 300 GT intervals)

################################################################################
# LOSO: dataset=casme3lv, test_subject=spNO.1
################################################################################

Epoch  5/30 | Loss=0.381 | DetLoss=0.190 | ClsLoss=0.191
  [Spotting] Epoch 5: mAP=0.2841  F1=0.2612  P=0.2900  R=0.2380
  ✓ Best model updated: Epoch 5, mAP=0.2841
...
```

---

### Step 4：查看结果

训练结果保存在：

- `checkpoints/{dataset}_detection_{timestamp}/subject_{id}/best_model.pth`
- `results/loso/{dataset}_detection_{timestamp}/loso_summary.json`

`loso_summary.json` 关键字段：

```json
{
  "avg_val_acc": 0.85,
  "avg_spotting_map": 0.41,
  "avg_spotting_f1": 0.38,
  "avg_spotting_recall": 0.45
}
```

---

## Spotting 评估说明（ME-TST 严格对齐）

评估流程严格对齐 [ME-TST](https://github.com/lintyleo/ME-TST)：

| 参数 | SAMM-LV | CASME3-LV | 说明 |
|------|---------|-----------|------|
| 滑窗大小 | 0.4s | 1.0s | `spotting_eval.window_sec` |
| 步长 | 0.2s | 0.5s | window / 2 |
| Moilanen 阈值系数 `p` | **0.55** | **0.55** | `threshold = mean + p × (max - mean)` |
| `k_p` | **全局固定** | **全局固定** | 所有 subject GT 平均区间长度的一半 |
| IoU 阈值 | **0.5** | **0.5** | TP 判定标准，ME-TST 官方 `MeanAveragePrecision2d` |

**`k_p` 计算方式**：在 LOSO 循环开始前，用**所有 subject 的全量 GT** 一次性算出，整个 LOSO 所有 fold 共用同一个值——与 ME-TST `cal_k_p` 完全一致。

---

## 数据格式

### 预处理输出

#### SAMM-LV

| 路径 | 格式 | 说明 |
|------|------|------|
| `data/processed/sammlv_annotations.csv` | CSV | 标注（id, subject, video_name, reference_frame, …） |
| `data/processed/sammlv_features/face_features/{video}/{frame}_feature.pt` | Tensor | 各帧人脸特征 |
| `data/processed/sammlv_features/optical_flow/{sample_id}/flow_{prev}_{ref}.pt` | Tensor | 各尺度光流 |

#### CASME3-LV

| 路径 | 格式 | 说明 |
|------|------|------|
| `data/processed/casme3lv_annotations.csv` | CSV | 标注（id, subject, video_name, reference_frame, …） |
| `data/processed/casme3lv_features/face_features/{video_key}/{frame}_feature.pt` | Tensor | 各帧人脸特征，`video_key = spNO.1_a` |
| `data/processed/casme3lv_features/optical_flow/{sample_id}/flow_{prev}_{ref}.pt` | Tensor | 各尺度光流 |
| `data/processed/casme3lv_cropped_faces/{video_key}/{frame}.jpg` | JPEG | 裁剪后人脸帧 |

### DataLoader 输出（两个数据集格式一致）

```python
features = {
    'face_features': Tensor,  # (B, num_scales+1, 256, 64, 64)
    'optical_flows': Tensor,  # (B, num_scales, 3, H, W)
}
targets = {
    'label': int,             # 0:Positive  1:Negative  2:Surprise
    'micro_probability': float,
    'is_neutral': bool,
    'sample_id': str,
}
```

---

## 扩展其他数据集

1. 写 `scripts/processors/{dataset}_processor.py`（继承 `BaseProcessor`）
2. 写 `detection/{dataset}_gt.py`（GT 区间加载）
3. 写 `detection/{dataset}_spotting_pipeline.py`（评估流水线）
4. 写 `detection/loaders/{dataset}_dataset.py`（继承 `BaseDetectionDataset`）
5. 在 `scripts/preprocess_dataset.py` 的 `PROCESSORS` 和 `MULTISCALE_DATASETS` 中注册
6. 在 `detection/train_detection.py` 中注册：

```python
@register_spotting_eval('new_dataset')
def _spotting_eval_new(test_subject, ckpt_path, config, device, k_p=None):
    from detection.new_dataset_spotting_pipeline import run_spotting_eval_for_subject
    ...
```

---

## 常见问题

**Q: 报错 `scales_sec 中有尺度未被预处理`**

A: `model.scales` 中包含了磁盘上不存在的尺度。检查 `model.precomputed_scales` 与预处理时的 `--scales` 是否一致，或重新运行对应数据集的 `extract_features` 阶段。

**Q: CASME3-LV 帧号与文件名对应关系**

A: 标注文件中的 Onset/Offset 是 **JpgIndex**，直接对应 `{n}.jpg`，例如 Onset=355 对应 `355.jpg`，无需 ±1 转换。

**Q: Spotting eval 很慢**

A: 调试时设置 `spotting_eval.limit_videos: 3`，正式训练时恢复 `null`。

**Q: 如何只跑单个 subject 快速验证代码**

A: 直接调用 `train_one_subject`：
```python
import yaml
from detection.train_detection import train_one_subject

with open('configs/casme3lv_detection.yaml') as f:
    config = yaml.safe_load(f)

train_one_subject(config, test_subject='spNO.1', dataset_group='casme3lv',
                  timestamp='debug', device='cuda')
```

**Q: TensorBoard 如何查看训练曲线**

```bash
tensorboard --logdir runs/
```
可查看 `Loss/train`、`Spotting/mAP`、`Spotting/F1` 等指标。
