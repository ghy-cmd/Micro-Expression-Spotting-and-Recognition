# LOSO微表情数据加载模块

## 概述

本模块实现了基于LOSO (Leave-One-Subject-Out) 交叉验证的微表情数据加载器，支持以下数据集：

- **Composite组**: CASME2 + SMIC_HS + SAMM（三个数据集组合）
- **CASME3组**: CASME3（单独）

## 特征说明

### 1. 人脸特征 (Face Features)
- **形状**: `(2, 256, 64, 64)`
- **内容**: 
  - 第一个: onset帧的HRNet特征图
  - 第二个: apex帧的HRNet特征图
- **提取方法**: 使用预训练的StackedHGNet模型提取256通道、64×64分辨率的特征图

### 2. 光流特征 (Optical Flow)
- **形状**: `(3, H, W)` （H和W通常为256×256）
- **内容**:
  - 第1通道: flow_u (x方向/水平光流分量)
  - 第2通道: flow_v (y方向/竖直光流分量)
  - 第3通道: strain或magnitude
    - strain: 光流应变 (du/dx + dv/dy)
    - magnitude: 光流幅值 (√(u² + v²))
- **提取方法**: 使用TV-L1或Farneback密集光流算法计算onset到apex帧的光流

## 使用方法

### 1. 基本用法

```python
from datasets import create_loso_dataloaders, get_all_subjects

# 获取所有被试
all_subjects = get_all_subjects('composite')
print(f"总被试数: {len(all_subjects)}")

# 选择一个被试作为测试集 (LOSO)
test_subjects = [all_subjects[0]]

# 创建数据加载器
train_loader, test_loader = create_loso_dataloaders(
    dataset_group='composite',  # 'composite' 或 'casme3'
    test_subjects=test_subjects,
    batch_size=32,
    num_workers=4
)

# 训练循环
for features, labels in train_loader:
    # features['face_features']: (batch_size, 2, 256, 64, 64)
    # features['optical_flow']: (batch_size, 3, H, W)
    # labels: (batch_size,) 值为0/1/2
    pass
```

### 2. LOSO交叉验证

```python
from datasets import create_loso_dataloaders, get_all_subjects

# 获取所有被试
all_subjects = get_all_subjects('composite')

# LOSO: 每个被试轮流作为测试集
results = []
for test_subject in all_subjects:
    train_loader, test_loader = create_loso_dataloaders(
        dataset_group='composite',
        test_subjects=[test_subject],
        batch_size=32,
        num_workers=4
    )
    
    # 训练和测试
    model = YourModel()
    accuracy = train_and_test(model, train_loader, test_loader)
    results.append(accuracy)

# 计算平均性能
print(f"平均准确率: {np.mean(results):.2f}%")
```

### 3. 直接使用Dataset类

```python
from datasets import LOSOMicroExpressionDataset

# 创建数据集
train_dataset = LOSOMicroExpressionDataset(
    dataset_group='composite',
    test_subjects=['sub01'],
    mode='train'
)

test_dataset = LOSOMicroExpressionDataset(
    dataset_group='composite',
    test_subjects=['sub01'],
    mode='test'
)

# 访问单个样本
features, label = train_dataset[0]
print(f"人脸特征: {features['face_features'].shape}")
print(f"光流特征: {features['optical_flow'].shape}")
print(f"标签: {label}")

# 获取样本元信息
info = train_dataset.get_sample_info(0)
print(f"样本ID: {info['id']}")
print(f"数据集: {info['dataset']}")
print(f"被试: {info['subject']}")
print(f"情绪: {info['emotion']}")
```

## 标签说明

本数据加载器使用**3分类**标签：

| 标签值 | 情绪类别 | 包含的原始情绪 |
|-------|---------|--------------|
| 0 | Positive/Happiness | happiness, happy, positive |
| 1 | Negative/Others | disgust, repression, fear, sadness, anger, contempt, negative |
| 2 | Surprise | surprise |

## 数据集统计

### Composite组 (CASME2 + SMIC_HS + SAMM)
- **CASME2**: 154个样本，25个被试
- **SMIC_HS**: 164个样本，16个被试
- **SAMM**: 131个样本，28个被试
- **总计**: 449个样本，69个被试

### CASME3组
- 670个样本，87个被试

## 文件结构

```
datasets/
├── __init__.py              # 导出接口
├── loso_dataset.py          # LOSO数据集实现
├── test_dataloader.py       # 测试脚本和使用示例
└── README.md               # 本文档
```

## 依赖项

```
torch
pandas
numpy
pathlib
```

## 测试

运行测试脚本验证数据加载器并查看使用示例：

```bash
python datasets/test_dataloader.py
```

这个脚本包含4个示例：
1. Composite数据集测试
2. CASME3数据集测试
3. DataLoader批量加载示例
4. LOSO交叉验证示例

## 注意事项

1. **数据预处理**: 使用数据加载器前，请确保已完成数据预处理：
   ```bash
   # CASME2
   python scripts/preprocess_dataset.py --dataset casme2 --stage all
   
   # SMIC_HS
   python scripts/preprocess_dataset.py --dataset smic_hs --stage all
   
   # SAMM
   python scripts/preprocess_dataset.py --dataset samm --stage all
   
   # CASME3
   python scripts/preprocess_dataset.py --dataset casme3 --stage all
   ```

2. **被试ID格式**: 不同数据集的被试ID格式不同：
   - CASME2: 'sub01', 'sub02', ...
   - SMIC_HS: 's1', 's2', 's3', ...
   - SAMM: '006', '007', '009', ...
   - CASME3: 'spNO.1', 'spNO.10', 'spNO.11', ...

3. **内存占用**: 光流特征较大 (3×256×256的浮点数组)，建议：
   - 使用合适的batch_size
   - 设置num_workers加速数据加载
   - 使用pin_memory加速GPU传输

## API文档

### `LOSOMicroExpressionDataset`

微表情数据集类，支持LOSO划分。

**参数**:
- `dataset_group` (str): 数据集组名 ('composite' 或 'casme3')
- `test_subjects` (List[str]): 测试被试ID列表
- `processed_root` (str): 预处理数据根目录，默认'data/processed'
- `mode` (str): 'train' 或 'test'
- `transform` (callable, optional): 数据变换函数

**方法**:
- `__len__()`: 返回数据集大小
- `__getitem__(idx)`: 获取第idx个样本，返回(features, label)
- `get_sample_info(idx)`: 获取第idx个样本的元信息

### `create_loso_dataloaders`

创建LOSO训练和测试数据加载器的便捷函数。

**参数**:
- `dataset_group` (str): 数据集组 ('composite' 或 'casme3')
- `test_subjects` (List[str]): 测试被试列表
- `processed_root` (str): 预处理数据根目录
- `batch_size` (int): 批次大小
- `num_workers` (int): 数据加载线程数
- `transform` (callable, optional): 数据变换

**返回**:
- `train_loader`: 训练集DataLoader
- `test_loader`: 测试集DataLoader

### `get_all_subjects`

获取数据集组中所有被试ID。

**参数**:
- `dataset_group` (str): 'composite' 或 'casme3'
- `processed_root` (str): 预处理数据根目录

**返回**:
- `List[str]`: 所有被试ID的列表
