# LOSO训练代码使用指南

## 📁 文件结构

```
micro-expression/
├── configs/
│   └── train_loso.yaml          # 训练配置文件
├── trainers/
│   └── trainer.py               # 训练器类
├── utils/
│   ├── metrics.py               # 评估指标
│   └── training_utils.py        # 训练工具函数
├── train_loso.py                # LOSO训练主脚本
└── scripts/
    └── run_loso_train.sh        # 训练启动脚本
```

## 🚀 快速开始

### 1. 单GPU训练

```bash
python train_loso.py --config configs/train_loso.yaml --dataset composite --no-ddp
```

### 2. 多GPU DDP训练（推荐）

```bash
# 使用所有可用GPU
python train_loso.py --config configs/train_loso.yaml --dataset composite

# 指定使用4个GPU
python train_loso.py --config configs/train_loso.yaml --dataset composite --gpus 4

# 或使用脚本
bash scripts/run_loso_train.sh
```

### 3. 训练CASME3数据集

```bash
python train_loso.py --config configs/train_loso.yaml --dataset casme3 --gpus 4
```

## ⚙️ 配置说明

### 核心配置 (`configs/train_loso.yaml`)

```yaml
# 数据配置
data:
  dataset_group: 'composite'  # 或 'casme3'
  batch_size: 16
  num_workers: 4

# 模型配置
model:
  num_classes: 3
  face_hidden_dim: 256
  of_channels: [32, 64, 128, 256]

# 训练配置
training:
  batch_size: 16
  epochs: 100
  lr: 1e-3                    # 初始学习率
  weight_decay: 1e-4
  warmup_epochs: 5            # 预热轮数
  min_lr: 1e-6                # 最小学习率
  aux_loss_weight: 0.4        # 辅助损失权重
  early_stopping_patience: 15 # 早停耐心值
  grad_clip: 1.0              # 梯度裁剪
```

## 📊 训练流程

### LOSO训练过程

```
对于每个被试 subject_i:
  1. 创建数据集：
     - 训练集：除了 subject_i 之外的所有样本
     - 验证集：subject_i 的所有样本
  
  2. 训练模型：
     - 线性预热（5 epochs）
     - 余弦退火学习率
     - 早停机制（patience=15）
     - 保存最佳模型（基于验证集F1）
  
  3. 记录结果：
     - 最佳epoch的验证指标
     - 混淆矩阵
     - 每个类别的F1
  
最终汇总：
  - 计算所有被试的平均F1 ± std
  - 保存详细结果到JSON
```

### 学习率调度策略

```python
# 线性预热阶段（0 -> warmup_epochs）
lr = base_lr * (current_epoch / warmup_epochs)

# 余弦退火阶段（warmup_epochs -> total_epochs）
lr = min_lr + (base_lr - min_lr) * 0.5 * (1 + cos(π * progress))
```

## 📈 输出说明

### 1. TensorBoard日志

```bash
tensorboard --logdir runs
```

可视化内容：
- 训练/验证损失曲线
- F1/Accuracy曲线
- 学习率变化
- 每个被试独立的日志

### 2. 模型checkpoint

```
checkpoints/
├── composite/
│   ├── subject_001/
│   │   └── best_model.pth
│   ├── subject_002/
│   │   └── best_model.pth
│   └── ...
└── casme3/
    └── ...
```

每个checkpoint包含：
```python
{
    'epoch': 最佳epoch,
    'model_state_dict': 模型权重,
    'optimizer_state_dict': 优化器状态,
    'scheduler_state_dict': 调度器状态,
    'best_f1': 最佳F1分数,
    'metrics': {
        'accuracy': ...,
        'precision': ...,
        'recall': ...,
        'f1': ...,
        'confusion_matrix': ...
    }
}
```

### 3. 最终结果JSON

```json
{
  "dataset": "composite",
  "num_subjects": 69,
  "overall_metrics": {
    "accuracy": {"mean": 0.7234, "std": 0.0856},
    "precision": {"mean": 0.7156, "std": 0.0912},
    "recall": {"mean": 0.7089, "std": 0.0934},
    "f1": {"mean": 0.7098, "std": 0.0923}
  },
  "per_class_f1": {
    "Positive": {"mean": 0.7523, "std": 0.1012},
    "Negative": {"mean": 0.6834, "std": 0.1145},
    "Surprise": {"mean": 0.6937, "std": 0.1234}
  },
  "per_subject_results": [...]
}
```

## 🔧 调参建议

### 针对500样本的优化

```yaml
# 推荐配置
training:
  batch_size: 8-16           # 较小batch，适合小样本
  lr: 5e-4 到 1e-3          # 适中学习率
  weight_decay: 1e-4        # 适度正则化
  epochs: 80-100            # 足够的训练轮数
  warmup_epochs: 5          # 稳定初始训练
  
model:
  face_hidden_dim: 256      # 控制参数量
  of_channels: [32,64,128,256]  # 轻量级
  classifier_dropout: 0.5   # 较高dropout防过拟合
```

### 超参数搜索空间

```python
# 学习率
lr: [1e-4, 5e-4, 1e-3, 2e-3]

# 权重衰减
weight_decay: [1e-5, 5e-5, 1e-4, 5e-4]

# Dropout
face_dropout: [0.1, 0.2, 0.3]
of_dropout: [0.1, 0.15, 0.2]
classifier_dropout: [0.4, 0.5, 0.6]

# Batch size
batch_size: [8, 16, 32]
```

## 📊 监控训练

### 正常训练的标志

✅ 训练损失稳定下降  
✅ 验证F1在20-30 epoch后开始上升  
✅ 学习率按预期调度  
✅ 没有频繁触发早停  

### 过拟合的标志

⚠️ 训练损失很低，验证损失很高  
⚠️ 训练F1 >> 验证F1  
⚠️ 验证指标震荡剧烈  

**解决方案**：
- 增加dropout
- 增加weight_decay
- 减少模型复杂度
- 使用数据增强

### 欠拟合的标志

⚠️ 训练损失和验证损失都很高  
⚠️ F1分数长期不提升  

**解决方案**：
- 提高学习率
- 减少正则化
- 增加模型容量
- 训练更多epoch

## 💡 使用技巧

### 1. 快速验证代码

```bash
# 只训练一个被试（修改代码临时测试）
# 在train_loso.py中临时修改：
# all_subjects = all_subjects[:1]  # 只用第一个被试测试
```

### 2. 恢复训练

如果训练中断，可以手动加载checkpoint继续训练：

```python
# 在trainer.py的train_one_subject函数中
if os.path.exists(checkpoint_path):
    trainer.load_checkpoint(checkpoint_path)
```

### 3. 并行训练多个配置

```bash
# 不同配置并行训练
python train_loso.py --config configs/config1.yaml &
python train_loso.py --config configs/config2.yaml &
```

## 🐛 常见问题

### Q: CUDA Out of Memory

A: 减少batch_size或num_workers：
```yaml
training:
  batch_size: 8  # 从16改为8
data:
  num_workers: 2  # 从4改为2
```

### Q: DDP卡住不动

A: 检查端口占用，或禁用DDP：
```bash
python train_loso.py --no-ddp
```

### Q: 训练太慢

A: 
1. 增加num_workers
2. 设置pin_memory=true
3. 使用更少的被试测试

### Q: F1分数很低

A: 
1. 检查数据加载是否正确
2. 检查标签分布是否平衡
3. 调整学习率和正则化参数
4. 增加训练轮数

## 📞 结果解读

### 期望的性能范围

基于微表情识别文献：

- **Composite数据集**：
  - F1: 0.60-0.75
  - Accuracy: 0.65-0.80

- **CASME3数据集**：
  - F1: 0.55-0.70
  - Accuracy: 0.60-0.75

### 显著性检验

如果需要对比不同方法，可以使用配对t检验：

```python
from scipy.stats import ttest_rel

# 两种方法的per-subject F1分数
method1_f1 = [...]
method2_f1 = [...]

t_stat, p_value = ttest_rel(method1_f1, method2_f1)
print(f"p-value: {p_value}")  # p < 0.05为显著
```

---

## ✅ 检查清单

训练前：
- [ ] 数据预处理完成
- [ ] 配置文件设置正确
- [ ] GPU可用且驱动正常
- [ ] 磁盘空间充足（保存checkpoint）

训练中：
- [ ] TensorBoard正常显示
- [ ] 损失曲线下降
- [ ] 没有异常警告

训练后：
- [ ] 检查结果JSON
- [ ] 查看每个被试的F1分布
- [ ] 分析混淆矩阵
- [ ] 保存最佳配置

---

**祝训练顺利！🎉**
