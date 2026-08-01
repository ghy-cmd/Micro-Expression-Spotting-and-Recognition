# 超参数搜索使用指南

## 快速开始

### 1. 安装依赖

```bash
pip install optuna
```

### 2. 运行搜索

```bash
# 快速测试（3个trial）
python hyperparameter_search.py --n-trials 3

# 完整搜索（50个trial，推荐）
python hyperparameter_search.py --n-trials 50

# 指定数据集
python hyperparameter_search.py --dataset composite --n-trials 50
```

### 3. 使用最佳配置训练

搜索完成后，使用生成的最佳配置文件：

```bash
python train_loso.py --config results/loso/best_config_*.yaml
```

---

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--config` | 配置文件路径 | `configs/train_loso.yaml` |
| `--dataset` | 数据集选择（composite/casme3） | 配置文件中的值 |
| `--n-trials` | 搜索的trial数量 | 50 |

---

## 搜索的超参数

### 训练相关
- **学习率 (lr)**: 1e-5 ~ 1e-3（对数分布）
- **权重衰减 (weight_decay)**: 1e-5 ~ 1e-2
- **预热轮数 (warmup_epochs)**: 2 ~ 8
- **批量大小 (batch_size)**: [8, 16, 32]
- **梯度裁剪 (grad_clip)**: 0.5 ~ 2.0
- **早停耐心 (early_stopping_patience)**: 5 ~ 15

### 模型结构
- **Stage通道数 (stage_channels)**: 
  - `[64, 128, 256, 512]`, `[128, 128, 256, 256]`, `[64, 128, 128, 256]`, `[128, 256, 256, 512]`
- **引导层数 (guidance_layers)**:
  - `[1, 1, 0, 0]`, `[1, 1, 1, 0]`, `[2, 1, 0, 0]`, `[1, 1, 1, 1]`, `[2, 2, 1, 0]`
- **注意力头数 (num_heads)**: [4, 8]

### Dropout
- **Transformer dropout**: 0.0 ~ 0.3
- **CNN dropout**: 0.1 ~ 0.3
- **分类器 dropout**: 0.3 ~ 0.7

---

## 优化目标

**最大化三个数据集（CASME2, SMIC_HS, SAMM）的平均F1分数**

```
目标函数 = (CASME2_F1 + SMIC_HS_F1 + SAMM_F1) / 3
```

---

## 输出文件

搜索完成后，在 `results/loso/` 目录下生成：

1. **`best_config_{timestamp}.yaml`** - 最佳配置文件（可直接用于训练）
2. **`study_results_{timestamp}.json`** - 所有trial的详细结果

---

## 示例输出

```
================================================================================
Hyperparameter Search Results:
================================================================================

Best trial:
  Value (Average F1): 0.6234

Best hyperparameters:
  lr: 0.000234
  weight_decay: 0.00123
  batch_size: 16
  stage_channels: [128, 128, 256, 256]
  guidance_layers: [1, 1, 0, 0]
  num_heads: 4
  transformer_dropout: 0.15
  cnn_dropout: 0.18
  classifier_dropout: 0.45

Best configuration saved to: results/loso/best_config_hyperparam_search_composite_20260205_153000.yaml
```

---

## 注意事项

### 计算资源
- 每个trial需要完整运行LOSO训练，**非常耗时**
- 建议使用GPU加速
- 推荐先运行3-5个trial测试流程

### 中断与恢复
- 可随时使用 `Ctrl+C` 中断搜索
- 已完成的trial结果会保存在JSON文件中
- **注意**：重新运行会开始新的搜索（不支持断点续传）

### 建议配置
- **快速测试**: `--n-trials 3`
- **常规搜索**: `--n-trials 20-50`
- **深度搜索**: `--n-trials 100+`

---

## 自定义超参数空间

如需修改搜索空间，编辑 `hyperparameter_search.py` 中的 `objective` 函数：

```python
# 例如：修改学习率范围
config['training']['lr'] = trial.suggest_float('lr', 1e-6, 5e-3, log=True)

# 例如：添加新的超参数
num_layers = trial.suggest_int('num_layers', 2, 6)
config['model']['num_layers'] = num_layers
```

---

## 故障排除

| 问题 | 解决方案 |
|------|----------|
| CUDA内存不足 | 减小`batch_size`搜索范围 |
| Trial频繁失败 | 检查错误日志，可能是配置不兼容 |
| 搜索速度慢 | 减少`epochs`或增加`early_stopping_patience` |

---

## 高级技巧

### 1. 使用shell脚本批量运行

```bash
# 创建脚本 run_search.sh
#!/bin/bash
for i in {1..3}; do
    echo "Running search iteration $i"
    python hyperparameter_search.py --n-trials 20
done
```

### 2. 后台运行

```bash
nohup python hyperparameter_search.py --n-trials 50 > search.log 2>&1 &
```

### 3. 监控进度

```bash
tail -f search.log
```
