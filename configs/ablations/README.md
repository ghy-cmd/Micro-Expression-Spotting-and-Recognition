# Ablation Configs

本目录下的配置文件全部基于 `configs/best_config_hyperparam_search_composite_20260224_153802.yaml` 复制得到。

原则：
- 除了 `model.ablation` 与必要的 `model.guidance_layers` 外，其它超参数保持不变。
- 这样可以保证消融对比公平。

运行方式示例：

```bash
python train_loso.py --config configs/ablations/ablation_full.yaml
python train_loso.py --config configs/ablations/ablation_no_guidance.yaml

# 单模态消融
python train_loso.py --config configs/ablations/ablation_modality_face_only.yaml
python train_loso.py --config configs/ablations/ablation_modality_of_only.yaml
```
