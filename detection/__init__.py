"""
微表情检测模块

基于多尺度时间窗口的长视频微表情检测，支持：
- LOSO交叉验证
- 多尺度特征提取
- 双任务学习（检测+识别）
"""

# 注意：不要在 import detection 时强制依赖 torch/pandas 等重依赖
# 以便在一些只需要工具函数（例如评估脚本）时也能 import。

__all__ = []

__version__ = '0.2.0'

# 可选导入（如果环境里没装 torch/pandas，不要直接炸掉）
try:
    from .loaders import BaseDetectionDataset, SAMMLVDataset, get_all_subjects, create_sammlv_dataloaders
    from .multiscale_detector import MultiScaleTemporalDetector

    __all__.extend([
        'BaseDetectionDataset',
        'SAMMLVDataset',
        'get_all_subjects',
        'create_sammlv_dataloaders',
        'MultiScaleTemporalDetector',
    ])
except Exception:
    # 在纯评估/文档/轻量环境下允许 import detection
    pass
