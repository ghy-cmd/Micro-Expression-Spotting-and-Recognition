"""
工具函数模块
"""

import os
import random
import numpy as np
import torch


def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name, log_dir='logs'):
    """创建日志记录器"""
    # TODO: 实现
    pass


def save_config(config, save_path):
    """保存配置文件"""
    # TODO: 实现
    pass


def load_config(config_path):
    """加载配置文件"""
    # TODO: 实现
    pass
