"""
数据集处理器模块
"""

from scripts.processors.base_processor import BaseProcessor
from scripts.processors.casme2_processor import CASME2Processor
from scripts.processors.samm_processor import SAMMProcessor
from scripts.processors.casme3_processor import CASME3Processor
from scripts.processors.smic_hs_processor import SMICHSProcessor

__all__ = ['BaseProcessor', 'CASME2Processor', 'SAMMProcessor', 'CASME3Processor', 'SMICHSProcessor']
