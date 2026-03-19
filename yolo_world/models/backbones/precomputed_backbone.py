# Copyright (c) Tencent Inc. All rights reserved.
import logging
import torch
from torch import Tensor
from typing import List, Optional, Dict
from mmengine.logging import print_log
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig


@MODELS.register_module()
class PrecomputedLanguageBackbone(BaseModule):
    """预计算文本特征的Language Backbone

    该backbone直接加载预先计算好的文本特征，避免训练时重复计算，
    可以显著减少显存占用（2-4GB）并加速训练（20-30%）。

    Args:
        text_embed_path (str): 预计算文本特征文件路径
        test_embed_path (str, optional): 测试时使用的文本特征路径
        default_class_index (int): 默认类别索引，默认为0
        class_name_mapping (dict, optional): 类别名称映射表，用于将测试时的类别名映射到预计算特征的键
            例如: {"respiratory tract-Negative samples": "normal"}
        init_cfg (dict, optional): 初始化配置
    """

    def __init__(self,
                 text_embed_path: str,
                 test_embed_path: Optional[str] = None,
                 default_class_index: int = 0,
                 class_name_mapping: Optional[Dict[str, str]] = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)

        self.default_class_index = default_class_index

        # 设置类别名称映射（用于处理Negative samples等子数据集特有类别）
        self.class_name_mapping = class_name_mapping or {}
        
        # 加载预计算的文本特征
        print_log(
            f'Loading precomputed text features from: '
            f'{text_embed_path}',
            logger='current')
        self.text_embed = torch.load(text_embed_path, map_location='cpu')
        
        # 如果没有指定测试特征，使用训练特征
        if test_embed_path is None:
            self.test_embed = self.text_embed
        else:
            print_log(
                f'Loading test text features from: '
                f'{test_embed_path}',
                logger='current')
            self.test_embed = torch.load(test_embed_path, map_location='cpu')
        
        # 注册一个buffer用于设备同步
        self.register_buffer("dummy", torch.zeros(1))
        
        # 验证特征格式
        self._validate_features()
        
    def _validate_features(self):
        """验证加载的特征格式是否正确"""
        if not isinstance(self.text_embed, dict):
            raise ValueError("text_embed must be a dictionary")
        
        # 检查是否有特征
        if len(self.text_embed) == 0:
            raise ValueError("text_embed is empty")
        
        # 检查特征维度一致性
        embed_dims = None
        for class_name, features in self.text_embed.items():
            if not isinstance(features, torch.Tensor):
                raise ValueError(f"Feature for class '{class_name}' is not a tensor")
            
            if features.dim() != 1:
                raise ValueError(f"Feature for class '{class_name}' should be 1-dimensional")
            
            if embed_dims is None:
                embed_dims = features.shape[0]
            elif features.shape[0] != embed_dims:
                raise ValueError(f"Feature dimension mismatch for class '{class_name}'")
        
        print_log(
            f'Loaded {len(self.text_embed)} classes '
            f'with embedding dimension {embed_dims}',
            logger='current')
    
    def forward(self, text: List[List[str]]) -> Tensor:
        """前向传播，返回预计算的文本特征
        
        Args:
            text: 嵌套的文本列表，格式为 [[class1, class2, ...], [class1, class2, ...]]
                  其中外层列表是batch，内层列表是类别名称
        
        Returns:
            Tensor: 形状为 (batch_size, num_classes, embed_dim) 的文本特征
        """
        if self.training:
            return self._forward_train(text)
        else:
            return self._forward_test(text)
    
    def _forward_train(self, text: List[List[str]]) -> Tensor:
        """训练时的前向传播"""
        return self._extract_features(text, self.text_embed)
    
    def _forward_test(self, text: List[List[str]]) -> Tensor:
        """测试时的前向传播"""
        # 不使用缓存，避免batch_size不一致的问题
        # 预计算特征的查找已经很快，不需要额外缓存
        return self._extract_features(text, self.test_embed)
    
    def _extract_features(self, text: List[List[str]], embed_dict: dict) -> Tensor:
        """从预计算特征中提取对应的文本特征
        
        Args:
            text: 文本列表
            embed_dict: 预计算特征字典
        
        Returns:
            Tensor: 提取的文本特征
        """
        batch_size = len(text)
        num_classes = len(text[0]) if batch_size > 0 else 0
        
        # 验证批次中所有样本的类别数相同
        for i, sample_text in enumerate(text):
            if len(sample_text) != num_classes:
                raise ValueError(f"Number of classes mismatch in batch at index {i}")
        
        # 收集所有文本特征
        text_features = []
        for sample_text in text:
            sample_features = []
            for class_name in sample_text:
                # 处理类别名称格式
                if isinstance(class_name, list) and len(class_name) > 0:
                    class_name = class_name[0]

                # 去除可能的路径前缀（例如 "class_name/0" -> "class_name"）
                if isinstance(class_name, str) and "/" in class_name:
                    class_name = class_name.split("/")[0]

                # 应用类别名称映射（如果配置了）
                if class_name in self.class_name_mapping:
                    original_name = class_name
                    class_name = self.class_name_mapping[class_name]
                    # 仅在第一次看到时打印，避免刷屏
                    if not hasattr(self, '_mapping_logged'):
                        self._mapping_logged = set()
                    if original_name not in self._mapping_logged:
                        logging.getLogger(__name__).debug(
                            "Mapped '%s' → '%s'",
                            original_name, class_name)
                        self._mapping_logged.add(original_name)

                # 获取预计算特征
                if class_name in embed_dict:
                    features = embed_dict[class_name]
                else:
                    # 尝试模糊匹配（处理可能的截断问题）
                    found = False
                    for key in embed_dict.keys():
                        # 检查是否是子串匹配（处理截断）
                        if class_name in key or key in class_name:
                            features = embed_dict[key]
                            found = True
                            break
                        # 检查类名部分是否匹配
                        class_prefix = class_name.split(':')[0] if ':' in class_name else ''
                        key_prefix = key.split(':')[0] if ':' in key else ''
                        if class_prefix and class_prefix == key_prefix:
                            features = embed_dict[key]
                            found = True
                            logging.getLogger(__name__).warning(
                                "Using fuzzy match for '%s'"
                                " - input text may be truncated",
                                class_prefix)
                            break
                    
                    if not found:
                        # 如果还是找不到，使用默认特征或报错
                        display_name = class_name if len(class_name) <= 80 else class_name[:77] + '...'
                        logging.getLogger(__name__).warning(
                            "Class '%s' not found in precomputed"
                            " features (input length: %d chars)",
                            display_name, len(class_name))
                        
                        # 尝试使用默认类别的特征
                        default_classes = list(embed_dict.keys())
                        if len(default_classes) > self.default_class_index:
                            features = embed_dict[default_classes[self.default_class_index]]
                            default_display = default_classes[self.default_class_index]
                            if len(default_display) > 80:
                                default_display = default_display[:77] + '...'
                            logging.getLogger(__name__).warning(
                                "Using features from class"
                                " '%s' as default",
                                default_display)
                        else:
                            raise ValueError(f"Class '{class_name}' not found and no default available")
                
                sample_features.append(features)
            
            # 堆叠该样本的所有类别特征
            sample_features = torch.stack(sample_features, dim=0)
            text_features.append(sample_features)
        
        # 堆叠所有样本的特征
        text_features = torch.stack(text_features, dim=0)
        
        # 确保特征在正确的设备上并且不需要梯度
        text_features = text_features.to(self.dummy.device).detach()
        
        # 确保是float类型
        text_features = text_features.float()
        
        return text_features
    
    def train(self, mode: bool = True):
        """设置训练模式
        
        由于这是预计算的特征，实际上不需要训练，
        但保留这个方法以兼容框架要求。
        """
        super().train(mode)
        return self