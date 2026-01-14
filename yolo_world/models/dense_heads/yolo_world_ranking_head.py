# Copyright (c) Tencent Inc. All rights reserved.
"""
带排序损失的 YOLO-World Head

通过继承实现扩展，不修改原有 YOLOWorldHead 代码。
"""
from typing import List, Optional, Tuple, Union

import torch
from torch import Tensor
from mmyolo.registry import MODELS
from mmdet.structures import SampleList

from .yolo_world_head import YOLOWorldHead


@MODELS.register_module()
class YOLOWorldRankingHead(YOLOWorldHead):
    """带医学语义排序损失的 YOLO-World Head

    继承自 YOLOWorldHead，添加医学语义排序损失。
    原有功能完全保留，排序损失为可选附加功能。

    Args:
        ranking_loss (dict, optional): 排序损失配置，默认 None
        class_names (list, optional): 类别名称列表，用于排序损失，默认 None
        *args, **kwargs: 传递给父类的参数
    """

    def __init__(self,
                 *args,
                 ranking_loss: Optional[dict] = None,
                 class_names: Optional[List[str]] = None,
                 **kwargs):
        # 调用父类初始化 (保持原有行为)
        super().__init__(*args, **kwargs)

        # 构建排序损失 (可选)
        if ranking_loss is not None:
            self.ranking_loss = MODELS.build(ranking_loss)
            self.class_names = class_names
            print(f"[YOLOWorldRankingHead] Ranking loss enabled: {ranking_loss['type']}")
            print(f"[YOLOWorldRankingHead] Number of classes for ranking: {len(class_names) if class_names else 0}")
        else:
            self.ranking_loss = None
            self.class_names = None

    def loss(self, img_feats: Tuple[Tensor], txt_feats: Tensor,
             batch_data_samples: Union[list, dict]) -> dict:
        """计算损失 (原有检测损失 + 排序损失)

        Args:
            img_feats: 图像特征元组
            txt_feats: 文本特征 [B, num_classes, embed_dim]
            batch_data_samples: 批量数据样本

        Returns:
            losses: 包含所有损失项的字典
        """
        # 调用父类 loss 方法 (保持原有行为)
        losses = super().loss(img_feats, txt_feats, batch_data_samples)

        # 计算排序损失 (仅在训练时且配置了排序损失)
        if self.ranking_loss is not None and self.training:
            loss_ranking = self.ranking_loss(txt_feats, self.class_names)
            losses['loss_ranking'] = loss_ranking

        return losses
