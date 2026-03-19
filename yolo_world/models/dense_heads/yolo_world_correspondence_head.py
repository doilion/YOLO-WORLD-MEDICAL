# Copyright (c) Tencent Inc. All rights reserved.
"""YOLO-World Head with STEGO correspondence distillation.

Adds correspondence regularization loss during training to
preserve inter-class semantic structure from the teacher
embedding space (e.g. BioMistral).
"""
from typing import List, Optional, Tuple, Union

import torch
from torch import Tensor
from mmengine.logging import print_log
from mmyolo.registry import MODELS
from mmdet.structures import SampleList

from .yolo_world_head import YOLOWorldHead


@MODELS.register_module()
class YOLOWorldCorrespondenceHead(YOLOWorldHead):
    """YOLO-World Head with correspondence distillation loss.

    Inherits YOLOWorldHead, adds CorrespondenceDistillationLoss
    on text features during training.

    Args:
        correspondence_loss (dict, optional): Config for
            CorrespondenceDistillationLoss. Default None.
        *args, **kwargs: Passed to YOLOWorldHead.
    """

    def __init__(self,
                 *args,
                 correspondence_loss: Optional[dict] = None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        if correspondence_loss is not None:
            self.corr_loss = MODELS.build(correspondence_loss)
            print_log(
                '[YOLOWorldCorrespondenceHead] '
                'Correspondence loss enabled',
                logger='current')
        else:
            self.corr_loss = None

    def loss(self, img_feats: Tuple[Tensor],
             txt_feats: Tensor,
             batch_data_samples: Union[list, dict]) -> dict:
        """Compute detection loss + correspondence loss.

        Args:
            img_feats: Image feature tuple from neck.
            txt_feats: [B, C, D] text features.
            batch_data_samples: Batch data samples.

        Returns:
            Dict of all loss terms.
        """
        losses = super().loss(
            img_feats, txt_feats, batch_data_samples)

        if self.corr_loss is not None and self.training:
            loss_corr = self.corr_loss(txt_feats)
            losses['loss_corr'] = loss_corr

        return losses
