# Copyright (c) Tencent Inc. All rights reserved.
from .dynamic_loss import CoVMSELoss
from .medical_losses import (
    MedicalFocalLoss, MedicalHierarchicalLoss, MedicalBalancedSampler
)
from .long_tail_losses import (
    ClassBalancedFocalLoss, EqualizationLoss, MedicalLongTailLoss
)
from .ranking_loss import (
    MedicalRankingLoss, MedicalOrdinalRankingLoss
)
from .correspondence_loss import CorrespondenceDistillationLoss

__all__ = [
    'CoVMSELoss',
    'MedicalFocalLoss',
    'MedicalHierarchicalLoss',
    'MedicalBalancedSampler',
    'ClassBalancedFocalLoss',
    'EqualizationLoss',
    'MedicalLongTailLoss',
    'MedicalRankingLoss',
    'MedicalOrdinalRankingLoss',
    'CorrespondenceDistillationLoss',
]
