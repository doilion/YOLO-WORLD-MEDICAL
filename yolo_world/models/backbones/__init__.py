# Copyright (c) Tencent Inc. All rights reserved.
# YOLO Multi-Modal Backbone (Vision Language)
# Vision: YOLOv8 CSPDarknet
# Language: CLIP Text Encoder (12-layer transformer)
from .mm_backbone import (
    MultiModalYOLOBackbone,
    HuggingVisionBackbone,
    HuggingCLIPLanguageBackbone,
    PseudoLanguageBackbone,
    CLIPAdapterLanguageBackbone,
    PEFTCLIPLanguageBackbone,
    LLaMALanguageBackbone
)

from .enhanced_medical_adapter import (
    EnhancedMedicalCLIPAdapter,
    MedicalTermAdapter,
    OrganSpecificAdapter,
    create_medical_adapter_config,
    create_organ_adapter_config
)

__all__ = [
    'MultiModalYOLOBackbone',
    'HuggingVisionBackbone',
    'HuggingCLIPLanguageBackbone',
    'PseudoLanguageBackbone',
    'CLIPAdapterLanguageBackbone',
    'PEFTCLIPLanguageBackbone',
    'LLaMALanguageBackbone',
    'EnhancedMedicalCLIPAdapter',
    'MedicalTermAdapter',
    'OrganSpecificAdapter',
    'create_medical_adapter_config',
    'create_organ_adapter_config'
]