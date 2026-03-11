# Copyright (c) Tencent Inc. All rights reserved.
# YOLO Multi-Modal Backbone (Vision Language)
# Vision: YOLOv8 CSPDarknet
# Language: CLIP Text Encoder (12-layer transformer)
from .mm_backbone import (
    MultiModalYOLOBackbone,
    HuggingVisionBackbone,
    HuggingCLIPLanguageBackbone,
    ImageConditionedCLIPLanguageBackbone,
    PseudoLanguageBackbone,
    PEFTCLIPLanguageBackbone,
    LLaMALanguageBackbone,
    QwenLanguageBackbone,
    DistilBERTLanguageBackbone,
    DialoGPTLanguageBackbone,
    Llama32_1BLanguageBackbone,
    Llama32_3BLanguageBackbone,
    ConchLanguageBackbone,
    ImageConditionedConchLanguageBackbone,
    BiomedCLIPLanguageBackbone,
    HierarchicalBiomedCLIPLanguageBackbone,
    HierarchicalCLIPLanguageBackbone,
    HierarchicalCLIPAdapterLanguageBackbone,
)

from .precomputed_backbone import PrecomputedLanguageBackbone

from .llm_text_backbone import PrecomputedLLMBackbone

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
    'ImageConditionedCLIPLanguageBackbone',
    'PseudoLanguageBackbone',
    'PrecomputedLanguageBackbone',
    'PEFTCLIPLanguageBackbone',
    'LLaMALanguageBackbone',
    'QwenLanguageBackbone',
    'DistilBERTLanguageBackbone',
    'DialoGPTLanguageBackbone',
    'Llama32_1BLanguageBackbone',
    'Llama32_3BLanguageBackbone',
    'ConchLanguageBackbone',
    'ImageConditionedConchLanguageBackbone',
    'BiomedCLIPLanguageBackbone',
    'HierarchicalBiomedCLIPLanguageBackbone',
    'HierarchicalCLIPLanguageBackbone',
    'HierarchicalCLIPAdapterLanguageBackbone',
    'EnhancedMedicalCLIPAdapter',
    'MedicalTermAdapter',
    'OrganSpecificAdapter',
    'create_medical_adapter_config',
    'create_organ_adapter_config',
    'PrecomputedLLMBackbone',
]