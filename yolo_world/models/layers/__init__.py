# Copyright (c) Tencent Inc. All rights reserved.
# Basic brick modules for PAFPN based on CSPLayers

from .yolo_bricks import (
    CSPLayerWithTwoConv,
    MaxSigmoidAttnBlock,
    MaxSigmoidCSPLayerWithTwoConv,
    ImagePoolingAttentionModule,
    RepConvMaxSigmoidCSPLayerWithTwoConv,
    RepMaxSigmoidCSPLayerWithTwoConv
    )

from .image_conditioned_adapter import (
    ImageConditionedTextAdapter,
    MultiScaleImageConditionedAdapter
)

from .savpe_encoder import SAVPEEncoder

from .sparsemax_aggregator import (
    SparsemaxTextAggregation,
    Entmax15TextAggregation,
    SoftmaxTextAggregation
)

from .llm_projection import LLMProjectionMLP

from .iterative_fusion import (
    IterativeCrossModalFusion,
    ICMFWithSeverity
)

__all__ = ['CSPLayerWithTwoConv',
           'MaxSigmoidAttnBlock',
           'MaxSigmoidCSPLayerWithTwoConv',
           'RepConvMaxSigmoidCSPLayerWithTwoConv',
           'RepMaxSigmoidCSPLayerWithTwoConv',
           'ImagePoolingAttentionModule',
           'ImageConditionedTextAdapter',
           'MultiScaleImageConditionedAdapter',
           'SAVPEEncoder',
           'SparsemaxTextAggregation',
           'Entmax15TextAggregation',
           'SoftmaxTextAggregation',
           'LLMProjectionMLP',
           'IterativeCrossModalFusion',
           'ICMFWithSeverity']
