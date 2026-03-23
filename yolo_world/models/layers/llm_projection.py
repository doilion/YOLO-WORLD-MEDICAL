# Copyright (c) Tencent Inc. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmyolo.registry import MODELS


@MODELS.register_module()
class LLMProjectionMLP(BaseModule):
    """MLP projection from LLM embedding space to YOLO-World text space.

    Projects high-dimensional LLM embeddings (e.g. BioMistral 4096d)
    to the YOLO-World text feature dimension (512d).

    Architecture: LayerNorm -> Linear -> GELU -> Dropout -> Linear

    Args:
        input_dim (int): LLM hidden size. Default 4096.
        hidden_dim (int): Intermediate dimension. Default 2048.
        output_dim (int): Output dimension (must match text_channels).
            Default 512.
        dropout (float): Dropout rate. Default 0.1.
        normalize (bool): L2 normalize output. Default True.
    """

    def __init__(self,
                 input_dim=4096,
                 hidden_dim=2048,
                 output_dim=512,
                 dropout=0.1,
                 normalize=True):
        super().__init__()
        self.normalize = normalize

        self.layer_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        """Project LLM embeddings to YOLO-World space.

        Args:
            x: Tensor of shape [..., input_dim]

        Returns:
            Tensor of shape [..., output_dim]
        """
        x = self.layer_norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        if self.normalize:
            x = F.normalize(x, p=2, dim=-1, eps=1e-6)
        return x
