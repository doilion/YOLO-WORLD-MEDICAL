# Copyright (c) Tencent Inc. All rights reserved.
"""STEGO-inspired correspondence distillation loss.

Distills inter-class semantic structure from a teacher embedding space
(BioMistral) into the student projection space (MLP output), using
the feature correspondence formulation from STEGO (Hamilton et al.,
ICLR 2022).

Core idea: preserve the teacher's pairwise class similarity structure
in the projected space, with 0-clamp to avoid pushing weakly-related
classes into anti-alignment.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmyolo.registry import MODELS


@MODELS.register_module()
class CorrespondenceDistillationLoss(nn.Module):
    """STEGO-inspired class-level correspondence distillation.

    Precomputes teacher pairwise cosine similarity matrix F, then
    at each forward pass computes student similarity S and applies:
        L = -mean((F_ij - b) * max(S_ij, 0))

    The negative pressure b pushes weakly-similar teacher pairs
    toward zero student similarity rather than high similarity.

    Args:
        teacher_embeddings_path (str): Path to teacher .npy
            embeddings [C, D]. Used to compute F matrix.
        negative_pressure (float): Bias b subtracted from F.
            Default 0.3.
        loss_weight (float): Scalar multiplier. Default 0.1.
    """

    def __init__(self,
                 teacher_embeddings_path: str,
                 negative_pressure: float = 0.3,
                 loss_weight: float = 0.1):
        super().__init__()
        self.loss_weight = loss_weight
        self.negative_pressure = negative_pressure

        # Load teacher embeddings and precompute F matrix
        raw = np.load(teacher_embeddings_path).astype(np.float32)
        if raw.ndim == 3:
            raw = raw[:, 0, :]
        # L2 normalize teacher embeddings
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        raw = raw / norms
        # F_ij = cosine_sim(teacher_i, teacher_j)
        F_matrix = raw @ raw.T  # [C, C]
        self.register_buffer(
            'F_matrix', torch.from_numpy(F_matrix))
        self.num_classes = F_matrix.shape[0]

        print(f'[CorrespondenceDistillationLoss] '
              f'Loaded {self.num_classes} teacher classes, '
              f'b={negative_pressure}, weight={loss_weight}')

    def forward(self, text_feats: torch.Tensor) -> torch.Tensor:
        """Compute correspondence distillation loss.

        Args:
            text_feats: [B, C, D] student text features
                (should be L2-normalized or will be normalized).

        Returns:
            Scalar loss value.
        """
        # Use first batch item (all batches share same text)
        feats = text_feats[0]  # [C, D]
        feats = F.normalize(feats, dim=-1)

        C = feats.shape[0]
        # Only use the classes we have teacher data for
        C_use = min(C, self.num_classes)
        feats = feats[:C_use]
        F_sub = self.F_matrix[:C_use, :C_use]

        # Student similarity: S_ij = cos(feat_i, feat_j)
        S = torch.mm(feats, feats.t())  # [C_use, C_use]

        # STEGO loss: L = -mean((F_ij - b) * max(S_ij, 0))
        # Exclude diagonal (self-similarity is trivially 1)
        mask = ~torch.eye(
            C_use, dtype=torch.bool, device=feats.device)
        F_off = F_sub[mask]
        S_off = S[mask]

        loss = -((F_off - self.negative_pressure)
                 * torch.clamp(S_off, min=0)).mean()

        return self.loss_weight * loss
