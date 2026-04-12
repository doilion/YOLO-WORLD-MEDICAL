# Copyright (c) Tencent Inc. All rights reserved.
"""STEGO-inspired correspondence distillation loss.

Distills inter-class semantic structure from a teacher embedding space
(BioMistral) into the student projection space (MLP output), using
the feature correspondence formulation from STEGO (Hamilton et al.,
ICLR 2022).

Core idea: preserve the teacher's pairwise class similarity structure
in the projected space, with 0-clamp to avoid pushing weakly-related
classes into anti-alignment.

IMPORTANT: Computes S matrix from raw embeddings + projection in
original class order, avoiding batch text ordering issues from
RandomLoadText.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import print_log
from mmyolo.registry import MODELS


@MODELS.register_module()
class CorrespondenceDistillationLoss(nn.Module):
    """STEGO-inspired class-level correspondence distillation.

    Computes student similarity S using the projection module directly
    on raw teacher embeddings (in fixed original order), avoiding
    ordering mismatches from RandomLoadText's per-sample shuffling.

    NOTE on 31 vs 20 classes: This loss intentionally operates on ALL
    classes (31 = 20 base + 11 novel) from the teacher embeddings.
    This is by design — preserving the full inter-class structure
    (including novel classes) helps the MLP maintain BioMistral's
    medical semantic space, which benefits zero-shot novel detection.
    The detection loss only trains on 20 base classes, but the
    correspondence regularizer covers the complete class topology.

    Args:
        teacher_embeddings_path (str): Path to teacher .npy
            embeddings [C, D]. Used to compute F matrix and S.
            Contains ALL classes (base + novel).
        negative_pressure (float): Bias b subtracted from F.
        loss_weight (float): Scalar multiplier.
        reference_embeddings_path (str, optional): Path to
            reference .npy embeddings [C, D_ref] for online
            alignment regularization (e.g. BiomedCLIP 512d).
            Prevents MLP from drifting away from the aligned
            space during training. Default None (no anchor).
        align_weight (float): Weight for alignment loss term
            relative to STEGO loss. Only used when
            reference_embeddings_path is set. Default 0.1.
    """

    def __init__(self,
                 teacher_embeddings_path: str,
                 negative_pressure: float = 0.6,
                 loss_weight: float = 1.0,
                 reference_embeddings_path: str = None,
                 align_weight: float = 0.1):
        super().__init__()
        self.loss_weight = loss_weight
        self.negative_pressure = negative_pressure

        # Load teacher embeddings (all classes: base + novel)
        raw = np.load(teacher_embeddings_path).astype(np.float32)
        if raw.ndim == 3:
            raw = raw[:, 0, :]

        # Store raw (unnormalized) embeddings for projection
        self.register_buffer(
            'raw_embeddings', torch.from_numpy(raw.copy()))

        # L2 normalize for F matrix computation
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        raw_normed = raw / norms
        F_matrix = raw_normed @ raw_normed.T  # [C, C]
        self.register_buffer(
            'F_matrix', torch.from_numpy(F_matrix))
        self.num_classes = F_matrix.shape[0]

        # Online alignment anchor (e.g. BiomedCLIP 512d)
        self.align_weight = align_weight
        if reference_embeddings_path is not None:
            ref = np.load(
                reference_embeddings_path).astype(np.float32)
            ref_t = torch.from_numpy(ref)
            ref_t = F.normalize(ref_t, p=2, dim=-1)
            self.register_buffer('reference_feats', ref_t)
            print_log(
                f'[CorrespondenceDistillationLoss] '
                f'Online alignment anchor loaded: '
                f'{ref.shape}, align_weight={align_weight}',
                logger='current')
        else:
            self.reference_feats = None

        # Will be set by YOLOWorldDetector._link_corr_loss_projection()
        object.__setattr__(self, '_projection_ref', None)

        print_log(
            f'[CorrespondenceDistillationLoss] '
            f'Loaded {self.num_classes} classes '
            f'(all base+novel), '
            f'b={negative_pressure}, '
            f'weight={loss_weight}',
            logger='current')

    def set_projection(self, projection_module: nn.Module):
        """Set reference to the backbone's projection MLP.

        Stored as a plain attribute (not nn.Module attribute) to
        avoid duplicate parameter registration in optimizer groups.
        """
        object.__setattr__(self, '_projection_ref', projection_module)

    def forward(self, text_feats: torch.Tensor) -> torch.Tensor:
        """Compute correspondence distillation loss.

        Uses projection module to compute S from ALL raw embeddings
        in original class order (base + novel, 31 classes).

        Args:
            text_feats: [B, C, D] — unused, kept for API compat.

        Returns:
            Scalar loss value.

        Raises:
            RuntimeError: If projection reference was not linked.
        """
        projection = getattr(self, '_projection_ref', None)
        if projection is None:
            raise RuntimeError(
                'CorrespondenceDistillationLoss: _projection_ref is '
                'not set. YOLOWorldDetector._link_corr_loss_projection()'
                ' must be called after model construction. '
                'Do NOT silently fall back to text_feats[0] — that '
                'path has batch ordering bugs.')

        # Compute S from ALL classes in original fixed order
        # This covers 31 classes (20 base + 11 novel)
        # Temporarily disable dropout for stable correspondence
        # but keep gradients flowing to projection parameters
        was_training = projection.training
        projection.eval()
        try:
            projected = projection(self.raw_embeddings)
        finally:
            projection.train(was_training)
        feats = F.normalize(projected, dim=-1, eps=1e-6)

        # Student similarity: S_ij = cos(feat_i, feat_j)
        S = torch.mm(feats, feats.t())  # [31, 31]

        # STEGO loss: L = -mean(clamp(S_ij, 0, 0.8) * (F_ij - b))
        mask = ~torch.eye(
            self.num_classes, dtype=torch.bool, device=feats.device)
        F_off = self.F_matrix[mask]
        S_off = S[mask]

        loss = -(torch.clamp(S_off, min=0.0, max=0.8)
                 * (F_off - self.negative_pressure)).mean()

        # Online alignment: prevent MLP from drifting away
        # from the reference space during training
        if self.reference_feats is not None:
            cos = F.cosine_similarity(
                feats, self.reference_feats, dim=-1)
            loss_align = (1 - cos).mean()
            loss = loss + self.align_weight * loss_align

        return self.loss_weight * loss
