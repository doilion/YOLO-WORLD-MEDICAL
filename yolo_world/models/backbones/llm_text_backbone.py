# Copyright (c) Tencent Inc. All rights reserved.
"""Precomputed LLM text backbones for YOLO-World.

Loads offline-extracted LLM embeddings (e.g. BioMistral-7B) and projects
them through an MLP to match YOLO-World's text feature dimension.
"""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import print_log
from mmengine.model import BaseModule
from mmdet.utils import OptMultiConfig
from mmyolo.registry import MODELS
from typing import List, Optional


@MODELS.register_module()
class PrecomputedLLMBackbone(BaseModule):
    """Precomputed LLM embedding backbone (single-text per class).

    Loads precomputed embeddings from .npy file, maps input text strings
    to embedding indices, and projects through MLP.

    Args:
        embeddings_path (str): Path to .npy file [num_classes, 1, dim].
        class_info_path (str): Path to class_info.json with mappings.
        projection_cfg (dict): Config for LLMProjectionMLP.
        init_cfg (OptMultiConfig): Initialization config.
    """

    def __init__(self,
                 embeddings_path: str,
                 class_info_path: str,
                 projection_cfg: dict,
                 pretrained_projection: Optional[str] = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)

        # Load precomputed embeddings
        raw = np.load(embeddings_path).astype(np.float32)
        # raw shape: [num_classes, 1, dim] or [num_classes, dim]
        if raw.ndim == 3:
            raw = raw[:, 0, :]  # [num_classes, dim]
        self.register_buffer(
            'raw_embeddings',
            torch.from_numpy(raw))  # [C, 4096]
        self.num_total_classes = raw.shape[0]
        self.embed_dim = raw.shape[1]

        # Build text→index mapping from class_info.json
        with open(class_info_path, 'r') as f:
            class_info = json.load(f)

        self.text_to_idx = {}
        self.classname_to_idx = {}
        for cls in class_info['classes']:
            idx = cls['index']
            # Map expanded text (lowercase) → index
            expanded = cls.get('expanded', '').lower().strip()
            if expanded:
                self.text_to_idx[expanded] = idx
            # Map classname → index
            cname = cls.get('classname', '')
            if cname:
                self.classname_to_idx[cname] = idx
                self.classname_to_idx[cname.lower()] = idx

        print_log(
            f'[PrecomputedLLMBackbone] Loaded '
            f'{self.num_total_classes} classes, '
            f'dim={self.embed_dim}, '
            f'text_mappings={len(self.text_to_idx)}, '
            f'name_mappings={len(self.classname_to_idx)}',
            logger='current')

        # Build MLP projection
        self.projection = MODELS.build(projection_cfg)

        # Load pre-aligned MLP weights if provided
        if pretrained_projection is not None:
            state = torch.load(
                pretrained_projection, map_location='cpu')
            self.projection.load_state_dict(state, strict=True)
            print_log(
                f'[PrecomputedLLMBackbone] Loaded '
                f'pre-aligned MLP from '
                f'{pretrained_projection}',
                logger='current')

    def _resolve_index(self, text_str: str) -> int:
        """Resolve a text string to embedding index.

        Tries: exact expanded text match → classname match → -1.
        """
        if not text_str or text_str.strip() == '':
            return -1

        key = text_str.lower().strip()

        # Try expanded text match
        if key in self.text_to_idx:
            return self.text_to_idx[key]

        # Try classname match
        if text_str in self.classname_to_idx:
            return self.classname_to_idx[text_str]
        if key in self.classname_to_idx:
            return self.classname_to_idx[key]

        # Try substring match (handles truncation)
        for stored_text, idx in self.text_to_idx.items():
            if key in stored_text or stored_text in key:
                return idx
        for stored_name, idx in self.classname_to_idx.items():
            if key in stored_name or stored_name in key:
                return idx

        return -1

    def _resolve_text_list(self, text_list):
        """Resolve a single sample's text list to embedding indices.

        Args:
            text_list: [cls_text_1, cls_text_2, ...] or
                       [[cls_text_1a, ...], [cls_text_2a, ...], ...]

        Returns:
            List of integer indices.
        """
        indices = []
        for txt in text_list:
            if isinstance(txt, list):
                # LoadText format: take first text of each class
                txt = txt[0] if len(txt) > 0 else ''
            idx = self._resolve_index(txt)
            indices.append(idx)
        return indices

    def forward(self, text: List[List[str]]) -> torch.Tensor:
        """Forward pass: map text to precomputed embeddings + project.

        Each sample in the batch is processed independently to respect
        the per-sample class ordering from RandomLoadText.

        Args:
            text: [[cls_text_1, cls_text_2, ...], ...] batch of text
                  lists. Each inner list has num_classes text strings.

        Returns:
            Tensor [B, num_classes, output_dim] (L2 normalized)
        """
        batch_size = len(text)
        num_classes = len(text[0])
        device = self.raw_embeddings.device

        # Process each sample's text independently
        batch_embs = []
        for b in range(batch_size):
            indices = self._resolve_text_list(text[b])

            # Gather embeddings for this sample
            emb_list = []
            for idx in indices:
                if idx >= 0 and idx < self.num_total_classes:
                    emb_list.append(self.raw_embeddings[idx])
                else:
                    emb_list.append(torch.zeros(
                        self.embed_dim, device=device))

            batch_embs.append(torch.stack(emb_list, dim=0))

        # [B, num_classes, 4096]
        emb = torch.stack(batch_embs, dim=0)

        # Project through MLP: [B, num_classes, 512]
        # Reshape for MLP: [B*num_classes, 4096] → [B*num_classes, 512]
        B, C, D = emb.shape
        projected = self.projection(emb.reshape(B * C, D))
        return projected.reshape(B, C, -1)

    def forward_text(self, text):
        """Alias for forward() — compatibility with some callers."""
        return self.forward(text)
