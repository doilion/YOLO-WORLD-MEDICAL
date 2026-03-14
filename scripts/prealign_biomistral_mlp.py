#!/usr/bin/env python3
"""Pre-align BioMistral MLP projection to BiomedCLIP space.

Two-objective training:
  L = MSE(MLP(biomistral), biomedclip) + lambda * STEGO_corr

Produces a pre-aligned MLP checkpoint that can be loaded into
PrecomputedLLMBackbone before detection training.
"""
import argparse
import sys
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr


def stego_corr_loss(student_feats, teacher_sim, b=0.3):
    """STEGO correspondence distillation loss.

    Args:
        student_feats: [C, D] L2-normalized student features.
        teacher_sim: [C, C] teacher pairwise cosine similarity.
        b: negative pressure.

    Returns:
        Scalar loss.
    """
    S = torch.mm(student_feats, student_feats.t())
    C = S.shape[0]
    mask = ~torch.eye(C, dtype=torch.bool, device=S.device)
    F_off = teacher_sim[mask]
    S_off = S[mask]
    loss = -((F_off - b) * torch.clamp(S_off, min=0)).mean()
    return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--biomistral', type=str,
        default='data/embeddings/biomistral_expanded_4096.npy')
    parser.add_argument(
        '--biomedclip', type=str,
        default='data/embeddings/biomedclip_expanded_512.npy')
    parser.add_argument(
        '--output', type=str,
        default='data/embeddings/prealigned_mlp.pth')
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lambda_corr', type=float, default=0.5)
    parser.add_argument('--negative_pressure', type=float,
                        default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load embeddings
    bio = np.load(args.biomistral).astype(np.float32)
    if bio.ndim == 3:
        bio = bio[:, 0, :]  # [C, 4096]
    clip = np.load(args.biomedclip).astype(np.float32)  # [C, 512]

    C = bio.shape[0]
    print(f'Loaded: BioMistral {bio.shape}, BiomedCLIP {clip.shape}')
    assert bio.shape[0] == clip.shape[0], \
        f'Class count mismatch: {bio.shape[0]} vs {clip.shape[0]}'

    bio_t = torch.from_numpy(bio)   # [C, 4096]
    clip_t = torch.from_numpy(clip)  # [C, 512]

    # Precompute teacher similarity (BioMistral inter-class)
    bio_norm = F.normalize(bio_t, dim=-1)
    teacher_sim = torch.mm(bio_norm, bio_norm.t())  # [C, C]

    # Build MLP (same arch as LLMProjectionMLP)
    # Import to ensure same architecture
    sys.path.insert(0, os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    from yolo_world.models.layers.llm_projection import (
        LLMProjectionMLP)

    mlp = LLMProjectionMLP(
        input_dim=bio.shape[1],
        hidden_dim=2048,
        output_dim=clip.shape[1],
        dropout=0.0,  # No dropout for pre-alignment
        normalize=True,
    )

    optimizer = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=1e-5)

    mse_loss_fn = nn.MSELoss()

    print(f'\nPre-aligning MLP: {args.steps} steps, '
          f'lr={args.lr}, lambda_corr={args.lambda_corr}')
    print(f'Negative pressure b={args.negative_pressure}')
    print('-' * 60)

    best_cos_sim = -1
    best_state = None

    for step in range(1, args.steps + 1):
        mlp.train()
        optimizer.zero_grad()

        # Forward
        projected = mlp(bio_t)  # [C, 512], L2-normalized

        # MSE loss (alignment to BiomedCLIP)
        loss_mse = mse_loss_fn(projected, clip_t)

        # STEGO correspondence loss
        loss_corr = stego_corr_loss(
            projected, teacher_sim, b=args.negative_pressure)

        # Total loss
        loss = loss_mse + args.lambda_corr * loss_corr

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Logging
        if step % 500 == 0 or step == 1:
            mlp.eval()
            with torch.no_grad():
                proj = mlp(bio_t)
                # Per-class cosine similarity
                cos = F.cosine_similarity(proj, clip_t, dim=-1)
                mean_cos = cos.mean().item()
                min_cos = cos.min().item()

                # Inter-class structure preservation
                S = torch.mm(proj, proj.t())
                student_off = S[~torch.eye(
                    C, dtype=torch.bool)].cpu().numpy()
                teacher_off = teacher_sim[~torch.eye(
                    C, dtype=torch.bool)].numpy()
                rho, _ = spearmanr(student_off, teacher_off)

            print(f'Step {step:5d} | '
                  f'L={loss.item():.4f} '
                  f'(MSE={loss_mse.item():.4f}, '
                  f'Corr={loss_corr.item():.4f}) | '
                  f'CosSim={mean_cos:.4f} '
                  f'(min={min_cos:.4f}) | '
                  f'Spearman={rho:.4f} | '
                  f'lr={scheduler.get_last_lr()[0]:.2e}')

            if mean_cos > best_cos_sim:
                best_cos_sim = mean_cos
                best_state = {
                    k: v.clone()
                    for k, v in mlp.state_dict().items()
                }

    # Save best checkpoint
    print(f'\n{"=" * 60}')
    print(f'Best mean cosine similarity: {best_cos_sim:.4f}')

    # Final evaluation with best model
    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        proj = mlp(bio_t)
        cos = F.cosine_similarity(proj, clip_t, dim=-1)
        S = torch.mm(proj, proj.t())
        student_off = S[~torch.eye(
            C, dtype=torch.bool)].cpu().numpy()
        teacher_off = teacher_sim[~torch.eye(
            C, dtype=torch.bool)].numpy()
        rho, _ = spearmanr(student_off, teacher_off)

    print(f'\nFinal metrics (best checkpoint):')
    print(f'  Mean cosine sim to BiomedCLIP: {cos.mean():.4f}')
    print(f'  Min cosine sim: {cos.min():.4f}')
    print(f'  Max cosine sim: {cos.max():.4f}')
    print(f'  Spearman (structure): {rho:.4f}')

    # Per-class details
    print(f'\nPer-class cosine similarity:')
    for i in range(C):
        print(f'  [{i:2d}] cos={cos[i]:.4f}')

    torch.save(best_state, args.output)
    print(f'\nSaved pre-aligned MLP to {args.output}')


if __name__ == '__main__':
    main()
