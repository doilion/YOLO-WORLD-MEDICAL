#!/usr/bin/env python3
"""Pre-align BioMistral MLP projection using pure STEGO self-distillation.

Faithful to STEGO (Hamilton et al., ICLR 2022):
  - Teacher = BioMistral frozen embeddings (self)
  - Student = MLP projected embeddings
  - Loss = correspondence distillation only (NO external model)
  - Goal: preserve BioMistral's inter-class semantic structure in 512d

NO BiomedCLIP or any external alignment target.
"""
import argparse
import sys
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr


def stego_corr_loss(student_feats, teacher_sim, b=0.6):
    """STEGO correspondence distillation loss (self-distillation).

    L = -mean(clamp(S_ij, 0) * (F_ij - b))

    b should be ~mean(F) so roughly half of pairs are attractive
    (F > b) and half repulsive (F < b), preventing collapse.

    Args:
        student_feats: [C, D] L2-normalized student features.
        teacher_sim: [C, C] teacher pairwise cosine similarity.
        b: negative pressure (shift). Default 0.6 (~mean of F).

    Returns:
        Scalar loss.
    """
    S = torch.mm(student_feats, student_feats.t())
    C = S.shape[0]
    mask = ~torch.eye(C, dtype=torch.bool, device=S.device)
    F_off = teacher_sim[mask]
    S_off = S[mask]
    loss = -(torch.clamp(S_off, min=0.0, max=0.8) * (F_off - b)).mean()
    return loss


def variance_reg(feats, gamma=1.0):
    """VICReg-inspired variance regularization to prevent collapse.

    Penalizes when std of any feature dimension drops below gamma.

    Args:
        feats: [C, D] features (not necessarily normalized).
        gamma: target std threshold. Default 1.0.

    Returns:
        Scalar regularization loss.
    """
    std = feats.std(dim=0)  # [D]
    return torch.clamp(gamma - std, min=0).mean()


def main():
    parser = argparse.ArgumentParser(
        description='Pure STEGO self-distillation pre-alignment')
    parser.add_argument(
        '--biomistral', type=str,
        default='data/embeddings/biomistral_expanded_4096.npy')
    parser.add_argument(
        '--output', type=str,
        default='data/embeddings/prealigned_mlp.pth')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--negative_pressure', type=float,
                        default=0.4)
    parser.add_argument('--var_weight', type=float, default=1.0,
                        help='VICReg variance regularization weight')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load BioMistral embeddings
    bio = np.load(args.biomistral).astype(np.float32)
    if bio.ndim == 3:
        bio = bio[:, 0, :]  # [C, 4096]

    C = bio.shape[0]
    print(f'Loaded BioMistral embeddings: {bio.shape}')
    print(f'Pure STEGO self-distillation (NO external model)')

    bio_t = torch.from_numpy(bio)   # [C, 4096]

    # Precompute teacher similarity (BioMistral self-correspondence)
    bio_norm = F.normalize(bio_t, dim=-1)
    teacher_sim = torch.mm(bio_norm, bio_norm.t())  # [C, C]

    print(f'\nTeacher similarity stats:')
    mask = ~torch.eye(C, dtype=torch.bool)
    sim_off = teacher_sim[mask]
    print(f'  Mean: {sim_off.mean():.4f}')
    print(f'  Min:  {sim_off.min():.4f}')
    print(f'  Max:  {sim_off.max():.4f}')

    # Build MLP (same arch as LLMProjectionMLP)
    sys.path.insert(0, os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    from yolo_world.models.layers.llm_projection import (
        LLMProjectionMLP)

    mlp = LLMProjectionMLP(
        input_dim=bio.shape[1],
        hidden_dim=2048,
        output_dim=512,
        dropout=0.0,
        normalize=True,
    )

    optimizer = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=1e-5)

    print(f'\nPre-aligning MLP: {args.steps} steps, lr={args.lr}')
    print(f'Negative pressure b={args.negative_pressure}')
    print(f'Pure self-distillation from BioMistral')
    print('-' * 60)

    best_loss = float('inf')
    best_rho = -1
    best_state = None

    for step in range(1, args.steps + 1):
        mlp.train()
        optimizer.zero_grad()

        # Forward
        projected = mlp(bio_t)  # [C, 512], L2-normalized

        # Pure STEGO correspondence loss (self-distillation)
        loss_corr = stego_corr_loss(
            projected, teacher_sim, b=args.negative_pressure)

        # Variance regularization (prevent collapse)
        # Use pre-normalization features for variance
        loss_var = variance_reg(projected, gamma=0.1)

        loss = loss_corr + args.var_weight * loss_var

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Logging
        if step % 500 == 0 or step == 1:
            mlp.eval()
            with torch.no_grad():
                proj = mlp(bio_t)

                # Inter-class structure preservation
                S = torch.mm(proj, proj.t())
                student_off = S[mask].cpu().numpy()
                teacher_off = teacher_sim[mask].numpy()
                rho, _ = spearmanr(student_off, teacher_off)

                # Student similarity stats
                s_off = S[mask]

            print(f'Step {step:5d} | '
                  f'Loss={loss.item():.6f} '
                  f'(corr={loss_corr.item():.4f}, '
                  f'var={loss_var.item():.4f}) | '
                  f'Spearman={rho:.4f} | '
                  f'S_mean={s_off.mean():.4f} '
                  f'S_min={s_off.min():.4f} '
                  f'S_max={s_off.max():.4f} | '
                  f'lr={scheduler.get_last_lr()[0]:.2e}')

            # Save best by Spearman (structure preservation)
            if rho > best_rho:
                best_rho = rho
                best_loss = loss.item()
                best_state = {
                    k: v.clone()
                    for k, v in mlp.state_dict().items()
                }

    # Save best checkpoint
    print(f'\n{"=" * 60}')
    print(f'Best Spearman correlation: {best_rho:.4f}')
    print(f'Corresponding loss: {best_loss:.6f}')

    # Final evaluation with best model
    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        proj = mlp(bio_t)
        S = torch.mm(proj, proj.t())
        student_off = S[mask].cpu().numpy()
        teacher_off = teacher_sim[mask].numpy()
        rho, _ = spearmanr(student_off, teacher_off)

    print(f'\nFinal metrics (best checkpoint):')
    print(f'  Spearman (structure): {rho:.4f}')
    print(f'  Student similarity mean: {S[mask].mean():.4f}')
    print(f'  Student similarity std:  {S[mask].std():.4f}')

    torch.save(best_state, args.output)
    print(f'\nSaved pre-aligned MLP to {args.output}')


if __name__ == '__main__':
    main()
