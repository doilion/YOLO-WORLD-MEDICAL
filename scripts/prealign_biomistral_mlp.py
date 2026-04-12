#!/usr/bin/env python3
"""Pre-align BioMistral MLP projection with bridge alignment.

Two-objective pre-alignment:
  1. STEGO correspondence (self-distillation): preserve BioMistral's
     inter-class semantic structure in 512d
  2. Bridge alignment: directionally align MLP output to BiomedCLIP
     512d space so the CLIP-pretrained detector can consume it

Teacher = BioMistral frozen embeddings (self-correspondence)
Anchor  = BiomedCLIP 512d embeddings (directional target)
Student = MLP projected embeddings
"""
import argparse
import sys
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


def stego_corr_loss(student_feats, teacher_sim, b=0.6):
    """STEGO correspondence distillation loss (self-distillation).

    L = -mean(clamp(S_ij, 0, 0.8) * (F_ij - b))

    Args:
        student_feats: [C, D] L2-normalized student features.
        teacher_sim: [C, C] teacher pairwise cosine similarity.
        b: negative pressure (shift).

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


def alignment_loss(projected, reference):
    """Cosine alignment loss to BiomedCLIP reference.

    L_align = mean(1 - cos(projected_i, reference_i))

    Args:
        projected: [C, D] L2-normalized projected features.
        reference: [C, D] L2-normalized reference features.

    Returns:
        Scalar loss.
    """
    cos = F.cosine_similarity(projected, reference, dim=-1)
    return (1 - cos).mean()


def variance_reg(feats, gamma=1.0):
    """VICReg-inspired variance regularization to prevent collapse.

    Args:
        feats: [C, D] features.
        gamma: target std threshold.

    Returns:
        Scalar regularization loss.
    """
    std = feats.std(dim=0)  # [D]
    return torch.clamp(gamma - std, min=0).mean()


def main():
    parser = argparse.ArgumentParser(
        description='Bridge pre-alignment: STEGO + BiomedCLIP anchor')
    parser.add_argument(
        '--biomistral', type=str,
        default='data/embeddings/biomistral_expanded_4096.npy')
    parser.add_argument(
        '--biomedclip', type=str,
        default='data/embeddings/biomedclip_expanded_512.npy',
        help='BiomedCLIP 512d reference embeddings (alignment anchor)')
    parser.add_argument(
        '--output', type=str,
        default='data/embeddings/prealigned_mlp_bridged.pth')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--negative_pressure', type=float,
                        default=0.4)
    parser.add_argument('--align_weight', type=float, default=0.2,
                        help='Weight for BiomedCLIP alignment loss')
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

    # Load BiomedCLIP reference embeddings
    ref = np.load(args.biomedclip).astype(np.float32)
    assert ref.shape[0] == C, (
        f'Class count mismatch: BioMistral={C}, '
        f'BiomedCLIP={ref.shape[0]}')
    print(f'Loaded BiomedCLIP reference: {ref.shape}')
    print(f'Bridge alignment: STEGO + BiomedCLIP anchor')

    bio_t = torch.from_numpy(bio)   # [C, 4096]
    ref_t = torch.from_numpy(ref)   # [C, 512]
    # Ensure reference is L2-normalized
    ref_t = F.normalize(ref_t, dim=-1)

    # Precompute teacher similarity (BioMistral self-correspondence)
    bio_norm = F.normalize(bio_t, dim=-1)
    teacher_sim = torch.mm(bio_norm, bio_norm.t())  # [C, C]

    mask = ~torch.eye(C, dtype=torch.bool)
    sim_off = teacher_sim[mask]
    print(f'\nTeacher similarity stats:')
    print(f'  Mean: {sim_off.mean():.4f}')
    print(f'  Min:  {sim_off.min():.4f}')
    print(f'  Max:  {sim_off.max():.4f}')

    # BiomedCLIP reference similarity for comparison
    ref_sim = torch.mm(ref_t, ref_t.t())
    ref_off = ref_sim[mask]
    print(f'\nBiomedCLIP reference similarity stats:')
    print(f'  Mean: {ref_off.mean():.4f}')
    print(f'  Min:  {ref_off.min():.4f}')
    print(f'  Max:  {ref_off.max():.4f}')

    # Cross-similarity between teacher spaces
    bio_ref_rho, _ = spearmanr(
        sim_off.numpy(), ref_off.numpy())
    print(f'  BioMistral vs BiomedCLIP Spearman: '
          f'{bio_ref_rho:.4f}')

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
    print(f'Alignment weight={args.align_weight}')
    print(f'Variance weight={args.var_weight}')
    print('-' * 60)

    best_score = -1
    best_state = None
    best_metrics = {}

    for step in range(1, args.steps + 1):
        mlp.train()
        optimizer.zero_grad()

        # Forward
        projected = mlp(bio_t)  # [C, 512], L2-normalized

        # Loss 1: STEGO correspondence (topology preservation)
        loss_corr = stego_corr_loss(
            projected, teacher_sim, b=args.negative_pressure)

        # Loss 2: BiomedCLIP alignment (directional anchor)
        loss_align = alignment_loss(projected, ref_t)

        # Loss 3: Variance regularization (prevent collapse)
        loss_var = variance_reg(projected, gamma=0.1)

        loss = (loss_corr
                + args.align_weight * loss_align
                + args.var_weight * loss_var)

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Logging
        if step % 500 == 0 or step == 1:
            mlp.eval()
            with torch.no_grad():
                proj = mlp(bio_t)

                # Topology: Spearman correlation
                S = torch.mm(proj, proj.t())
                student_off = S[mask].cpu().numpy()
                teacher_off = teacher_sim[mask].numpy()
                rho, _ = spearmanr(student_off, teacher_off)

                # Alignment: per-class cosine to BiomedCLIP
                cos = F.cosine_similarity(proj, ref_t, dim=-1)
                cos_mean = cos.mean().item()
                cos_min = cos.min().item()

                # Student similarity stats
                s_off = S[mask]

            print(f'Step {step:5d} | '
                  f'Loss={loss.item():.6f} '
                  f'(corr={loss_corr.item():.4f}, '
                  f'align={loss_align.item():.4f}, '
                  f'var={loss_var.item():.4f}) | '
                  f'Spearman={rho:.4f} | '
                  f'Cos_mean={cos_mean:.4f} '
                  f'Cos_min={cos_min:.4f} | '
                  f'S_mean={s_off.mean():.4f} | '
                  f'lr={scheduler.get_last_lr()[0]:.2e}')

            # Selection: require both topology AND alignment
            # Score = harmonic mean of rho and cos_mean
            if rho > 0 and cos_mean > 0:
                score = 2 * rho * cos_mean / (rho + cos_mean)
            else:
                score = 0
            if score > best_score:
                best_score = score
                best_state = {
                    k: v.clone()
                    for k, v in mlp.state_dict().items()
                }
                best_metrics = {
                    'step': step,
                    'rho': rho,
                    'cos_mean': cos_mean,
                    'cos_min': cos_min,
                    'loss': loss.item(),
                }

    # Final evaluation with best model
    print(f'\n{"=" * 60}')
    print(f'Best checkpoint (step {best_metrics["step"]}):')

    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        proj = mlp(bio_t)

        # Topology
        S = torch.mm(proj, proj.t())
        student_off = S[mask].cpu().numpy()
        teacher_off = teacher_sim[mask].numpy()
        rho, _ = spearmanr(student_off, teacher_off)

        # Alignment
        cos = F.cosine_similarity(proj, ref_t, dim=-1)
        cos_mean = cos.mean().item()
        cos_min = cos.min().item()

        # Cross-similarity diagnostic
        cross_sim = torch.mm(proj, ref_t.t())  # [C, C]
        diag = cross_sim.diag().mean().item()
        off_diag_mask = ~torch.eye(C, dtype=torch.bool)
        off_diag = cross_sim[off_diag_mask].mean().item()

    print(f'  Spearman (topology): {rho:.4f}')
    print(f'  Cosine alignment (mean): {cos_mean:.4f}')
    print(f'  Cosine alignment (min):  {cos_min:.4f}')
    print(f'  Cross-sim diagonal:    {diag:.4f}')
    print(f'  Cross-sim off-diagonal: {off_diag:.4f}')
    print(f'  Cross-sim gap:          {diag - off_diag:.4f}')
    print(f'  Student sim mean: {S[mask].mean():.4f}')
    print(f'  Student sim std:  {S[mask].std():.4f}')

    # Per-class alignment
    print(f'\nPer-class cosine alignment:')
    for i in range(C):
        print(f'  [{i:2d}] cos={cos[i].item():.4f}')

    # Quality check
    ok = True
    if cos_mean < 0.4:
        print(f'\n[WARN] cos_mean={cos_mean:.4f} < 0.4')
        ok = False
    if rho < 0.7:
        print(f'\n[WARN] Spearman={rho:.4f} < 0.7')
        ok = False
    if diag - off_diag < 0.1:
        print(f'\n[WARN] cross-sim gap={diag - off_diag:.4f} '
              f'< 0.1')
        ok = False

    if ok:
        print(f'\n[OK] All quality checks passed')
    else:
        print(f'\n[WARN] Some checks failed — consider tuning '
              f'--align_weight or --negative_pressure')

    torch.save(best_state, args.output)
    print(f'\nSaved bridge-aligned MLP to {args.output}')


if __name__ == '__main__':
    main()
