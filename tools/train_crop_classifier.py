#!/usr/bin/env python3
"""Train ResNet-50 classifier on GT crops for diagnostic.

Part of ROADMAP Group 3: determines if visual features can
distinguish novel cell classes. Results feed into the decision
gate to identify the bottleneck type (visual / text / detection).

Decision gate:
  - Novel F1 < 50%  -> visual discrimination bottleneck
  - Novel F1 >= 65% -> text alignment or detection bottleneck

Usage:
    CUDA_VISIBLE_DEVICES=2 python tools/train_crop_classifier.py \
        --crop-dir /home1/liwenjie/TCT_NGC/gt_crops/ \
        --epochs 30 --batch-size 64 --seed 42 \
        --output-dir work_dirs/gt_crop_classifier_seed42/
"""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image

PSEUDO_NOVEL_NAMES = {
    'asch',
    'Serous effusion-Breast cancer',
    'Urine-SHGUC',
    'respiratory tract-Diseased cells',
}

MACRO_3_EXCLUDE = {'Urine-SHGUC'}


class CropDataset(Dataset):
    """Dataset loading pre-extracted GT crops."""

    def __init__(self, samples, transform=None):
        """
        Args:
            samples: list of (crop_path, class_idx).
            transform: torchvision transforms.
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def load_metadata(crop_dir):
    """Load metadata.csv and build sample list.

    Returns:
        samples: list of (crop_path, class_name, image_id)
        class_names: sorted list of unique class names
    """
    csv_path = os.path.join(crop_dir, 'metadata.csv')
    samples = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            crop_path = os.path.join(
                crop_dir, row['crop_path'])
            samples.append((
                crop_path,
                row['class_name'],
                int(row['image_id']),
            ))
    class_names = sorted(set(s[1] for s in samples))
    return samples, class_names


def split_by_image(samples, val_ratio=0.3, seed=42):
    """Per-image stratified split to prevent data leakage.

    Groups samples by image_id, then splits images so that
    all crops from the same microscopy slide go to the same
    split.

    Returns:
        train_samples: list of (crop_path, class_name, image_id)
        val_samples: list of same format
    """
    rng = random.Random(seed)

    # Group by image_id
    img_to_samples = defaultdict(list)
    for s in samples:
        img_to_samples[s[2]].append(s)

    # Assign dominant class per image (most annotations)
    img_ids = list(img_to_samples.keys())
    img_classes = {}
    for img_id in img_ids:
        class_counts = defaultdict(int)
        for s in img_to_samples[img_id]:
            class_counts[s[1]] += 1
        img_classes[img_id] = max(
            class_counts, key=class_counts.get)

    # Stratified split by dominant class
    class_to_imgs = defaultdict(list)
    for img_id in img_ids:
        class_to_imgs[img_classes[img_id]].append(img_id)

    train_imgs = set()
    val_imgs = set()
    for cls, cls_img_ids in class_to_imgs.items():
        rng.shuffle(cls_img_ids)
        n_val = max(1, int(len(cls_img_ids) * val_ratio))
        val_imgs.update(cls_img_ids[:n_val])
        train_imgs.update(cls_img_ids[n_val:])

    train_samples = [
        s for s in samples if s[2] in train_imgs]
    val_samples = [
        s for s in samples if s[2] in val_imgs]

    return train_samples, val_samples


def build_transforms():
    """Build train and val transforms."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    return train_transform, val_transform


def build_sampler(labels, num_classes):
    """Build WeightedRandomSampler for class imbalance."""
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1)  # avoid div by zero
    weights = 1.0 / counts.astype(np.float64)
    # Cap at 50x the minimum weight
    max_w = weights.min() * 50
    weights = np.minimum(weights, max_w)
    sample_weights = weights[labels]
    return WeightedRandomSampler(
        sample_weights, len(sample_weights),
        replacement=True)


def build_class_weights(labels, num_classes, device):
    """Build class weights: 1/sqrt(count), normalized."""
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1).astype(np.float64)
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.min()  # normalize min=1
    return torch.tensor(weights, dtype=torch.float32,
                        device=device)


def train_one_epoch(model, loader, criterion, optimizer,
                    scaler, device):
    """Train for one epoch with AMP."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, num_classes, device):
    """Evaluate and return per-class metrics."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    criterion = nn.CrossEntropyLoss()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    total = len(all_labels)

    # Per-class precision, recall, F1
    metrics = {}
    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum()
        fp = ((all_preds == c) & (all_labels != c)).sum()
        fn = ((all_preds != c) & (all_labels == c)).sum()
        support = (all_labels == c).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        metrics[c] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'support': int(support),
        }

    # Confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, label in zip(all_preds, all_labels):
        cm[label, pred] += 1

    avg_loss = total_loss / total
    accuracy = (all_preds == all_labels).mean()

    return metrics, cm, avg_loss, accuracy


def plot_confusion_matrix(cm, class_names, output_path,
                          normalize=False, figsize=None):
    """Plot and save confusion matrix heatmap."""
    n = len(class_names)
    if figsize is None:
        figsize = (max(10, n * 0.6), max(8, n * 0.5))

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)
        cm_plot = cm.astype(np.float64) / row_sums
        fmt = '.2f'
    else:
        cm_plot = cm
        fmt = 'd'

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names, ax=ax,
                annot_kws={'size': 7})
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    title = 'Confusion Matrix'
    if normalize:
        title += ' (Normalized)'
    ax.set_title(title)
    plt.xticks(rotation=45, ha='right', fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Train GT-crop classifier for diagnostic')
    parser.add_argument(
        '--crop-dir', type=str, required=True,
        help='Directory with crops and metadata.csv')
    parser.add_argument(
        '--output-dir', type=str, required=True,
        help='Output directory for results')
    parser.add_argument(
        '--epochs', type=int, default=30)
    parser.add_argument(
        '--batch-size', type=int, default=64)
    parser.add_argument(
        '--lr', type=float, default=0.001)
    parser.add_argument(
        '--seed', type=int, default=42)
    parser.add_argument(
        '--val-ratio', type=float, default=0.3)
    parser.add_argument(
        '--patience', type=int, default=10,
        help='Early stopping patience')
    parser.add_argument(
        '--novel-names', type=str, nargs='+',
        default=None,
        help='Novel class names (default: pseudo-novel 4)')
    args = parser.parse_args()

    # Determine novel class set
    if args.novel_names is not None:
        novel_names = set(args.novel_names)
    else:
        novel_names = PSEUDO_NOVEL_NAMES

    # Seed everything
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    print(f'Crop dir: {args.crop_dir}')
    print(f'Output dir: {args.output_dir}')
    print(f'Device: {device}')
    print(f'Seed: {args.seed}')
    print()

    # Load metadata and split
    samples, class_names = load_metadata(args.crop_dir)
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    num_classes = len(class_names)

    print(f'Total samples: {len(samples)}')
    print(f'Classes: {num_classes}')

    train_raw, val_raw = split_by_image(
        samples, val_ratio=args.val_ratio, seed=args.seed)

    train_samples = [
        (s[0], name_to_idx[s[1]]) for s in train_raw]
    val_samples = [
        (s[0], name_to_idx[s[1]]) for s in val_raw]

    print(f'Train: {len(train_samples)}')
    print(f'Val: {len(val_samples)}')

    # Print per-class counts
    train_counts = defaultdict(int)
    val_counts = defaultdict(int)
    for _, idx in train_samples:
        train_counts[class_names[idx]] += 1
    for _, idx in val_samples:
        val_counts[class_names[idx]] += 1

    novel_marker = {n: ' [NOVEL]' for n in novel_names}
    print(f'\n{"Class":<45} {"Train":>6} {"Val":>6}')
    print('-' * 60)
    for cn in class_names:
        marker = novel_marker.get(cn, '')
        print(f'{cn:<45} {train_counts[cn]:>6} '
              f'{val_counts[cn]:>6}{marker}')
    print()

    # Build datasets and loaders
    train_tf, val_tf = build_transforms()
    train_ds = CropDataset(train_samples, train_tf)
    val_ds = CropDataset(val_samples, val_tf)

    train_labels = np.array([s[1] for s in train_samples])
    sampler = build_sampler(train_labels, num_classes)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=sampler, num_workers=4,
        pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=4,
        pin_memory=True)

    # Build model
    model = models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    class_weights = build_class_weights(
        train_labels, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr,
        momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler()

    # Training loop
    best_f1 = -1
    best_epoch = 0
    best_state = None
    no_improve = 0
    log_rows = []

    print(f'Training for {args.epochs} epochs...')
    print(f'{"Epoch":>5} {"TrLoss":>8} {"TrAcc":>7} '
          f'{"VaLoss":>8} {"VaAcc":>7} {"VaF1":>7} '
          f'{"NovelF1":>8} {"LR":>10}')
    print('-' * 70)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            scaler, device)
        scheduler.step()

        metrics, cm, val_loss, val_acc = evaluate(
            model, val_loader, num_classes, device)

        # Compute macro F1s
        all_f1s = [metrics[c]['f1'] for c in range(num_classes)]
        macro_f1 = np.mean(all_f1s)

        novel_idxs = [
            name_to_idx[n] for n in novel_names
            if n in name_to_idx]
        novel_f1s = [metrics[c]['f1'] for c in novel_idxs]
        novel_f1 = np.mean(novel_f1s) if novel_f1s else 0.0

        lr = optimizer.param_groups[0]['lr']
        print(f'{epoch:>5} {train_loss:>8.4f} {train_acc:>7.4f} '
              f'{val_loss:>8.4f} {val_acc:>7.4f} '
              f'{macro_f1:>7.4f} {novel_f1:>8.4f} '
              f'{lr:>10.2e}')

        log_rows.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 4),
            'val_loss': round(val_loss, 6),
            'val_acc': round(val_acc, 4),
            'val_macro_f1': round(macro_f1, 4),
            'val_novel_f1': round(novel_f1, 4),
            'lr': lr,
        })

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            best_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= args.patience:
            print(f'\nEarly stopping at epoch {epoch} '
                  f'(patience={args.patience})')
            break

    # Save training log
    log_path = os.path.join(args.output_dir, 'training_log.csv')
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    # Final evaluation with best model
    print(f'\n{"=" * 60}')
    print(f'Best epoch: {best_epoch} (macro F1 = {best_f1:.4f})')
    print(f'{"=" * 60}')

    model.load_state_dict(best_state)
    model = model.to(device)
    metrics, cm, val_loss, val_acc = evaluate(
        model, val_loader, num_classes, device)

    # Save best model
    torch.save(best_state, os.path.join(
        args.output_dir, 'best_model.pth'))

    # Compute summary metrics
    all_f1 = np.mean([metrics[c]['f1']
                      for c in range(num_classes)])
    novel_idxs = [name_to_idx[n] for n in novel_names
                  if n in name_to_idx]
    base_idxs = [i for i in range(num_classes)
                 if i not in novel_idxs]
    novel_f1 = np.mean([metrics[c]['f1'] for c in novel_idxs])
    base_f1 = np.mean([metrics[c]['f1'] for c in base_idxs])

    # macro_3: exclude Urine-SHGUC
    macro3_idxs = [
        name_to_idx[n] for n in novel_names
        if n in name_to_idx and n not in MACRO_3_EXCLUDE]
    novel_f1_macro3 = (
        np.mean([metrics[c]['f1'] for c in macro3_idxs])
        if macro3_idxs else 0.0)

    # Decision gate
    if novel_f1_macro3 < 0.50:
        decision = 'visual_discrimination_bottleneck'
    elif novel_f1_macro3 >= 0.65:
        decision = 'text_alignment_or_detection_bottleneck'
    else:
        decision = 'borderline_further_analysis_needed'

    # Print per-class results
    print(f'\n{"Class":<45} {"Prec":>6} {"Rec":>6} '
          f'{"F1":>6} {"Supp":>6}')
    print('-' * 75)
    for c in range(num_classes):
        cn = class_names[c]
        m = metrics[c]
        marker = ' *' if cn in novel_names else ''
        print(f'{cn:<45} {m["precision"]:>6.3f} '
              f'{m["recall"]:>6.3f} {m["f1"]:>6.3f} '
              f'{m["support"]:>6}{marker}')

    print(f'\n* = pseudo-novel class')
    print(f'\nMacro F1 (all {num_classes}): {all_f1:.4f}')
    print(f'Macro F1 (novel 4):  {novel_f1:.4f}')
    print(f'Macro F1 (novel 3):  {novel_f1_macro3:.4f}')
    print(f'Macro F1 (base {len(base_idxs)}):  {base_f1:.4f}')
    print(f'\nDecision gate: {decision}')

    # Save per-class metrics CSV
    metrics_path = os.path.join(
        args.output_dir, 'per_class_metrics.csv')
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'class', 'precision', 'recall', 'f1',
            'support', 'is_novel'])
        for c in range(num_classes):
            cn = class_names[c]
            m = metrics[c]
            writer.writerow([
                cn, f'{m["precision"]:.4f}',
                f'{m["recall"]:.4f}', f'{m["f1"]:.4f}',
                m['support'],
                cn in novel_names])

    # Save confusion matrices
    short_names = []
    for cn in class_names:
        if len(cn) > 20:
            parts = cn.split('-')
            if len(parts) > 1:
                short_names.append(
                    parts[0][:8] + '-' + parts[1][:12])
            else:
                short_names.append(cn[:20])
        else:
            short_names.append(cn)

    plot_confusion_matrix(
        cm, short_names,
        os.path.join(args.output_dir,
                     'confusion_matrix.png'))
    plot_confusion_matrix(
        cm, short_names,
        os.path.join(args.output_dir,
                     'confusion_matrix_normalized.png'),
        normalize=True)

    # Save summary JSON
    summary = {
        'seed': args.seed,
        'best_epoch': best_epoch,
        'macro_f1_all': round(float(all_f1), 4),
        'macro_f1_novel_4': round(float(novel_f1), 4),
        'macro_f1_novel_3': round(float(novel_f1_macro3), 4),
        'macro_f1_base': round(float(base_f1), 4),
        'val_accuracy': round(float(val_acc), 4),
        'decision_gate': decision,
        'per_class': {
            class_names[c]: {
                'precision': round(metrics[c]['precision'], 4),
                'recall': round(metrics[c]['recall'], 4),
                'f1': round(metrics[c]['f1'], 4),
                'support': metrics[c]['support'],
                'is_novel': class_names[c]
                            in novel_names,
            }
            for c in range(num_classes)
        },
    }
    summary_path = os.path.join(
        args.output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f'\nResults saved to {args.output_dir}/')
    print(f'  best_model.pth')
    print(f'  confusion_matrix.png')
    print(f'  confusion_matrix_normalized.png')
    print(f'  per_class_metrics.csv')
    print(f'  training_log.csv')
    print(f'  summary.json')


if __name__ == '__main__':
    main()
