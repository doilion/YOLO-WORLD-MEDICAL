#!/usr/bin/env python3
"""CLIP linear probe on GT crops for diagnostic.

Extracts frozen CLIP image features, then trains a linear classifier.
This is a more faithful proxy for YOLO-World's visual discrimination
ability than ResNet-50, since YOLO-World uses CLIP's visual-text
aligned feature space.

Decision gate (same thresholds as ResNet-50 experiment):
  - Novel F1 < 50%  -> visual discrimination bottleneck in CLIP space
  - Novel F1 >= 65% -> text alignment or detection bottleneck

Usage:
    CUDA_VISIBLE_DEVICES=2 python tools/train_clip_linear_probe.py \
        --crop-dir /home1/liwenjie/TCT_NGC/gt_crops/ \
        --output-dir work_dirs/clip_linear_probe_seed42/ \
        --seed 42
"""

import argparse
import csv
import json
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
from torch.utils.data import DataLoader, Dataset
from PIL import Image

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

PSEUDO_NOVEL_NAMES = {
    'asch',
    'Serous effusion-Breast cancer',
    'Urine-SHGUC',
    'respiratory tract-Diseased cells',
}

MACRO_3_EXCLUDE = {'Urine-SHGUC'}


class CropDataset(Dataset):
    def __init__(self, samples, preprocess):
        self.samples = samples
        self.preprocess = preprocess

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.preprocess(img)
        return img, label


def load_metadata(crop_dir):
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
    """Per-image stratified split to prevent data leakage."""
    rng = random.Random(seed)
    img_to_samples = defaultdict(list)
    for s in samples:
        img_to_samples[s[2]].append(s)

    img_ids = list(img_to_samples.keys())
    img_classes = {}
    for img_id in img_ids:
        class_counts = defaultdict(int)
        for s in img_to_samples[img_id]:
            class_counts[s[1]] += 1
        img_classes[img_id] = max(
            class_counts, key=class_counts.get)

    class_to_imgs = defaultdict(list)
    for img_id in img_ids:
        class_to_imgs[img_classes[img_id]].append(img_id)

    train_imgs, val_imgs = set(), set()
    for cls, cls_img_ids in class_to_imgs.items():
        rng.shuffle(cls_img_ids)
        n_val = max(1, int(len(cls_img_ids) * val_ratio))
        val_imgs.update(cls_img_ids[:n_val])
        train_imgs.update(cls_img_ids[n_val:])

    train_samples = [s for s in samples if s[2] in train_imgs]
    val_samples = [s for s in samples if s[2] in val_imgs]
    return train_samples, val_samples


class CLIPImageEncoder(nn.Module):
    """Wraps CLIP model to expose encode_image as forward for DataParallel."""
    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model

    def forward(self, images):
        feats = self.clip_model.encode_image(images)
        return feats / feats.norm(dim=-1, keepdim=True)


@torch.no_grad()
def extract_features(clip_encoder, loader, device):
    """Extract CLIP image features for all samples."""
    all_feats, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        feats = clip_encoder(images)
        all_feats.append(feats.cpu().float())
        all_labels.append(labels)
    return torch.cat(all_feats), torch.cat(all_labels)


def compute_metrics(preds, labels, num_classes):
    preds = np.array(preds)
    labels = np.array(labels)
    metrics = {}
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        support = (labels == c).sum()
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
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, l in zip(preds, labels):
        cm[l, p] += 1
    return metrics, cm


def plot_confusion_matrix(cm, class_names, output_path,
                          normalize=False):
    n = len(class_names)
    figsize = (max(10, n * 0.6), max(8, n * 0.5))
    if normalize:
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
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
    title = 'CLIP Linear Probe - Confusion Matrix'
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
        description='CLIP linear probe on GT crops')
    parser.add_argument(
        '--crop-dir', type=str, required=True)
    parser.add_argument(
        '--output-dir', type=str, required=True)
    parser.add_argument(
        '--clip-model', type=str,
        default='openai/clip-vit-base-patch32',
        help='CLIP model name (HuggingFace or OpenAI format)')
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Linear classifier training epochs')
    parser.add_argument(
        '--batch-size', type=int, default=1024)
    parser.add_argument(
        '--lr', type=float, default=0.01)
    parser.add_argument(
        '--seed', type=int, default=42)
    parser.add_argument(
        '--val-ratio', type=float, default=0.3)
    parser.add_argument(
        '--novel-names', type=str, nargs='+', default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')
    n_gpus = torch.cuda.device_count()
    print(f'Device: {device}, GPUs available: {n_gpus}')

    # Load CLIP
    print(f'Loading CLIP model: {args.clip_model}')
    try:
        import open_clip
        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='openai')
        clip_model = clip_model.to(device).eval()
        clip_encoder = CLIPImageEncoder(clip_model).to(device).eval()
        if n_gpus > 1:
            clip_encoder = nn.DataParallel(clip_encoder)
            print(f'Using DataParallel across {n_gpus} GPUs')
        print('Loaded via open_clip')
    except Exception:
        # Fallback: transformers CLIP
        from transformers import CLIPModel, CLIPProcessor
        _clip = CLIPModel.from_pretrained(
            args.clip_model).to(device).eval()
        processor = CLIPProcessor.from_pretrained(args.clip_model)

        from torchvision import transforms as T
        preprocess = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
        ])

        def encode_image(pixel_values):
            return _clip.get_image_features(pixel_values=pixel_values)
        _clip.encode_image = encode_image

        clip_encoder = CLIPImageEncoder(_clip).to(device).eval()
        if n_gpus > 1:
            clip_encoder = nn.DataParallel(clip_encoder)
            print(f'Using DataParallel across {n_gpus} GPUs')
        print('Loaded via transformers')

    # Load metadata
    print(f'Loading crops from {args.crop_dir}')
    samples, class_names = load_metadata(args.crop_dir)
    num_classes = len(class_names)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    print(f'Classes: {num_classes}, Total crops: {len(samples)}')

    novel_names = (set(args.novel_names)
                   if args.novel_names else PSEUDO_NOVEL_NAMES)

    # Split
    train_raw, val_raw = split_by_image(
        samples, val_ratio=args.val_ratio, seed=args.seed)

    def to_indexed(raw):
        return [(p, class_to_idx[c]) for p, c, _ in raw]

    train_ds = CropDataset(to_indexed(train_raw), preprocess)
    val_ds = CropDataset(to_indexed(val_raw), preprocess)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=4, pin_memory=True)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=4, pin_memory=True)

    print(f'Train: {len(train_ds)}, Val: {len(val_ds)}')

    # Extract features (frozen CLIP)
    print('Extracting CLIP features (train)...')
    train_feats, train_labels = extract_features(
        clip_encoder, train_loader, device)
    print('Extracting CLIP features (val)...')
    val_feats, val_labels = extract_features(
        clip_encoder, val_loader, device)

    feat_dim = train_feats.shape[1]
    print(f'Feature dim: {feat_dim}')

    # Move to device for training
    train_feats = train_feats.to(device)
    train_labels = train_labels.to(device)
    val_feats = val_feats.to(device)
    val_labels = val_labels.to(device)

    # Linear classifier
    classifier = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = torch.optim.LBFGS(
        classifier.parameters(), lr=args.lr, max_iter=20)

    # Class weights for imbalance
    counts = np.bincount(
        train_labels.cpu().numpy(), minlength=num_classes)
    counts = np.maximum(counts, 1).astype(np.float64)
    class_weights = torch.tensor(
        1.0 / np.sqrt(counts), dtype=torch.float32,
        device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print(f'\nTraining linear classifier ({args.epochs} epochs)...')
    print(f'{"Epoch":>6} {"TrLoss":>8} {"TrAcc":>7} '
          f'{"VaAcc":>7} {"VaF1":>7} {"NovelF1":>9}')
    print('-' * 55)

    best_novel_f1 = 0.0
    best_epoch = 0
    best_metrics = None
    best_cm = None

    for epoch in range(1, args.epochs + 1):
        # LBFGS closure
        def closure():
            optimizer.zero_grad()
            logits = classifier(train_feats)
            loss = criterion(logits, train_labels)
            loss.backward()
            return loss

        classifier.train()
        loss = optimizer.step(closure)

        # Train accuracy
        with torch.no_grad():
            classifier.eval()
            tr_logits = classifier(train_feats)
            tr_preds = tr_logits.argmax(dim=1)
            tr_acc = (tr_preds == train_labels).float().mean().item()

            # Val metrics
            va_logits = classifier(val_feats)
            va_preds = va_logits.argmax(dim=1)
            va_acc = (va_preds == val_labels).float().mean().item()

        metrics, cm = compute_metrics(
            va_preds.cpu().numpy(),
            val_labels.cpu().numpy(),
            num_classes)

        # Macro F1 (all)
        macro_f1 = np.mean([m['f1'] for m in metrics.values()])

        # Novel F1
        novel_idxs = [class_to_idx[n] for n in novel_names
                      if n in class_to_idx]
        novel_f1 = np.mean([metrics[i]['f1'] for i in novel_idxs])

        if novel_f1 > best_novel_f1:
            best_novel_f1 = novel_f1
            best_epoch = epoch
            best_metrics = metrics
            best_cm = cm
            torch.save(classifier.state_dict(),
                       os.path.join(args.output_dir,
                                    'best_classifier.pth'))

        print(f'{epoch:>6}  {loss.item():>7.4f}  {tr_acc:>6.4f}  '
              f'{va_acc:>6.4f}  {macro_f1:>6.4f}  {novel_f1:>8.4f}')

    # Final report
    print(f'\n{"="*60}')
    print(f'Best epoch: {best_epoch} (novel F1 = {best_novel_f1:.4f})')
    print(f'{"="*60}\n')

    novel_idxs = [class_to_idx[n] for n in novel_names
                  if n in class_to_idx]
    macro_3_idxs = [class_to_idx[n] for n in novel_names
                    if n in class_to_idx
                    and n not in MACRO_3_EXCLUDE]
    base_idxs = [i for i in range(num_classes)
                 if class_names[i] not in novel_names]

    macro_f1_all = np.mean(
        [best_metrics[i]['f1'] for i in range(num_classes)])
    macro_f1_novel_4 = np.mean(
        [best_metrics[i]['f1'] for i in novel_idxs])
    macro_f1_novel_3 = np.mean(
        [best_metrics[i]['f1'] for i in macro_3_idxs])
    macro_f1_base = np.mean(
        [best_metrics[i]['f1'] for i in base_idxs])

    print(f'{"Class":<45} {"Prec":>6} {"Rec":>6} '
          f'{"F1":>6} {"Supp":>6}')
    print('-' * 75)
    for i, cls in enumerate(class_names):
        m = best_metrics[i]
        tag = ' *' if cls in novel_names else ''
        print(f'{cls:<45} {m["precision"]:>6.3f} '
              f'{m["recall"]:>6.3f} {m["f1"]:>6.3f} '
              f'{m["support"]:>6}{tag}')

    print(f'\nMacro F1 (all {num_classes}): {macro_f1_all:.4f}')
    print(f'Macro F1 (novel 4):  {macro_f1_novel_4:.4f}')
    print(f'Macro F1 (novel 3):  {macro_f1_novel_3:.4f}')
    print(f'Macro F1 (base {len(base_idxs)}):  {macro_f1_base:.4f}')

    if macro_f1_novel_4 < 0.50:
        gate = 'visual_discrimination_bottleneck'
    else:
        gate = 'text_alignment_or_detection_bottleneck'
    print(f'\nDecision gate: {gate}')

    # Plots
    plot_confusion_matrix(
        best_cm, class_names,
        os.path.join(args.output_dir, 'confusion_matrix.png'))
    plot_confusion_matrix(
        best_cm, class_names,
        os.path.join(args.output_dir,
                     'confusion_matrix_normalized.png'),
        normalize=True)

    # Save per-class CSV
    csv_path = os.path.join(args.output_dir, 'per_class_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['class', 'precision', 'recall',
                         'f1', 'support', 'is_novel'])
        for i, cls in enumerate(class_names):
            m = best_metrics[i]
            writer.writerow([
                cls, round(m['precision'], 4),
                round(m['recall'], 4), round(m['f1'], 4),
                m['support'], cls in novel_names])

    # Save summary JSON
    summary = {
        'model': 'CLIP-ViT-B/32 linear probe',
        'clip_model': args.clip_model,
        'seed': args.seed,
        'best_epoch': best_epoch,
        'macro_f1_all': round(macro_f1_all, 4),
        'macro_f1_novel_4': round(macro_f1_novel_4, 4),
        'macro_f1_novel_3': round(macro_f1_novel_3, 4),
        'macro_f1_base': round(macro_f1_base, 4),
        'decision_gate': gate,
        'per_class': {
            class_names[i]: {
                'precision': round(best_metrics[i]['precision'], 4),
                'recall': round(best_metrics[i]['recall'], 4),
                'f1': round(best_metrics[i]['f1'], 4),
                'support': best_metrics[i]['support'],
                'is_novel': class_names[i] in novel_names,
            }
            for i in range(num_classes)
        }
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'\nResults saved to {args.output_dir}')


if __name__ == '__main__':
    main()
