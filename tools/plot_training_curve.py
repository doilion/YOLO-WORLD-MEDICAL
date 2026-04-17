#!/usr/bin/env python3
"""Plot epoch vs Base mAP curve from mmengine training log.

Parses `coco/bbox_mAP:` values per epoch and produces a PNG.

Usage:
    python tools/plot_training_curve.py \\
        --log work_dirs/<exp>/<timestamp>/<timestamp>.log \\
        --output docs/figures/<name>.png \\
        --title "Experiment Name" \\
        --highlight-best
"""

import argparse
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LOG_PATTERN = re.compile(
    r'Epoch\(val\) \[(\d+)\].*?coco/bbox_mAP: ([\d.]+)')


def parse_log(log_path):
    """Return list of (epoch, mAP) sorted by epoch (keeps last if dup)."""
    pairs = {}
    with open(log_path, 'r') as f:
        for line in f:
            m = LOG_PATTERN.search(line)
            if m:
                epoch = int(m.group(1))
                mAP = float(m.group(2))
                pairs[epoch] = mAP
    return sorted(pairs.items())


def plot_curve(data, output_path, title, highlight_best):
    epochs = [e for e, _ in data]
    maps = [m * 100 for _, m in data]  # convert to %

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot(epochs, maps, marker='o', markersize=4,
            linewidth=1.5, color='#1f77b4', label='Base mAP')

    if highlight_best and maps:
        best_idx = max(range(len(maps)), key=lambda i: maps[i])
        best_epoch = epochs[best_idx]
        best_map = maps[best_idx]
        ax.axvline(best_epoch, color='red', linestyle='--',
                   linewidth=1, alpha=0.6)
        ax.annotate(
            f'best: epoch {best_epoch}\n{best_map:.2f}%',
            xy=(best_epoch, best_map),
            xytext=(best_epoch + 2, best_map + 1),
            fontsize=10, color='red',
            arrowprops=dict(arrowstyle='->', color='red', alpha=0.6))

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Base mAP (%)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f'Parsed {len(data)} epochs')
    if data:
        print(f'First: epoch {epochs[0]} = {maps[0]:.2f}%')
        print(f'Last:  epoch {epochs[-1]} = {maps[-1]:.2f}%')
        if highlight_best:
            print(f'Best:  epoch {best_epoch} = {best_map:.2f}%')
    print(f'Saved:  {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Plot mmengine training curve (epoch vs Base mAP)')
    parser.add_argument('--log', required=True,
                        help='mmengine training log path')
    parser.add_argument('--output', required=True,
                        help='Output PNG path')
    parser.add_argument('--title', default='Training Curve',
                        help='Plot title')
    parser.add_argument('--highlight-best', action='store_true',
                        help='Annotate best epoch')
    args = parser.parse_args()

    data = parse_log(args.log)
    if not data:
        raise SystemExit(f'No coco/bbox_mAP entries in {args.log}')
    plot_curve(data, args.output, args.title, args.highlight_best)


if __name__ == '__main__':
    main()
