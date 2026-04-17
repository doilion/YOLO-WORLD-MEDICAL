#!/usr/bin/env python3
"""Extract GT bounding box crops from COCO annotations.

Creates a directory of cropped cell images organized by class name,
plus metadata for downstream classifier training. Part of ROADMAP
Group 3 diagnostics (GT-crop classifier).

Input: One or more COCO JSON annotation files + image root.
Output: Organized crop directory + metadata CSV + stats JSON.

Usage:
    python tools/create_gt_crop_dataset.py \
        --ann-files annotations/test_pseudo_base.json \
                    annotations/test_pseudo_novel.json \
        --image-root /home1/liwenjie/TCT_NGC/ \
        --output-dir /home1/liwenjie/TCT_NGC/gt_crops/ \
        --padding 0.15 --num-workers 8
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from PIL import Image

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ywm_paths import get_data_root


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def compute_padded_crop(bbox, img_w, img_h, padding=0.15):
    """Compute padded crop region clamped to image bounds.

    Args:
        bbox: [x, y, w, h] in COCO format.
        img_w: Image width.
        img_h: Image height.
        padding: Fraction of bbox size to add as context.

    Returns:
        (x1, y1, x2, y2) absolute pixel coordinates.
    """
    x, y, w, h = bbox
    pad_w = w * padding
    pad_h = h * padding
    x1 = max(0, int(x - pad_w))
    y1 = max(0, int(y - pad_h))
    x2 = min(img_w, int(x + w + pad_w))
    y2 = min(img_h, int(y + h + pad_h))
    return x1, y1, x2, y2


def process_image(args):
    """Extract all crops from a single image.

    Args:
        args: (image_path, annotations, output_dir, padding,
               min_size) where annotations is a list of
               (ann_id, class_name, bbox).

    Returns:
        List of metadata dicts for each extracted crop.
    """
    image_path, annotations, output_dir, padding, min_size = args
    try:
        img = Image.open(image_path)
    except Exception as e:
        print(f'  [WARN] Cannot open {image_path}: {e}')
        return []

    img_w, img_h = img.size
    results = []

    for ann_id, class_name, bbox, image_id in annotations:
        bw, bh = bbox[2], bbox[3]
        if bw < min_size or bh < min_size:
            continue

        x1, y1, x2, y2 = compute_padded_crop(
            bbox, img_w, img_h, padding)
        crop = img.crop((x1, y1, x2, y2))

        safe_name = class_name.replace('/', '_').replace(' ', '_')
        class_dir = os.path.join(output_dir, 'images', safe_name)
        os.makedirs(class_dir, exist_ok=True)

        crop_path = os.path.join(
            class_dir, f'{ann_id:08d}.jpg')
        crop.save(crop_path, quality=95)

        results.append({
            'ann_id': ann_id,
            'image_id': image_id,
            'class_name': class_name,
            'orig_bbox': bbox,
            'padded_crop': [x1, y1, x2, y2],
            'crop_w': x2 - x1,
            'crop_h': y2 - y1,
            'crop_path': os.path.relpath(
                crop_path, output_dir),
        })

    img.close()
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Extract GT bbox crops from COCO annotations')
    parser.add_argument(
        '--ann-files', type=str, nargs='+', required=True,
        help='COCO JSON annotation files')
    parser.add_argument(
        '--image-root', type=str, default=None,
        help='Image root directory (auto-detected if omitted)')
    parser.add_argument(
        '--output-dir', type=str,
        default=None,
        help='Output directory for crops')
    parser.add_argument(
        '--padding', type=float, default=0.15,
        help='Bbox padding fraction (default: 0.15)')
    parser.add_argument(
        '--min-size', type=int, default=20,
        help='Skip bboxes smaller than this (pixels)')
    parser.add_argument(
        '--num-workers', type=int, default=8,
        help='Number of parallel workers')
    args = parser.parse_args()

    if args.image_root is None:
        args.image_root = get_data_root()
    if args.output_dir is None:
        args.output_dir = os.path.join(
            get_data_root(), 'gt_crops')

    print(f'Image root: {args.image_root}')
    print(f'Output dir: {args.output_dir}')
    print(f'Padding: {args.padding}')
    print(f'Min size: {args.min_size}px')
    print(f'Workers: {args.num_workers}')
    print()

    # Load and merge annotations from all files
    # Use class NAME as canonical key (different files may
    # have different category_id mappings)
    all_images = {}       # image_id -> image_info
    all_annotations = []  # (ann_id, class_name, bbox, image_id)
    global_ann_id = 0

    for ann_file in args.ann_files:
        print(f'Loading {ann_file}...')
        data = load_json(ann_file)

        cat_id_to_name = {
            c['id']: c['name'] for c in data['categories']}
        img_id_map = {
            img['id']: img for img in data['images']}

        for ann in data['annotations']:
            cat_name = cat_id_to_name.get(ann['category_id'])
            if cat_name is None:
                continue
            img_info = img_id_map.get(ann['image_id'])
            if img_info is None:
                continue

            # Use global ann_id to avoid collisions
            global_ann_id += 1
            all_annotations.append((
                global_ann_id,
                cat_name,
                ann['bbox'],
                ann['image_id'],
            ))

            # Store image info with source file prefix
            # to handle potential image_id collisions
            img_key = (ann_file, ann['image_id'])
            if img_key not in all_images:
                all_images[img_key] = img_info

    print(f'\nTotal annotations: {len(all_annotations)}')
    print(f'Total unique images: {len(all_images)}')

    # Group annotations by image for efficient loading
    img_key_to_anns = defaultdict(list)
    for ann_id, cat_name, bbox, image_id in all_annotations:
        # Find matching image key
        for key, info in all_images.items():
            if info['id'] == image_id and key[1] == image_id:
                img_key_to_anns[key].append(
                    (ann_id, cat_name, bbox, image_id))
                break

    # Build work items
    os.makedirs(args.output_dir, exist_ok=True)
    work_items = []
    for img_key, anns in img_key_to_anns.items():
        img_info = all_images[img_key]
        file_name = img_info['file_name']
        img_path = os.path.join(args.image_root, file_name)
        work_items.append((
            img_path, anns, args.output_dir,
            args.padding, args.min_size))

    print(f'Images to process: {len(work_items)}')
    print()

    # Extract crops with multiprocessing
    all_metadata = []
    completed = 0
    total = len(work_items)

    with ProcessPoolExecutor(
            max_workers=args.num_workers) as executor:
        futures = {
            executor.submit(process_image, item): item
            for item in work_items}

        for future in as_completed(futures):
            results = future.result()
            all_metadata.extend(results)
            completed += 1
            if completed % 500 == 0 or completed == total:
                print(
                    f'  Progress: {completed}/{total} images, '
                    f'{len(all_metadata)} crops')

    # Save metadata CSV
    csv_path = os.path.join(args.output_dir, 'metadata.csv')
    fieldnames = [
        'ann_id', 'image_id', 'class_name',
        'crop_w', 'crop_h', 'crop_path']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in sorted(all_metadata, key=lambda x: x['ann_id']):
            writer.writerow({k: m[k] for k in fieldnames})
    print(f'\nSaved metadata: {csv_path}')

    # Compute and save stats
    class_counts = defaultdict(int)
    class_sizes = defaultdict(list)
    for m in all_metadata:
        cn = m['class_name']
        class_counts[cn] += 1
        class_sizes[cn].append((m['crop_w'], m['crop_h']))

    stats = {
        'total_crops': len(all_metadata),
        'num_classes': len(class_counts),
        'per_class': {}
    }
    for cn in sorted(class_counts.keys()):
        sizes = class_sizes[cn]
        mean_w = sum(s[0] for s in sizes) / len(sizes)
        mean_h = sum(s[1] for s in sizes) / len(sizes)
        stats['per_class'][cn] = {
            'count': class_counts[cn],
            'mean_crop_size': [round(mean_w, 1),
                               round(mean_h, 1)],
        }

    stats_path = os.path.join(args.output_dir, 'stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f'Saved stats: {stats_path}')

    # Print summary
    print(f'\n{"=" * 60}')
    print(f'GT Crop Dataset Summary')
    print(f'{"=" * 60}')
    print(f'Total crops: {len(all_metadata)}')
    print(f'Classes: {len(class_counts)}')
    print()
    print(f'{"Class":<45} {"Count":>6}  '
          f'{"Mean W":>6} {"Mean H":>6}')
    print('-' * 70)
    for cn in sorted(class_counts.keys()):
        s = stats['per_class'][cn]
        mw, mh = s['mean_crop_size']
        print(f'{cn:<45} {s["count"]:>6}  '
              f'{mw:>6.0f} {mh:>6.0f}')


if __name__ == '__main__':
    main()
