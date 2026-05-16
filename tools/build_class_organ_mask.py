"""Build class×organ valid mask for organ-restricted inference / loss masking.

Given a COCO annotation file and the organ taxonomy, produce a mask file:

    {
        'class_names':   [str, ...]      # ordered as ann.categories (sorted by cat id)
        'class_ids':     [int, ...]      # COCO category_id
        'organ_names':   [str, ...]      # ordered as taxonomy.organs
        'organ_to_id':   {name -> int}
        'mask':          FloatTensor[C, O]  # mask[c, o] = 1 if class c belongs to organ o
    }

Cervical convention: in TCT_NGC_old v2 annotations the cervical classes have no
'Organ-' prefix (legacy from CCD-only origin). Any class name that does not
match one of the taxonomy's `prefix_to_organ` keys falls through to "Cervical"
(configurable via --fallback-organ; pass an empty string to disable fallback).

Example:
    python tools/build_class_organ_mask.py \\
        --ann /home1/liwenjie/TCT_NGC_old/annotations/test_base_v2.json \\
        --taxonomy data/text/tct_ngc_organ_taxonomy.json \\
        --out data/text/tct_ngc_class_organ_mask_base_v2.pt

    python tools/build_class_organ_mask.py \\
        --ann /home1/liwenjie/TCT_NGC_old/annotations/test_novel_v2.json \\
        --taxonomy data/text/tct_ngc_organ_taxonomy.json \\
        --out data/text/tct_ngc_class_organ_mask_novel_v2.pt
"""
import argparse
import json
from pathlib import Path

import torch


def classify(name: str, prefix_to_organ: dict, fallback: str) -> str:
    for pref, organ in prefix_to_organ.items():
        if name.startswith(pref):
            return organ
    if fallback:
        return fallback
    raise ValueError(f'class {name!r} matches no prefix and fallback is disabled')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ann', required=True, type=Path,
                   help='COCO ann file (only categories field is read)')
    p.add_argument('--taxonomy', required=True, type=Path,
                   help='organ taxonomy JSON (data/text/tct_ngc_organ_taxonomy.json)')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--fallback-organ', default='Cervical',
                   help='organ name for classes that match no prefix '
                        '(default: Cervical for TCT_NGC_old bare names; '
                        'pass empty string to disable fallback)')
    args = p.parse_args()

    ann = json.loads(args.ann.read_text())
    tax = json.loads(args.taxonomy.read_text())

    organs = tax['organs']
    organ_to_id = tax['organ_to_id']
    prefix_to_organ = tax['prefix_to_organ']
    O = len(organs)

    if args.fallback_organ and args.fallback_organ not in organ_to_id:
        raise SystemExit(
            f'fallback organ {args.fallback_organ!r} not in taxonomy organs '
            f'{list(organ_to_id)}')

    sorted_cats = sorted(ann['categories'], key=lambda c: c['id'])
    class_names = [c['name'] for c in sorted_cats]
    class_ids = [c['id'] for c in sorted_cats]
    C = len(class_names)

    mask = torch.zeros(C, O, dtype=torch.float32)
    class_to_organ = []
    for i, name in enumerate(class_names):
        organ = classify(name, prefix_to_organ, args.fallback_organ)
        oid = organ_to_id[organ]
        mask[i, oid] = 1.0
        class_to_organ.append(organ)

    assert torch.all(mask.sum(dim=1) == 1.0), \
        'each class must map to exactly one organ'

    out = {
        'class_names': class_names,
        'class_ids': class_ids,
        'organ_names': organs,
        'organ_to_id': organ_to_id,
        'mask': mask,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)

    print(f'saved: {args.out}')
    print(f'  C={C} classes  O={O} organs  shape={tuple(mask.shape)}')
    per_organ = mask.sum(dim=0).int().tolist()
    for name, n in zip(organs, per_organ):
        print(f'  {name:24s}  {n} classes')
    print('class -> organ:')
    for name, organ in zip(class_names, class_to_organ):
        print(f'  {name:50s} -> {organ}')


if __name__ == '__main__':
    main()
