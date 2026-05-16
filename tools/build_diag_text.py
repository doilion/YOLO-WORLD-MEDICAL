"""Generate a text-prompt JSON for the open-vocabulary text encoder from
the organ taxonomy + a COCO ann file.

Output format matches the existing data/text/tct_ngc_novel_*.json
convention: list[list[str]] aligned to the ann's categories (sorted by id).
Each inner list is one or more phrasings for that class; by default a single
phrasing is emitted. Pass --multi to emit multiple phrasings per class.

Example:
    # base 30 with one PSC/TIS/Bethesda/Paris phrasing per class
    python tools/build_diag_text.py \\
        --ann /home1/liwenjie/TCT_NGC/annotations/instances_test_base_clean_dev30.json \\
        --taxonomy data/text/tct_ngc_organ_taxonomy.json \\
        --out data/text/tct_ngc_dev30_diag_classes.json

    # novel 9
    python tools/build_diag_text.py \\
        --ann /home1/liwenjie/TCT_NGC/annotations/instances_test_novel_merged_9.json \\
        --taxonomy data/text/tct_ngc_organ_taxonomy.json \\
        --out data/text/tct_ngc_novel9_diag_classes.json

    # both class name and the diag description as alternative phrasings
    python tools/build_diag_text.py ... --multi
"""
import argparse
import json
from pathlib import Path


PHRASE_FIELDS = {
    'diag_raw':    'long human-readable description (default)',
    'diag_full':   'compact form "PSC II Negative"',
    'diag_entity': 'short entity/lesion noun phrase',
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ann', required=True, type=Path,
                   help='COCO ann file (only categories field is read)')
    p.add_argument('--taxonomy', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--phrase', default='diag_raw', choices=list(PHRASE_FIELDS),
                   help='primary phrasing field; '
                        + ' / '.join(f'{k}: {v}' for k, v in PHRASE_FIELDS.items()))
    p.add_argument('--multi', action='store_true',
                   help='also include the raw class name as a second phrasing')
    args = p.parse_args()

    ann = json.loads(args.ann.read_text())
    tax = json.loads(args.taxonomy.read_text())
    desc = tax['class_descriptions']

    sorted_cats = sorted(ann['categories'], key=lambda c: c['id'])
    out = []
    missing = []
    for cat in sorted_cats:
        name = cat['name']
        if name not in desc:
            missing.append(name)
            continue
        primary = desc[name][args.phrase]
        if args.multi:
            out.append([primary, name])
        else:
            out.append([primary])

    if missing:
        raise SystemExit(
            f'taxonomy missing class_descriptions entries for:\n  '
            + '\n  '.join(missing))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f'saved: {args.out}  ({len(out)} entries)')
    print(f'  phrase={args.phrase}  multi={args.multi}')
    for cat, phr in zip(sorted_cats, out):
        print(f'  {cat["id"]:3d}  {cat["name"]:50s} -> {phr[0]!r}')


if __name__ == '__main__':
    main()
