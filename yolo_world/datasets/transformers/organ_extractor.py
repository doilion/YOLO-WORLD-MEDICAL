"""Pipeline transform that attaches a clinical-known organ_id to each sample.

Motivation matches WeDetect / yoloe's domain prior: a medical patch arrives
with its tissue already known (clinician chose the specimen), so the detector
only needs to choose among the few classes belonging to that organ.

Unlike WeDetect (path-segment parse) or yoloe (filename prefix parse), the
TCT_NGC_old image paths are anonymous ("images/train/00000000.jpg"), so we
derive organ_id from the sample's GT class labels via a class -> organ table
loaded directly from the mask .pt file (the same file the head uses). This
is valid because TCT_NGC_old is single-organ-per-image (verified: 0 / 69590
train images contain multi-organ GT).

For inference deployment without GT, the caller can pre-populate
`results['organ_id']` or rely on a path-segment containing an organ name;
both paths are tried before the GT-derive fallback.

Adds:
    results['organ_id']:   int in [0, num_organs)
    results['organ_name']: str

PackDetInputs.meta_keys must include both for them to reach
data_sample.metainfo. Example config snippet:

    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'pad_param', 'organ_id', 'organ_name'))
"""
import json
from pathlib import Path
from typing import List, Optional

import torch
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class OrganExtractor:
    """Attach organ_id / organ_name to results from a class-organ mask.

    Resolution order (first hit wins):
        1. ``results['organ_id']`` already set by an upstream transform/loader.
        2. Path-segment parse of ``results['img_path']``, if any segment matches
           an organ name with spaces replaced by underscores (e.g.
           ``respiratory_tract``). This covers yoloe-style filename conventions.
        3. Derive from ``results['gt_bboxes_labels']``: each label is a
           dataset-class index, looked up through the mask's argmax to recover
           the organ id. Single-organ-per-image is asserted.

    Args:
        class_organ_mask_path: path to mask .pt produced by
            ``tools/build_class_organ_mask.py`` (carries ``mask`` [C, O],
            ``class_names``, ``organ_names``). The transform reads its
            class->organ table from this file, so it stays consistent with
            the mask loaded by ``YOLOWorldHead`` and ``OrganRestrictedCocoMetric``
            — the three components must reference the same .pt.
        taxonomy_path: optional path to ``tct_ngc_organ_taxonomy.json``. Only
            used when ``class_organ_mask_path`` is None *and* the caller
            pre-sets ``results['organ_id']`` or relies on path-segment parsing
            (i.e. only ``organ_names`` is needed). When the GT-derive fallback
            is needed, ``class_organ_mask_path`` is required.
        strict: if True (default), raise on any failure. If False, write
            ``organ_id=-1`` and ``organ_name=''`` and continue.
    """

    def __init__(self,
                 class_organ_mask_path: Optional[str] = None,
                 taxonomy_path: Optional[str] = None,
                 strict: bool = True):
        if class_organ_mask_path is None and taxonomy_path is None:
            raise ValueError(
                'OrganExtractor: pass at least one of class_organ_mask_path '
                'or taxonomy_path so the organ_name list can be resolved.')

        # Class -> organ_id table (None if mask not given; GT-derive then fails).
        self._class_to_organ_id: Optional[List[int]] = None
        self._mask_class_names: Optional[List[str]] = None
        if class_organ_mask_path is not None:
            pkg = torch.load(class_organ_mask_path, map_location='cpu',
                             weights_only=False)
            mask: torch.Tensor = pkg['mask']                # [C, O] {0, 1}
            row_sums = mask.sum(dim=1)
            if not torch.all(row_sums == 1.0):
                raise ValueError(
                    f'OrganExtractor: mask {class_organ_mask_path} has rows '
                    f'that do not sum to 1; each class must map to exactly '
                    f'one organ.')
            self._class_to_organ_id = mask.argmax(dim=1).tolist()
            self._mask_class_names = list(pkg['class_names'])
            self.organs: List[str] = list(pkg['organ_names'])
            self.organ_to_id = {n: i for i, n in enumerate(self.organs)}
        else:
            tax = json.loads(Path(taxonomy_path).read_text())
            self.organs = list(tax['organs'])
            self.organ_to_id = dict(tax['organ_to_id'])

        self.strict = strict

        # Path-segment fallback: {underscored_name: canonical_organ}
        self._segment_to_organ = {
            organ.replace(' ', '_'): organ for organ in self.organs
        }

    def _fail(self, msg: str, results: dict) -> dict:
        if self.strict:
            raise ValueError(f'OrganExtractor: {msg}')
        results['organ_id'] = -1
        results['organ_name'] = ''
        return results

    def __call__(self, results: dict) -> dict:
        # 1) Already set upstream -> normalize organ_name and return.
        # Reject bool explicitly (int(True)==1 would silently map to organ 1).
        preset = results.get('organ_id')
        if preset is not None and not isinstance(preset, bool) \
                and int(preset) >= 0:
            oid = int(preset)
            results['organ_id'] = oid
            results['organ_name'] = (
                self.organs[oid] if 0 <= oid < len(self.organs) else '')
            return results

        # 2) Path-segment parse.
        img_path = results.get('img_path') or results.get('filename')
        if img_path is not None:
            for seg in str(img_path).split('/'):
                if seg in self._segment_to_organ:
                    organ = self._segment_to_organ[seg]
                    results['organ_id'] = self.organ_to_id[organ]
                    results['organ_name'] = organ
                    return results

        # 3) Derive from gt_bboxes_labels via class -> organ table.
        if self._class_to_organ_id is None:
            return self._fail(
                f'no organ_id, no organ segment in path ({img_path!r}), and '
                f'no class_organ_mask_path was given so the GT-derive '
                f'fallback is unavailable.', results)

        labels = results.get('gt_bboxes_labels')
        if labels is None:
            return self._fail(
                f'no organ_id, no organ segment in path ({img_path!r}), and '
                f'no gt_bboxes_labels available (make sure LoadAnnotations '
                f'runs before OrganExtractor in the pipeline).', results)
        if len(labels) == 0:
            return self._fail(
                f'image {img_path!r} has zero GT annotations; cannot derive '
                f'organ_id. Pre-populate results["organ_id"] in the loader '
                f'or pass strict=False.', results)

        table = self._class_to_organ_id
        organ_ids = set()
        for lab in labels:
            lab = int(lab)
            if not (0 <= lab < len(table)):
                return self._fail(
                    f'label index {lab} out of range [0, {len(table)}); '
                    f'mask classes likely do not match dataset classes. '
                    f'Regenerate the mask against this ann file.', results)
            organ_ids.add(table[lab])
        if len(organ_ids) > 1:
            return self._fail(
                f'image {img_path!r} has GT from multiple organs '
                f'{sorted(organ_ids)}; OrganExtractor assumes '
                f'single-organ-per-image.', results)
        oid = organ_ids.pop()
        results['organ_id'] = oid
        results['organ_name'] = self.organs[oid]
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'organs={self.organs}, '
                f'gt_derive={"on" if self._class_to_organ_id else "off"}, '
                f'strict={self.strict})')
