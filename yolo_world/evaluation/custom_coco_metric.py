# Copyright (c) OpenMMLab. All rights reserved.
import datetime
import itertools
import os.path as osp
import tempfile
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from mmdet.evaluation import CocoMetric
from mmengine.fileio import dump, get_local_path, load
from mmengine.logging import MMLogger

from mmdet.datasets.api_wrappers import COCO, COCOeval
from mmdet.registry import METRICS


@METRICS.register_module()
class CustomCocoMetric(CocoMetric):
    def __init__(self, base_class_ids=None, novel_class_ids=None, print_per_class_ap=True, **kwargs):
        super().__init__(**kwargs)
        self.base_class_ids = base_class_ids
        self.novel_class_ids = novel_class_ids
        self.print_per_class_ap = print_per_class_ap
        self.coco_evals = {}  # 保存评估对象

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger = MMLogger.get_current_instance()

        # 分离真实标注和预测结果
        gts, preds = zip(*results)

        # 临时目录处理（原始代码保持不变）
        tmp_dir = None
        if self.outfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            outfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            outfile_prefix = self.outfile_prefix

        # 初始化 COCO API
        if self._coco_api is None:
            logger.info('Converting ground truth to coco format...')
            coco_json_path = self.gt_to_coco_json(gt_dicts=gts, outfile_prefix=outfile_prefix)
            self._coco_api = COCO(coco_json_path)

        # 获取类别 ID
        if self.cat_ids is None:
            self.cat_ids = self._coco_api.get_cat_ids(cat_names=self.dataset_meta['classes'])
        if self.img_ids is None:
            self.img_ids = self._coco_api.get_img_ids()

        # 打印类别信息，帮助调试
        if self.print_per_class_ap:
            logger.info("类别 ID 映射:")
            for i, cls_name in enumerate(self.dataset_meta['classes']):
                cat_id = self.cat_ids[i] if i < len(self.cat_ids) else None
                logger.info(f"类别名称: {cls_name}, 索引: {i}, COCO ID: {cat_id}")

        # 转换预测结果为 COCO 格式
        result_files = self.results2json(preds, outfile_prefix)

        eval_results = OrderedDict()
        if self.format_only:
            logger.info('results are saved in ' f'{osp.dirname(outfile_prefix)}')
            return eval_results

        # 对每种指标执行评估
        for metric in self.metrics:
            logger.info(f'Evaluating {metric}...')

            # 快速评估召回率
            if metric == 'proposal_fast':
                ar = self.fast_eval_recall(
                    preds, self.proposal_nums, self.iou_thrs, logger=logger)
                log_msg = []
                for i, num in enumerate(self.proposal_nums):
                    eval_results[f'AR@{num}'] = ar[i]
                    log_msg.append(f'\nAR@{num}\t{ar[i]:.4f}')
                log_msg = ''.join(log_msg)
                logger.info(log_msg)
                continue

            # 常规评估
            iou_type = 'bbox' if metric == 'proposal' else metric
            if metric not in result_files:
                raise KeyError(f'{metric} is not in results')
            try:
                predictions = load(result_files[metric])
                coco_dt = self._coco_api.loadRes(predictions)

                # 创建评估器
                coco_eval = COCOeval(self._coco_api, coco_dt, iou_type)
                coco_eval.params.catIds = self.cat_ids
                coco_eval.params.imgIds = self.img_ids
                coco_eval.params.maxDets = list(self.proposal_nums)
                coco_eval.params.iouThrs = self.iou_thrs

                # 执行评估
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

                # 保存评估对象，用于后续计算类别组 AP
                self.coco_evals[metric] = coco_eval

                # 如果需要打印每个类别的 AP
                if self.print_per_class_ap:
                    precisions = coco_eval.eval['precision']
                    logger.info("\n每个类别的 AP:")

                    ap_per_class = []
                    for idx, cat_id in enumerate(self.cat_ids):
                        # 获取类别名称
                        class_name = self.dataset_meta['classes'][idx]

                        # 计算 AP
                        precision = precisions[:, :, idx, 0, -1]  # 所有 IoU 阈值
                        precision = precision[precision > -1]
                        ap = np.mean(precision) if precision.size else 0.0

                        # 计算 AP50
                        precision_50 = precisions[0, :, idx, 0, -1]  # IoU=0.5
                        precision_50 = precision_50[precision_50 > -1]
                        ap_50 = np.mean(precision_50) if precision_50.size else 0.0

                        # 记录并打印
                        ap_per_class.append((class_name, cat_id, ap, ap_50))
                        logger.info(f"类别: {class_name}, ID: {cat_id}, AP: {ap:.4f}, AP50: {ap_50:.4f}")

                # 计算 base 类别的 AP
                if self.base_class_ids:
                    base_ap = self._calculate_group_ap(precisions, self.base_class_ids)
                    eval_results[f'{metric}_mAP_base'] = float(f'{base_ap:.4f}')
                    logger.info(f'{metric}_mAP_base: {base_ap:.4f}')

                # 计算 novel 类别的 AP
                if self.novel_class_ids:
                    novel_ap = self._calculate_group_ap(precisions, self.novel_class_ids)
                    eval_results[f'{metric}_mAP_novel'] = float(f'{novel_ap:.4f}')
                    logger.info(f'{metric}_mAP_novel: {novel_ap:.4f}')

                # 收集标准指标
                stats = coco_eval.stats
                if self.classwise:  # 计算每个类别的指标
                    # 计算每个类别的AP
                    ap = coco_eval.eval['precision'][:, :, :, 0, -1]
                    ap = ap[ap > -1]
                    ap = ap.mean(axis=0) if ap.size else np.zeros(len(self.cat_ids))
                    for i, cat_id in enumerate(self.cat_ids):
                        eval_results[f'{metric}_{cat_id}_AP'] = float(f'{ap[i]:.4f}')

                # 计算mAP
                if len(stats) == 12:
                    eval_results[f'{metric}_mAP'] = float(f'{stats[0]:.4f}')
                    eval_results[f'{metric}_mAP_50'] = float(f'{stats[1]:.4f}')
                    eval_results[f'{metric}_mAP_75'] = float(f'{stats[2]:.4f}')
                    eval_results[f'{metric}_mAP_s'] = float(f'{stats[3]:.4f}')
                    eval_results[f'{metric}_mAP_m'] = float(f'{stats[4]:.4f}')
                    eval_results[f'{metric}_mAP_l'] = float(f'{stats[5]:.4f}')
                    eval_results[f'{metric}_AR@100'] = float(f'{stats[6]:.4f}')
                    eval_results[f'{metric}_AR@300'] = float(f'{stats[7]:.4f}')
                    eval_results[f'{metric}_AR@1000'] = float(f'{stats[8]:.4f}')
                    eval_results[f'{metric}_AR_s@1000'] = float(f'{stats[9]:.4f}')
                    eval_results[f'{metric}_AR_m@1000'] = float(f'{stats[10]:.4f}')
                    eval_results[f'{metric}_AR_l@1000'] = float(f'{stats[11]:.4f}')
                elif len(stats) == 10:
                    eval_results[f'{metric}_mAP'] = float(f'{stats[0]:.4f}')
                    eval_results[f'{metric}_mAP_50'] = float(f'{stats[1]:.4f}')
                    eval_results[f'{metric}_mAP_75'] = float(f'{stats[2]:.4f}')
                    eval_results[f'{metric}_mAP_s'] = float(f'{stats[3]:.4f}')
                    eval_results[f'{metric}_mAP_m'] = float(f'{stats[4]:.4f}')
                    eval_results[f'{metric}_mAP_l'] = float(f'{stats[5]:.4f}')
                    eval_results[f'{metric}_AR@100'] = float(f'{stats[6]:.4f}')
                    eval_results[f'{metric}_AR@300'] = float(f'{stats[7]:.4f}')
                    eval_results[f'{metric}_AR@1000'] = float(f'{stats[8]:.4f}')
                    eval_results[f'{metric}_AR_s@1000'] = float(f'{stats[9]:.4f}')

            except IndexError:
                logger.error('The testing results of the whole dataset is empty.')
                break

        if tmp_dir is not None:
            tmp_dir.cleanup()

        return eval_results

    def _calculate_group_ap(self, precisions, class_ids):
        """计算指定类别组的 AP"""
        # 将 class_ids 转换为评估中的索引位置
        cat_id_to_index = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}

        class_indices = []
        missing_classes = []

        for cat_id in class_ids:
            if cat_id in cat_id_to_index:
                class_indices.append(cat_id_to_index[cat_id])
            else:
                missing_classes.append(cat_id)

        if missing_classes:
            logger = MMLogger.get_current_instance()
            logger.warning(f"无法找到以下类别 ID: {missing_classes}")

        if not class_indices:
            return 0.0

        # 计算指定类别的平均 AP
        aps = []
        for idx in class_indices:
            # 计算所有 IoU 阈值的平均
            precision = precisions[:, :, idx, 0, -1]
            precision = precision[precision > -1]
            ap = np.mean(precision) if precision.size else 0.0
            aps.append(ap)

        return np.mean(aps) if aps else 0.0 