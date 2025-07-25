# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Union

import torch
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmengine.structures import BaseDataElement

from mmyolo.registry import MODELS

CastData = Union[tuple, dict, BaseDataElement, torch.Tensor, list, bytes, str,
                 None]


@MODELS.register_module()
class YOLOWDetDataPreprocessor(DetDataPreprocessor):
    """重写collate_fn以加快训练速度。

    注意：必须与 `mmyolo.datasets.utils.yolow_collate` 一起使用
    """

    def __init__(self, *args, non_blocking: Optional[bool] = True, **kwargs):
        # 初始化，设置non_blocking参数以提升数据传输效率
        super().__init__(*args, non_blocking=non_blocking, **kwargs)

    def forward(self, data: dict, training: bool = False) -> dict:
        """基于 ``DetDataPreprocessor`` 实现归一化、填充和bgr2rgb通道转换。

        参数:
            data (dict): 从dataloader采样的数据。
            training (bool): 是否启用训练时增强。

        返回:
            dict: 与模型输入格式一致的数据。
        """
        if not training:
            # 非训练阶段，直接调用父类的forward方法
            return super().forward(data, training)

        # 数据类型转换
        data = self.cast_data(data)
        inputs, data_samples = data['inputs'], data['data_samples']
        assert isinstance(data['data_samples'], dict)

        # TODO: 支持多尺度训练
        # 通道转换（如BGR转RGB），仅当输入为3通道时进行
        if self._channel_conversion and inputs.shape[1] == 3:
            inputs = inputs[:, [2, 1, 0], ...]
        # 图像归一化
        if self._enable_normalize:
            inputs = (inputs - self.mean) / self.std

        # 批量增强（如MixUp、Mosaic等）
        if self.batch_augments is not None:
            for batch_aug in self.batch_augments:
                inputs, data_samples = batch_aug(inputs, data_samples)

        # 构造img_metas，记录每张图片的输入shape
        img_metas = [{'batch_input_shape': inputs.shape[2:]}] * len(inputs)
        data_samples_output = {
            'bboxes_labels': data_samples['bboxes_labels'],
            'texts': data_samples['texts'],
            'img_metas': img_metas
        }
        # 如果有mask信息，则加入输出
        if 'masks' in data_samples:
            data_samples_output['masks'] = data_samples['masks']
        # 如果有is_detection标志，则加入输出
        if 'is_detection' in data_samples:
            data_samples_output['is_detection'] = data_samples['is_detection']

        # 返回处理后的inputs和data_samples
        return {'inputs': inputs, 'data_samples': data_samples_output}
