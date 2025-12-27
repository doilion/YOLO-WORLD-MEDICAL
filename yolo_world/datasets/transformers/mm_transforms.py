# Copyright (c) Tencent Inc. All rights reserved.
import json
import random
from typing import Tuple

import numpy as np
from mmyolo.registry import TRANSFORMS

@TRANSFORMS.register_module()
class RandomLoadText:
    """随机加载文本转换器
    1. 加载类别文本描述
    2. 随机选择正负样本类别
    3. 生成用于训练的文本描述列表
    4. 重映射标签以匹配选择的类别
    """
    def __init__(self,
                 text_path: str = None,
                 prompt_format: str = '{}',
                 num_neg_samples: Tuple[int, int] = (80, 80),
                 max_num_samples: int = 80,
                 padding_to_max: bool = False,
                 padding_value: str = '') -> None: 
        self.prompt_format = prompt_format  # 保存提示格式模板
        self.num_neg_samples = num_neg_samples  # 保存负样本数量范围
        self.max_num_samples = max_num_samples  # 保存最大样本数
        self.padding_to_max = padding_to_max  # 是否需要填充
        self.padding_value = padding_value  # 填充值

        # 如果提供了文本路径，加载类别文本描述
        if text_path is not None:
            with open(text_path, 'r') as f:
                self.class_texts = json.load(f)

    def __call__(self, results: dict) -> dict:
        """处理输入数据

        Args:
            results (dict): 包含图像和标注信息的字典

        Returns:
            dict: 处理后的数据字典，添加了文本信息

        Raises:
            ValueError: 当没有有效的标签信息时抛出
        """
        assert 'texts' in results or hasattr(self, 'class_texts'), (
            'No texts found in results.')

        # 从结果中获取类别文本，如果没有则使用初始化时加载的类别文本 [('text1'),('text2')...]
        class_texts = results.get(
            'texts',
            getattr(self, 'class_texts', None))

        num_classes = len(class_texts)  # 类别总数

        # 确定标签字段名称
        if 'gt_labels' in results:
            gt_label_tag = 'gt_labels'
        elif 'gt_bboxes_labels' in results: # 实际上使用的是这个label的字段值
            gt_label_tag = 'gt_bboxes_labels'
        else:
            raise ValueError('No valid labels found in results.')

        # 获取正样本标签（图像中实际存在的类别）
        positive_labels = set(results[gt_label_tag])

        # 如果正样本超过最大样本数，随机选择部分正样本
        if len(positive_labels) > self.max_num_samples:
            positive_labels = set(random.sample(list(positive_labels),
                                                k=self.max_num_samples))

        # 计算需要的负样本数量（在指定范围内随机选择）
        num_neg_samples = min(
            min(num_classes, self.max_num_samples) - len(positive_labels),
            random.randint(*self.num_neg_samples))

        # 构建候选负样本列表（不在正样本中的类别）
        candidate_neg_labels = []
        for idx in range(num_classes):
            if idx not in positive_labels:
                candidate_neg_labels.append(idx)

        # 随机选择指定数量的负样本
        negative_labels = random.sample(
            candidate_neg_labels, k=num_neg_samples)

        # 合并正负样本并随机打乱顺序
        sampled_labels = list(positive_labels) + list(negative_labels)
        random.shuffle(sampled_labels)

        # 创建原始标签到新索引的映射
        label2ids = {label: i for i, label in enumerate(sampled_labels)}

        # 创建有效标签掩码（保留在选定类别中的框）
        gt_valid_mask = np.zeros(len(results['gt_bboxes']), dtype=bool)

        # 重映射标签并标记有效的边界框  在被选中中的类别里面正样本进行保留
        for idx, label in enumerate(results[gt_label_tag]):
            if label in label2ids:
                gt_valid_mask[idx] = True
                results[gt_label_tag][idx] = label2ids[label]

        # 根据掩码过滤边界框和标签
        results['gt_bboxes'] = results['gt_bboxes'][gt_valid_mask]
        results[gt_label_tag] = results[gt_label_tag][gt_valid_mask]

        # 如果存在实例信息，同样需要重映射标签  这里是不需要考虑的
        if 'instances' in results:
            retaged_instances = []
            for idx, inst in enumerate(results['instances']):
                label = inst['bbox_label']
                if label in label2ids:
                    inst['bbox_label'] = label2ids[label]
                    retaged_instances.append(inst)
            results['instances'] = retaged_instances

        # 为每个选定的类别生成文本描述
        texts = []
        for label in sampled_labels:
            # 获取当前类别的所有描述
            cls_caps = class_texts[label]
            assert len(cls_caps) > 0

            # 随机选择一个描述
            cap_id = random.randrange(len(cls_caps))
            # 使用提示格式包装描述
            sel_cls_cap = self.prompt_format.format(cls_caps[cap_id])
            texts.append(sel_cls_cap)

        # 如果需要填充到最大样本数
        if self.padding_to_max:
            num_valid_labels = len(positive_labels) + len(negative_labels)
            num_padding = self.max_num_samples - num_valid_labels
            if num_padding > 0:
                texts += [self.padding_value] * num_padding

        # 将生成的文本列表添加到结果中
        results['texts'] = texts
        
        return results


@TRANSFORMS.register_module()
class ALLLoadText:
    """加载所有的文本转换器  这里需要查看一下 不确定有没有问题 对于这一部分

    该类用于处理多模态目标检测中的文本部分，主要功能包括：
    1. 加载类别文本描述
    2. 随机选择正负样本类别
    3. 生成用于训练的文本描述列表
    4. 重映射标签以匹配选择的类别

    这是YOLO World中处理文本数据的关键部分，实现了图像与文本之间的关联。
    """
    def __init__(self,
                 text_path: str = None,  # 类别文本描述文件路径
                 prompt_format: str = '{}',  # 文本提示格式，用于包装类别描述
                 num_neg_samples: Tuple[int, int] = (80, 80),  # 负样本数量范围
                 max_num_samples: int = 80,  # 最大样本数
                 padding_to_max: bool = False,  # 是否填充到最大样本数
                 padding_value: str = '') -> None:  # 填充值
        self.prompt_format = prompt_format  # 保存提示格式模板
        self.num_neg_samples = num_neg_samples  # 保存负样本数量范围
        self.max_num_samples = max_num_samples  # 保存最大样本数
        self.padding_to_max = padding_to_max  # 是否需要填充
        self.padding_value = padding_value  # 填充值

        # 如果提供了文本路径，加载类别文本描述
        if text_path is not None:
            with open(text_path, 'r') as f:
                self.class_texts = json.load(f)

    def __call__(self, results: dict) -> dict:
        """处理输入数据

        Args:
            results (dict): 包含图像和标注信息的字典

        Returns:
            dict: 处理后的数据字典，添加了文本信息

        Raises:
            ValueError: 当没有有效的标签信息时抛出
        """
        # 确保能够获取到文本信息
        assert 'texts' in results or hasattr(self, 'class_texts'), (
            'No texts found in results.')

        # 从结果中获取类别文本，如果没有则使用初始化时加载的类别文本
        class_texts = results.get(
            'texts',
            getattr(self, 'class_texts', None))

        num_classes = len(class_texts)  # 类别总数

        # 确定标签字段名称
        if 'gt_labels' in results:
            gt_label_tag = 'gt_labels'
        elif 'gt_bboxes_labels' in results:
            gt_label_tag = 'gt_bboxes_labels'
        else:
            raise ValueError('No valid labels found in results.')

        # 获取正样本标签（图像中实际存在的类别）
        positive_labels = set(results[gt_label_tag])

        # 如果正样本超过最大样本数，随机选择部分正样本
        if len(positive_labels) > self.max_num_samples:
            positive_labels = set(random.sample(list(positive_labels),
                                                k=self.max_num_samples))

        # 计算需要的负样本数量（在指定范围内随机选择）
        num_neg_samples = min(
            min(num_classes, self.max_num_samples) - len(positive_labels),
            random.randint(*self.num_neg_samples))

        # 构建候选负样本列表（不在正样本中的类别）
        candidate_neg_labels = []
        for idx in range(num_classes):
            if idx not in positive_labels:
                candidate_neg_labels.append(idx)

        # 随机选择指定数量的负样本
        negative_labels = random.sample(
            candidate_neg_labels, k=num_neg_samples)

        # 合并正负样本并随机打乱顺序
        sampled_labels = list(positive_labels) + list(negative_labels)
        random.shuffle(sampled_labels)

        # 创建原始标签到新索引的映射
        label2ids = {label: i for i, label in enumerate(sampled_labels)}

        # 创建有效标签掩码（保留在选定类别中的框）
        gt_valid_mask = np.zeros(len(results['gt_bboxes']), dtype=bool)

        # 重映射标签并标记有效的边界框
        for idx, label in enumerate(results[gt_label_tag]):
            if label in label2ids:
                gt_valid_mask[idx] = True
                results[gt_label_tag][idx] = label2ids[label]

        # 根据掩码过滤边界框和标签
        results['gt_bboxes'] = results['gt_bboxes'][gt_valid_mask]
        results[gt_label_tag] = results[gt_label_tag][gt_valid_mask]

        # 如果存在实例信息，同样需要重映射标签
        if 'instances' in results:
            retaged_instances = []
            for idx, inst in enumerate(results['instances']):
                label = inst['bbox_label']
                if label in label2ids:
                    inst['bbox_label'] = label2ids[label]
                    retaged_instances.append(inst)
            results['instances'] = retaged_instances

        # 为每个选定的类别生成所有文本描述（二维数组）
        texts_2d = []

        for label in sampled_labels:
            # 获取当前类别的所有描述
            cls_caps = class_texts[label]
            assert len(cls_caps) > 0

            # 应用提示格式到所有描述
            formatted_caps = [self.prompt_format.format(cap) for cap in cls_caps]
            texts_2d.append(formatted_caps)

        # 如果需要填充到最大样本数
        if self.padding_to_max:
            num_valid_labels = len(sampled_labels)
            num_padding = self.max_num_samples - num_valid_labels
            if num_padding > 0:
                # 为每个填充类别添加一个空描述列表
                texts_2d.extend([[self.padding_value]] * num_padding)

        # 将生成的二维文本数组添加到结果中
        results['texts'] = texts_2d

        return results

@TRANSFORMS.register_module()
class LoadText:
    def __init__(self,
                 text_path: str = None,
                 prompt_format: str = '{}',
                 multi_prompt_flag: str = '/') -> None:
        self.prompt_format = prompt_format
        self.multi_prompt_flag = multi_prompt_flag
        if text_path is not None:
            with open(text_path, 'r') as f:
                self.class_texts = json.load(f)

    def __call__(self, results: dict) -> dict:
        assert 'texts' in results or hasattr(self, 'class_texts'), (
            'No texts found in results.')

        class_texts = results.get(
            'texts',
            getattr(self, 'class_texts', None))

        texts_2d = []
        for idx, cls_caps in enumerate(class_texts):
            assert len(cls_caps) > 0
            # 应用提示格式到当前类别的所有描述
            formatted_caps = [self.prompt_format.format(cap) for cap in cls_caps]
            texts_2d.append(formatted_caps)

        # 更新结果字典中的文本字段，保留2D结构
        results['texts'] = texts_2d # 这里修改了 保证这是2d的

        return results


@TRANSFORMS.register_module()
class HierarchicalRandomLoadText:
    """层次化随机加载文本转换器 - 用于训练

    处理结构化医学文本描述，每个类别有4种属性描述：
    - morphology: 细胞形态
    - nuclear: 细胞核特征
    - cytoplasm: 细胞质特征
    - key_features: 诊断关键特征

    与 RandomLoadText 的区别：
    - 每个类别保留全部 num_attr_types 个属性描述（不随机选择单个）
    - 输出格式: [[attr1, attr2, attr3, attr4], [attr1, ...], ...]
    """

    def __init__(self,
                 text_path: str = None,
                 num_attr_types: int = 4,
                 num_neg_samples: Tuple[int, int] = (80, 80),
                 max_num_samples: int = 80,
                 padding_to_max: bool = False,
                 padding_value: str = '') -> None:
        self.num_attr_types = num_attr_types
        self.num_neg_samples = num_neg_samples
        self.max_num_samples = max_num_samples
        self.padding_to_max = padding_to_max
        self.padding_value = padding_value

        if text_path is not None:
            with open(text_path, 'r') as f:
                self.class_texts = json.load(f)

    def __call__(self, results: dict) -> dict:
        """处理输入数据

        Args:
            results (dict): 包含图像和标注信息的字典

        Returns:
            dict: 处理后的数据字典，texts 为 [[4 attrs], [4 attrs], ...]
        """
        assert 'texts' in results or hasattr(self, 'class_texts'), (
            'No texts found in results.')

        class_texts = results.get(
            'texts',
            getattr(self, 'class_texts', None))

        num_classes = len(class_texts)

        # 确定标签字段名称
        if 'gt_labels' in results:
            gt_label_tag = 'gt_labels'
        elif 'gt_bboxes_labels' in results:
            gt_label_tag = 'gt_bboxes_labels'
        else:
            raise ValueError('No valid labels found in results.')

        # 获取正样本标签
        positive_labels = set(results[gt_label_tag])

        if len(positive_labels) > self.max_num_samples:
            positive_labels = set(random.sample(list(positive_labels),
                                                k=self.max_num_samples))

        # 计算负样本数量
        num_neg_samples = min(
            min(num_classes, self.max_num_samples) - len(positive_labels),
            random.randint(*self.num_neg_samples))

        # 构建负样本列表
        candidate_neg_labels = []
        for idx in range(num_classes):
            if idx not in positive_labels:
                candidate_neg_labels.append(idx)

        negative_labels = random.sample(
            candidate_neg_labels, k=num_neg_samples)

        # 合并并随机打乱
        sampled_labels = list(positive_labels) + list(negative_labels)
        random.shuffle(sampled_labels)

        # 创建标签映射
        label2ids = {label: i for i, label in enumerate(sampled_labels)}

        # 创建有效标签掩码
        gt_valid_mask = np.zeros(len(results['gt_bboxes']), dtype=bool)

        # 重映射标签
        for idx, label in enumerate(results[gt_label_tag]):
            if label in label2ids:
                gt_valid_mask[idx] = True
                results[gt_label_tag][idx] = label2ids[label]

        # 过滤边界框和标签
        results['gt_bboxes'] = results['gt_bboxes'][gt_valid_mask]
        results[gt_label_tag] = results[gt_label_tag][gt_valid_mask]

        # 处理实例信息
        if 'instances' in results:
            retaged_instances = []
            for idx, inst in enumerate(results['instances']):
                label = inst['bbox_label']
                if label in label2ids:
                    inst['bbox_label'] = label2ids[label]
                    retaged_instances.append(inst)
            results['instances'] = retaged_instances

        # 为每个选定的类别生成层次化文本描述
        texts = []
        for label in sampled_labels:
            cls_attrs = class_texts[label]

            # 确保有 num_attr_types 个属性
            if isinstance(cls_attrs, list) and len(cls_attrs) == self.num_attr_types:
                texts.append(cls_attrs)
            elif isinstance(cls_attrs, list) and len(cls_attrs) > 0:
                # Fallback: 填充或截断
                attrs = cls_attrs[:self.num_attr_types]
                while len(attrs) < self.num_attr_types:
                    attrs.append(attrs[-1])
                texts.append(attrs)
            else:
                # 单个描述：复制
                single = cls_attrs[0] if isinstance(cls_attrs, list) else str(cls_attrs)
                texts.append([single] * self.num_attr_types)

        # 填充到最大样本数
        if self.padding_to_max:
            num_valid_labels = len(positive_labels) + len(negative_labels)
            num_padding = self.max_num_samples - num_valid_labels
            if num_padding > 0:
                # 每个填充类别添加 num_attr_types 个空描述
                padding_attrs = [self.padding_value] * self.num_attr_types
                texts.extend([padding_attrs] * num_padding)

        results['texts'] = texts
        return results


@TRANSFORMS.register_module()
class HierarchicalLoadText:
    """层次化文本加载器 - 用于评估

    直接加载层次化文本描述，不进行随机采样。
    每个类别保留全部 num_attr_types 个属性描述。

    输出格式: [[attr1, attr2, attr3, attr4], [attr1, ...], ...]
    """

    def __init__(self,
                 text_path: str = None,
                 num_attr_types: int = 4) -> None:
        self.num_attr_types = num_attr_types

        if text_path is not None:
            with open(text_path, 'r') as f:
                self.class_texts = json.load(f)

    def __call__(self, results: dict) -> dict:
        """处理输入数据

        Args:
            results (dict): 包含图像信息的字典

        Returns:
            dict: 处理后的数据字典，texts 为 [[4 attrs], [4 attrs], ...]
        """
        assert 'texts' in results or hasattr(self, 'class_texts'), (
            'No texts found in results.')

        class_texts = results.get(
            'texts',
            getattr(self, 'class_texts', None))

        texts = []
        for cls_attrs in class_texts:
            # 确保有 num_attr_types 个属性
            if isinstance(cls_attrs, list) and len(cls_attrs) == self.num_attr_types:
                texts.append(cls_attrs)
            elif isinstance(cls_attrs, list) and len(cls_attrs) > 0:
                # Fallback: 填充或截断
                attrs = cls_attrs[:self.num_attr_types]
                while len(attrs) < self.num_attr_types:
                    attrs.append(attrs[-1])
                texts.append(attrs)
            else:
                # 单个描述：复制
                single = cls_attrs[0] if isinstance(cls_attrs, list) else str(cls_attrs)
                texts.append([single] * self.num_attr_types)

        results['texts'] = texts
        return results
