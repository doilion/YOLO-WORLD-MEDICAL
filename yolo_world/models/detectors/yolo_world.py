# Copyright (c) Tencent Inc. All rights reserved.
from typing import List, Tuple, Union
import torch
import torch.nn as nn
from torch import Tensor
from mmdet.structures import OptSampleList, SampleList
from mmyolo.models.detectors import YOLODetector
from mmyolo.registry import MODELS


@MODELS.register_module()
class YOLOWorldDetector(YOLODetector):
    """YOLOW系列的实现

    这是一个结合了视觉和文本信息的多模态目标检测器，扩展了YOLO检测器功能，
    能够利用文本特征指导图像目标检测。
    """

    def __init__(self,
                 *args,
                 mm_neck: bool = False,  # 是否使用多模态颈部网络
                 num_train_classes=80,  # 训练时的类别数量
                 num_test_classes=80,  # 测试时的类别数量
                 **kwargs) -> None:
        # 初始化多模态相关参数
        self.mm_neck = mm_neck  # 控制是否在neck模块中融合图像和文本特征
        self.num_train_classes = num_train_classes  # 训练阶段使用的类别数
        self.num_test_classes = num_test_classes  # 测试阶段使用的类别数
        # 调用父类初始化
        super().__init__(*args, **kwargs)

        # Link correspondence loss to backbone's projection
        # so it can compute S in original class order
        self._link_corr_loss_projection()

    def _link_corr_loss_projection(self):
        """Link correspondence loss to backbone's projection module.

        This allows the correspondence loss to compute student
        features in the original class order, bypassing batch
        text ordering issues from RandomLoadText.
        """
        head = getattr(self, 'bbox_head', None)
        corr_loss = getattr(head, 'corr_loss', None) if head else None
        if corr_loss is None:
            return

        # Try to find projection in backbone
        backbone = getattr(self, 'backbone', None)
        text_model = getattr(backbone, 'text_model', None)
        projection = getattr(text_model, 'projection', None)
        if projection is not None:
            corr_loss.set_projection(projection)
            print('[YOLOWorldDetector] Linked correspondence loss '
                  'to backbone projection')

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """计算一批输入和数据样本的损失

        Args:
            batch_inputs (Tensor): 批量输入的图像张量
            batch_data_samples (SampleList): 批量的数据样本，包含标注信息

        Returns:
            Union[dict, list]: 包含各种损失项的字典或列表
        """
        # 设置训练阶段的类别数
        self.bbox_head.num_classes = self.num_train_classes
        # 提取图像和文本特征
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        # 使用检测头计算损失
        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """通过后处理从批量输入和数据样本中预测结果

        Args:
            batch_inputs (Tensor): 批量输入的图像张量
            batch_data_samples (SampleList): 批量的数据样本
            rescale (bool): 是否将检测结果缩放回原始图像尺寸

        Returns:
            SampleList: 包含预测结果的数据样本
        """
        # 提取图像和文本特征
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        # 设置测试阶段的类别数
        # self.bbox_head.num_classes = self.num_test_classes
        # 使用文本特征的形状作为类别数，适应动态类别
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        # 使用检测头预测结果
        results_list = self.bbox_head.predict(img_feats,
                                              txt_feats,
                                              batch_data_samples,
                                              rescale=rescale)
        # 将预测结果添加到数据样本中
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        """重参数化文本嵌入到检测器中

        将文本信息编码并存储，用于后续的推理过程。

        Args:
            texts (List[List[str]]): 文本描述列表的列表
        """
        # 保存文本信息
        self.texts = texts
        # 使用backbone编码文本特征并存储
        self.text_feats = self.backbone.forward_text(texts)

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """网络前向传播过程

        通常包括骨干网络、颈部网络和检测头的前向传播，不含任何后处理。

        Args:
            batch_inputs (Tensor): 批量输入的图像张量
            batch_data_samples (OptSampleList): 可选的批量数据样本

        Returns:
            Tuple[List[Tensor]]: 网络的输出结果
        """
        # 提取图像和文本特征
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        # 使用检测头进行前向传播
        results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(self, batch_inputs: Tensor, batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """提取特征

        提取并返回图像特征和文本特征，支持多种输入场景。
        如果backbone启用SAVPE，还会返回visual_guidance。

        Args:
            batch_inputs (Tensor): 批量输入的图像张量
            batch_data_samples (SampleList): 批量的数据样本，可能包含文本信息

        Returns:
            Tuple[Tuple[Tensor], Tensor]: 图像特征和文本特征的元组
            (如果backbone启用SAVPE，图像特征已包含visual_guidance增强)

        Raises:
            TypeError: 当batch_data_samples类型不是dict或list时抛出
        """
        txt_feats = None
        # 根据不同情况获取文本信息
        if batch_data_samples is None:
            # 如果无数据样本，使用之前存储的文本和特征
            texts = self.texts
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples,
                        dict) and 'texts' in batch_data_samples:
            # 如果数据样本是字典且包含texts字段
            texts = batch_data_samples['texts'] # 主要为字典的提取
        elif isinstance(batch_data_samples, list) and hasattr(
                batch_data_samples[0], 'texts'):
            # 如果数据样本是列表且每个元素都有texts属性
            texts = [data_sample.texts for data_sample in batch_data_samples]
            # DBBUG 并不是下面的提取方式
            # print(f"[DEBUG] Extracted texts: {texts}")
        elif hasattr(self, 'text_feats'):
            # 如果模型自身已存储文本特征
            texts = self.texts
            txt_feats = self.text_feats
        else:
            # 无法获取文本信息，抛出异常
            raise TypeError('batch_data_samples should be dict or list.')

        # 如果这里我需要更改好已经提取出来了对应的文本特征以及图像特征的话 那代码在这方面去修改
        visual_guidance = None
        if txt_feats is not None:
            # 如果已有文本特征，只进行图像特征提取
            img_feats = self.backbone.forward_image(batch_inputs)
        else:
            # 同时提取图像和文本特征
            # print(f"[DEBUG] About to call backbone with texts: {texts}")  # 调用前
            backbone_output = self.backbone(batch_inputs, texts)

            # 处理backbone的返回值 (2个或3个值)
            if isinstance(backbone_output, tuple) and len(backbone_output) == 3:
                # SAVPE模式: (img_feats, txt_feats, visual_guidance)
                img_feats, txt_feats, visual_guidance = backbone_output
            else:
                # 传统模式: (img_feats, txt_feats)
                img_feats, txt_feats = backbone_output
            # print(f"[DEBUG] Backbone returned txt_feats shape: {txt_feats.shape}") # 调用后

        # 如果有颈部网络，进行特征处理
        if self.with_neck:
            if self.mm_neck:
                # 检查neck是否支持visual_guidance
                if visual_guidance is not None and hasattr(self.neck, 'use_visual_guidance'):
                    # Visual-Guided PAFPN模式: 传入visual_guidance
                    img_feats = self.neck(img_feats, txt_feats, visual_guidance)
                else:
                    # 传统多模态颈部，融合图像和文本特征
                    img_feats = self.neck(img_feats, txt_feats)
            else:
                # 常规颈部只处理图像特征
                img_feats = self.neck(img_feats)

        return img_feats, txt_feats


@MODELS.register_module()
class SimpleYOLOWorldDetector(YOLODetector):
    """Implementation of YOLO World Series"""

    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 prompt_dim=512,
                 num_prompts=80,
                 embedding_path='',
                 reparameterized=False,
                 freeze_prompt=False,
                 use_mlp_adapter=False,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_training_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.prompt_dim = prompt_dim
        self.num_prompts = num_prompts
        self.reparameterized = reparameterized
        self.freeze_prompt = freeze_prompt
        self.use_mlp_adapter = use_mlp_adapter
        super().__init__(*args, **kwargs)

        if not self.reparameterized:
            if len(embedding_path) > 0:
                import numpy as np
                self.embeddings = torch.nn.Parameter(
                    torch.from_numpy(np.load(embedding_path)).float())
            else:
                # random init
                embeddings = nn.functional.normalize(torch.randn(
                    (num_prompts, prompt_dim)),
                                                     dim=-1)
                self.embeddings = nn.Parameter(embeddings)

            if self.freeze_prompt:
                self.embeddings.requires_grad = False
            else:
                self.embeddings.requires_grad = True

            if use_mlp_adapter:
                self.adapter = nn.Sequential(
                    nn.Linear(prompt_dim, prompt_dim * 2), nn.ReLU(True),
                    nn.Linear(prompt_dim * 2, prompt_dim))
            else:
                self.adapter = None

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_training_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            losses = self.bbox_head.loss(img_feats, batch_data_samples)
        else:
            losses = self.bbox_head.loss(img_feats, txt_feats,
                                         batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        self.bbox_head.num_classes = self.num_test_classes
        if self.reparameterized:
            results_list = self.bbox_head.predict(img_feats,
                                                  batch_data_samples,
                                                  rescale=rescale)
        else:
            results_list = self.bbox_head.predict(img_feats,
                                                  txt_feats,
                                                  batch_data_samples,
                                                  rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            results = self.bbox_head.forward(img_feats)
        else:
            results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        # only image features
        img_feats, _ = self.backbone(batch_inputs, None)

        if not self.reparameterized:
            # use embeddings
            txt_feats = self.embeddings[None]
            if self.adapter is not None:
                txt_feats = self.adapter(txt_feats) + txt_feats
                txt_feats = nn.functional.normalize(txt_feats, dim=-1, p=2)
            txt_feats = txt_feats.repeat(img_feats[0].shape[0], 1, 1)
        else:
            txt_feats = None
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats