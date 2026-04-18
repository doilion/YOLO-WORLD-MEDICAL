# Copyright (c) Tencent Inc. All rights reserved.
import itertools
import json
import warnings
from typing import List, Sequence, Tuple, Optional, Dict, Any
import torch
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm
from mmengine.logging import print_log
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig, ConfigType
from transformers import (AutoTokenizer, AutoModel, CLIPTextConfig)
from transformers import CLIPTextModelWithProjection as CLIPTP
from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
# 条件导入Qwen2相关模块，兼容不同transformers版本
try:
    from transformers import Qwen2Tokenizer, Qwen2Model, Qwen2Config
    QWEN2_AVAILABLE = True
except ImportError:
    warnings.warn(
        'Qwen2 models not available. '
        'Please upgrade transformers >= 4.37.0.')
    QWEN2_AVAILABLE = False

# 条件导入Conch相关模块
try:
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
    CONCH_AVAILABLE = True
except ImportError:
    warnings.warn(
        'Conch models not available. '
        'pip install conch-fork')
    CONCH_AVAILABLE = False

# 条件导入open_clip (用于BiomedCLIP)
try:
    import open_clip
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    warnings.warn(
        'open_clip not available. '
        'pip install open_clip_torch')
    OPEN_CLIP_AVAILABLE = False
from transformers import DistilBertTokenizer, DistilBertModel, DistilBertConfig
from transformers import GPT2Tokenizer, GPT2LMHeadModel, GPT2Config
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import CLIPTokenizer, CLIPTextModel
from peft import get_peft_model, LoraConfig, TaskType


@MODELS.register_module()
class HuggingVisionBackbone(BaseModule):

    def __init__(self,
                 model_name: str,
                 out_indices: Sequence[int] = (0, 1, 2, 3),
                 norm_eval: bool = True,
                 frozen_modules: Sequence[str] = (),
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.norm_eval = norm_eval
        self.frozen_modules = frozen_modules
        self.model = AutoModel.from_pretrained(model_name)
        self.out_indices = out_indices

        self._freeze_modules()

    def forward(self, image: Tensor) -> Tuple[Tensor]:
        encoded_dict = self.model(pixel_values=image,
                                  output_hidden_states=True)
        hidden_states = encoded_dict.hidden_states
        img_feats = getattr(
            encoded_dict,
            'reshaped_hidden_states',
            hidden_states)
        img_feats = [img_feats[i] for i in self.out_indices]
        return tuple(img_feats)

    def _freeze_modules(self):
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()

# --------------- 原始版CLIP -----------------
@MODELS.register_module()
class HuggingCLIPLanguageBackbone(BaseModule):
    def __init__(self,
                 model_name: str,
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 add_mask: bool = False,
                 training_use_cache: bool = False,
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.add_mask = add_mask
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name,
                                                     attention_dropout=dropout)
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)
        self._freeze_modules()

    def forward_tokenizer(self, texts):
        if not hasattr(self, 'text'):
            text = list(itertools.chain(*texts))
            text = self.tokenizer(text=text, return_tensors='pt', padding=True)
            self.text = text.to(device=self.model.device)
        return self.text

    def forward(self, text: List[List[str]]) -> Tensor:
        """前向传播处理文本"""
        num_per_batch = [len(t) for t in text]  # 单一文本的时候是 [3, 24] [batch_size, num_classes]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        
        # 展平文本列表  这里直接展平成了一个list这样子  每一条都是对应其中一个类别的描述
        flattened_text = list(itertools.chain(*text))
        
        # 处理混合类型输入：确保所有元素都是字符串
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])  # 取列表第一个元素
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))  # 强制转换为字符串
        
        # 分词并移动到设备
        tokenized = self.tokenizer(
            text=processed_text, 
            return_tensors='pt', 
            padding=True,
            truncation=True,
            max_length=77
        )
        tokenized = tokenized.to(device=self.model.device)

        # 获取文本嵌入
        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                txt_outputs = self.model(**tokenized)
                txt_feats = txt_outputs.text_embeds # [72, 512]
                # 归一化也放在no_grad中，避免创建计算图
                txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
                txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        else:
            txt_outputs = self.model(**tokenized)
            txt_feats = txt_outputs.text_embeds
            txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
            txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])

        return txt_feats

    def _freeze_modules(self):

        if len(self.frozen_modules) == 0:
            # not freeze
            return
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()


# --------------- 图像条件CLIP（CoCoOp风格）-----------------
@MODELS.register_module()
class ImageConditionedCLIPLanguageBackbone(BaseModule):
    """图像条件的CLIP语言骨干网络（增强版：LayerNorm + Warmup）
    
    实现CoCoOp风格的图像条件文本编码：
    1. 类别的多个描述分别通过CLIP编码
    2. 使用轻量级MLP将图像特征映射为条件向量
    3. 条件向量与描述embeddings计算注意力权重
    4. 加权聚合得到图像相关的类别embedding
    
    核心优势：同一类别在不同图像下有不同的文本表示
    
    增强特性：
    - LayerNorm：提升训练稳定性
    - Warmup策略：训练初期逐渐增大adapter影响，避免过早过拟合
    - Residual connection：保留原始信息
    
    Args:
        model_name (str): CLIP模型名称，默认'openai/clip-vit-base-patch32'
        frozen_modules (Sequence[str]): 冻结的模块列表，默认()
        dropout (float): CLIP的Dropout比例，默认0.0
        img_channels (int): 图像特征维度，默认512（P5层特征）
        adapter_hidden_dim (int): Adapter MLP隐藏层维度，默认256
        adapter_dropout (float): Adapter dropout比例，默认0.1
        temperature (float): Softmax温度系数，默认0.07（越小权重分布越sharp）
        enable_adapter (bool): 是否启用adapter（可用于消融实验），默认True
        warmup_steps (int): Warmup步数，默认1000。在此步数内，adapter权重从0逐渐增大到1
        use_layer_norm (bool): Adapter是否使用LayerNorm，默认True
        use_residual (bool): Adapter是否使用残差连接，默认True
        init_cfg (OptMultiConfig): 初始化配置
    
    Examples:
        >>> # 标准使用
        >>> text_model = ImageConditionedCLIPLanguageBackbone(
        ...     model_name='openai/clip-vit-base-patch32',
        ...     frozen_modules=['all'],
        ...     warmup_steps=1000
        ... )
        >>> # 消融实验：关闭adapter
        >>> text_model = ImageConditionedCLIPLanguageBackbone(
        ...     enable_adapter=False
        ... )
    """
    
    def __init__(self,
                 model_name: str,
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 img_channels: int = 512,
                 adapter_hidden_dim: int = 256,
                 adapter_dropout: float = 0.1,
                 temperature: float = 0.07,
                 enable_adapter: bool = True,
                 warmup_steps: int = 1000,
                 use_layer_norm: bool = True,
                 use_residual: bool = True,
                 aggregation_type: str = 'softmax',
                 aggregator_config: dict = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.img_channels = img_channels
        self.temperature = temperature
        self.enable_adapter = enable_adapter
        self.warmup_steps = warmup_steps
        self.aggregation_type = aggregation_type
        
        # 加载CLIP tokenizer和模型
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name,
                                                     attention_dropout=dropout)
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)
        
        # 获取CLIP文本特征维度
        self.text_channels = self.model.config.projection_dim
        
        # 创建图像条件适配器
        if self.enable_adapter:
            from yolo_world.models.layers.image_conditioned_adapter import ImageConditionedTextAdapter
            self.adapter = ImageConditionedTextAdapter(
                img_channels=img_channels,
                text_channels=self.text_channels,
                hidden_dim=adapter_hidden_dim,
                dropout=adapter_dropout,
                use_layer_norm=use_layer_norm,
                use_residual=use_residual
            )
            print_log(f"ImageConditioned Adapter initialized with {self.adapter.get_num_params():,} parameters",
                       logger='current')
            print_log(f"Warmup steps: {warmup_steps}, LayerNorm: {use_layer_norm}, Residual: {use_residual}",
                       logger='current')
        else:
            self.adapter = None

        # 创建文本聚合器 (支持Sparsemax稀疏聚合)
        self.aggregator = None
        if aggregation_type in ['sparsemax', 'entmax15', 'learned_softmax']:
            # 使用新的稀疏聚合器
            from yolo_world.models.layers.sparsemax_aggregator import (
                SparsemaxTextAggregation,
                Entmax15TextAggregation,
                SoftmaxTextAggregation
            )

            # 默认聚合器配置
            default_config = {
                'embed_dim': self.text_channels,
                'temperature': temperature,
                'use_projection': True
            }

            # 合并用户配置
            if aggregator_config is not None:
                default_config.update(aggregator_config)

            # 根据类型创建聚合器
            if aggregation_type == 'sparsemax':
                self.aggregator = SparsemaxTextAggregation(**default_config)
                print_log(f"Sparsemax文本聚合器已启用 (temperature={temperature})",
                           logger='current')
            elif aggregation_type == 'entmax15':
                self.aggregator = Entmax15TextAggregation(**default_config)
                print_log(f"Entmax15文本聚合器已启用 (temperature={temperature})",
                           logger='current')
            elif aggregation_type == 'learned_softmax':
                self.aggregator = SoftmaxTextAggregation(**default_config)
                print_log(f"Learned Softmax文本聚合器已启用 (temperature={temperature})",
                           logger='current')
        else:
            # 使用原有的内联softmax聚合
            print_log(f"使用传统Softmax聚合 (aggregation_type={aggregation_type})",
                       logger='current')

        # 注册warmup步数计数器（使用buffer，不参与梯度计算但会被保存）
        self.register_buffer('adapter_global_step', torch.tensor(0, dtype=torch.long))

        # 冻结CLIP参数
        self._freeze_modules()
    
    def _freeze_modules(self):
        """冻结CLIP模型参数"""
        if len(self.frozen_modules) == 0:
            return
        
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break
    
    def forward(self, text: List[List[str]], img_global_feat: torch.Tensor = None) -> Tensor:
        """前向传播处理文本

        支持两种聚合模式:
        1. 传统softmax聚合 (aggregation_type='softmax'): 使用原有逻辑
        2. Sparsemax聚合 (aggregation_type='sparsemax'/'entmax15'):
           - 将可变长度描述padding到统一长度
           - 使用mask标记有效位置
           - 通过Sparsemax产生稀疏权重

        Args:
            text: 批量文本列表 [batch_size, num_classes]
                  每个元素是List[str]，包含该类别的多个描述
                  例如: [[["normal", "normal cell"], ["ascus", "asc1", "asc2"]], ...]
            img_global_feat: 图像全局特征 [batch_size, img_channels]
                           或视觉条件向量 [batch_size, embed_dims] (from SAVPE)

        Returns:
            txt_feats: 文本特征 [batch_size, num_classes, text_channels]
        """
        # 获取batch和类别数量
        batch_size = len(text)
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        num_classes = num_per_batch[0]
        
        # Step 1: 收集所有描述并记录结构
        all_descriptions = []
        desc_structure = []  # 记录每个batch-class的描述数量
        
        for batch_texts in text:  # 遍历batch
            for class_descs in batch_texts:  # 遍历类别
                # 处理类别描述（可能是列表或单个字符串）
                if isinstance(class_descs, list):
                    if len(class_descs) == 0:
                        class_descs = [""]  # 空描述
                    # 确保都是字符串
                    processed_descs = []
                    for desc in class_descs:
                        if isinstance(desc, str):
                            processed_descs.append(desc)
                        elif isinstance(desc, list) and len(desc) > 0:
                            processed_descs.append(str(desc[0]))
                        else:
                            processed_descs.append(str(desc))
                    desc_structure.append(len(processed_descs))
                    all_descriptions.extend(processed_descs)
                elif isinstance(class_descs, str):
                    desc_structure.append(1)
                    all_descriptions.append(class_descs)
                else:
                    desc_structure.append(1)
                    all_descriptions.append(str(class_descs))
        
        # Step 2: 使用CLIP编码所有描述
        tokenized = self.tokenizer(
            text=all_descriptions,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=77
        )
        tokenized = tokenized.to(device=self.model.device)
        
        # 获取文本嵌入
        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                txt_outputs = self.model(**tokenized)
                desc_embeds = txt_outputs.text_embeds  # [N, text_channels]
        else:
            txt_outputs = self.model(**tokenized)
            desc_embeds = txt_outputs.text_embeds
        
        # 归一化
        desc_embeds = desc_embeds / desc_embeds.norm(p=2, dim=-1, keepdim=True)

        # Step 3: 决定使用哪种聚合策略
        use_new_aggregator = (self.aggregator is not None and
                             img_global_feat is not None)

        if use_new_aggregator:
            # ========== 新路径: 使用Sparsemax聚合器 ==========
            # Step 3.1: 将可变长度描述padding到统一维度
            max_descs = max(desc_structure)

            # 重组为 [B, num_classes, max_descs, D]
            text_embeds_padded = []
            mask_padded = []
            idx = 0

            for batch_idx in range(batch_size):
                batch_embeds = []
                batch_masks = []

                for class_idx in range(num_classes):
                    num_desc = desc_structure[batch_idx * num_classes + class_idx]
                    class_embeds = desc_embeds[idx:idx+num_desc]  # [num_desc, D]

                    # Padding到max_descs
                    if num_desc < max_descs:
                        # 用第一个描述填充 (比用零或随机更安全)
                        pad_embeds = class_embeds[0:1].repeat(max_descs - num_desc, 1)
                        class_embeds = torch.cat([class_embeds, pad_embeds], dim=0)

                        # 创建mask: 1表示有效，0表示padding
                        class_mask = torch.cat([
                            torch.ones(num_desc, device=desc_embeds.device),
                            torch.zeros(max_descs - num_desc, device=desc_embeds.device)
                        ])
                    else:
                        class_mask = torch.ones(max_descs, device=desc_embeds.device)

                    batch_embeds.append(class_embeds)  # [max_descs, D]
                    batch_masks.append(class_mask)     # [max_descs]
                    idx += num_desc

                # 堆叠当前batch的所有类别
                text_embeds_padded.append(torch.stack(batch_embeds))  # [num_classes, max_descs, D]
                mask_padded.append(torch.stack(batch_masks))          # [num_classes, max_descs]

            # 最终形状
            text_embeds_4d = torch.stack(text_embeds_padded)  # [B, num_classes, max_descs, D]
            mask_3d = torch.stack(mask_padded)                # [B, num_classes, max_descs]

            # Step 3.2: 准备视觉条件
            # 如果img_global_feat是SAVPE的visual_condition [B,512]，直接使用
            # 如果是原始图像特征 [B,img_channels]，需要通过adapter转换
            if self.enable_adapter and self.adapter is not None:
                if img_global_feat.shape[1] == self.img_channels:
                    # 原始图像特征，需要通过adapter
                    visual_condition = self.adapter(img_global_feat.to(self.model.device))
                    visual_condition = F.normalize(visual_condition, p=2, dim=-1)
                else:
                    # 已经是处理好的条件向量 (from SAVPE)
                    visual_condition = img_global_feat.to(self.model.device)
            else:
                # 无adapter，直接使用
                visual_condition = img_global_feat.to(self.model.device)

            # Step 3.3: 使用聚合器
            txt_feats, weights = self.aggregator(
                text_embeds_4d,
                visual_condition,
                mask=mask_3d
            )
            # txt_feats: [B, num_classes, D]
            # weights: [B, num_classes, max_descs]

            # 可选: 打印稀疏度统计 (调试用)
            if self.training and torch.rand(1).item() < 0.01:  # 1%概率打印
                pass  # Sparsemax stats logging disabled

        else:
            # ========== 旧路径: 原有的adapter聚合逻辑 ==========
            # Step 3: 根据是否有图像特征进行不同处理
            if img_global_feat is not None and self.enable_adapter and self.adapter is not None:
                # 使用图像条件加权聚合（带Warmup策略）
                condition = self.adapter(img_global_feat.to(self.model.device))  # [B, D]
                # 归一化，做"余弦"
                condition = condition / (condition.norm(p=2, dim=-1, keepdim=True) + 1e-6)

                # 计算warmup系数
                if self.training and self.warmup_steps > 0:
                    warmup_alpha = min(1.0, self.adapter_global_step.item() / self.warmup_steps)
                else:
                    warmup_alpha = 1.0  # 推理时或不使用warmup时，完全使用adapter

                aggregated = []
                idx = 0
                temp = max(self.temperature, 1e-6)

                for batch_idx in range(batch_size):
                    for class_idx in range(num_classes):
                        num_desc = desc_structure[batch_idx * num_classes + class_idx]
                        if num_desc == 1:
                            aggregated.append(desc_embeds[idx])
                            idx += 1
                        else:
                            class_embeds = desc_embeds[idx:idx+num_desc]  # [num_desc, D] 已L2

                            # 计算adapter加权embedding
                            scores = torch.matmul(class_embeds, condition[batch_idx].unsqueeze(-1)).squeeze(-1)
                            weights = F.softmax(scores / temp, dim=0)
                            weighted_emb = (class_embeds * weights.unsqueeze(-1)).sum(0)

                            # Warmup策略：在简单平均和adapter加权之间插值
                            if warmup_alpha < 1.0:
                                avg_emb = class_embeds.mean(0)
                                final_emb = warmup_alpha * weighted_emb + (1.0 - warmup_alpha) * avg_emb
                                aggregated.append(final_emb)
                            else:
                                aggregated.append(weighted_emb)

                            idx += num_desc

                txt_feats = torch.stack(aggregated)  # [batch_size * num_classes, text_channels]

                # 训练时更新adapter_global_step
                if self.training:
                    self.adapter_global_step += 1

            else:
                # 无图像条件时，简单平均多个描述
                aggregated = []
                idx = 0

                for batch_idx in range(batch_size):
                    for class_idx in range(num_classes):
                        num_desc = desc_structure[batch_idx * num_classes + class_idx]

                        if num_desc == 1:
                            aggregated.append(desc_embeds[idx])
                        else:
                            class_embeds = desc_embeds[idx:idx+num_desc]
                            aggregated.append(class_embeds.mean(0))

                        idx += num_desc

                txt_feats = torch.stack(aggregated)

            # 归一化并reshape
            txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
            txt_feats = txt_feats.reshape(batch_size, num_classes, self.text_channels)
        
        return txt_feats
    
    def train(self, mode=True):
        """设置训练模式，但保持CLIP为eval模式"""
        super().train(mode)
        self._freeze_modules()

# --------------- LoRA/PEFT 版 -----------------
@MODELS.register_module()
class PEFTCLIPLanguageBackbone(BaseModule):
    def __init__(
        self,
        model_name: str = 'openai/clip-vit-base-patch32',
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        lora_target_modules: list = None,
        dropout: float = 0.0,
        max_length: int = 77,
        init_cfg=None
    ):
        super().__init__(init_cfg)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name, attention_dropout=dropout)
        base_model = CLIPTextModel.from_pretrained(model_name, config=clip_config)

        # LoRA配置
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=None,
            target_modules=lora_target_modules
        )
        self.model = get_peft_model(base_model, peft_config)
        self.max_length = max_length

        # 冻结原始权重（只训练LoRA）
        for name, param in self.model.named_parameters():
            if "lora_" not in name:
                param.requires_grad = False

    def forward_tokenized(self, text: List[List[str]]):
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        tokenized = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch

    def forward(self, text: List[List[str]]) -> Tensor:
        tokenized, num_per_batch = self.forward_tokenized(text)
        outputs = self.model(
            input_ids=tokenized['input_ids'],
            attention_mask=tokenized.get('attention_mask', None)
        )
        # 推荐text_embeds
        if hasattr(outputs, "text_embeds"):
            txt_feats = outputs.text_embeds
        else:
            txt_feats = outputs.last_hidden_state.mean(dim=1)
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class QwenLanguageBackbone(BaseModule):
    """Qwen-based Language Backbone for YOLO-World
    
    This class implements a Qwen2-0.5B text encoder that provides strong Chinese 
    understanding while being lightweight compared to LLaMA-7B.
    
    Args:
        model_name (str): Qwen model name, default 'Qwen/Qwen2-0.5B'
        frozen_modules (list): List of module names to freeze
        dropout (float): Dropout rate for text encoder
        embed_dims (int): Output embedding dimensions, default 512
        aggregation_method (str): Method to aggregate token features ('mean', 'max', 'last')
        max_length (int): Maximum text sequence length
        use_lora (bool): Whether to use LoRA fine-tuning
        lora_r (int): LoRA rank
        lora_alpha (int): LoRA alpha scaling factor
        lora_dropout (float): LoRA dropout rate
        lora_target_modules (list): Target modules for LoRA
        init_cfg (dict): Initialization config
    """
    
    def __init__(self,
                 model_name: str = 'Qwen/Qwen2-0.5B',
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 embed_dims: int = 512,
                 aggregation_method: str = 'mean',
                 max_length: int = 512,
                 use_lora: bool = False,
                 lora_r: int = 8,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.1,
                 lora_target_modules: List[str] = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.aggregation_method = aggregation_method
        self.max_length = max_length
        self.use_lora = use_lora
        
        # 检查Qwen2是否可用
        if not QWEN2_AVAILABLE:
            raise ImportError(f"Qwen2模型不可用。请升级transformers到>=4.37.0版本以支持Qwen2模型。\n"
                            f"当前transformers版本可能不支持{model_name}")
        
        # 使用Qwen2模型
        self.tokenizer = Qwen2Tokenizer.from_pretrained(model_name)
            
        # 确保tokenizer有pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        qwen_config = Qwen2Config.from_pretrained(model_name)
            
        # 尝试设置dropout（某些模型可能不支持这些属性）
        try:
            qwen_config.hidden_dropout_prob = dropout
            qwen_config.attention_probs_dropout_prob = dropout
        except AttributeError:
            pass
        
        self.model = Qwen2Model.from_pretrained(model_name, config=qwen_config)
        
        # 创建投影层，将Qwen输出映射到目标维度
        qwen_hidden_size = qwen_config.hidden_size
        self.projection = nn.Linear(qwen_hidden_size, embed_dims)
        
        # LoRA配置
        if use_lora:
            if lora_target_modules is None:
                # Qwen2模型的默认target modules
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                inference_mode=False
            )
            self.model = get_peft_model(self.model, lora_config)
        
        self._freeze_modules()
    
    def _freeze_modules(self):
        """冻结指定的模块"""
        if 'all' in self.frozen_modules:
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            for name, param in self.model.named_parameters():
                for frozen_name in self.frozen_modules:
                    if name.startswith(frozen_name):
                        param.requires_grad = False
                        break
        
        # 如果使用LoRA，确保LoRA参数可训练
        if self.use_lora:
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
    
    def forward_tokenized(self, text: List[List[str]]):
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        
        tokenized = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch
    
    def forward(self, text: List[List[str]]) -> Tensor:
        tokenized, num_per_batch = self.forward_tokenized(text)
        outputs = self.model(
            input_ids=tokenized['input_ids'],
            attention_mask=tokenized.get('attention_mask', None)
        )
        
        # 获取文本特征
        hidden_states = outputs.last_hidden_state
        attention_mask = tokenized.get('attention_mask', None)
        
        # 根据聚合方法处理特征
        if self.aggregation_method == 'mean':
            if attention_mask is not None:
                # 计算masked mean
                mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                txt_feats = torch.sum(hidden_states * mask_expanded, dim=1) / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            else:
                txt_feats = hidden_states.mean(dim=1)
        elif self.aggregation_method == 'max':
            txt_feats = hidden_states.max(dim=1)[0]
        elif self.aggregation_method == 'last':
            if attention_mask is not None:
                # 获取每个序列的最后一个有效token
                last_token_indices = attention_mask.sum(dim=1) - 1
                txt_feats = hidden_states[torch.arange(hidden_states.size(0)), last_token_indices]
            else:
                txt_feats = hidden_states[:, -1, :]
        else:
            txt_feats = hidden_states.mean(dim=1)
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # L2归一化
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 重新整形为批次格式
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class DistilBERTLanguageBackbone(BaseModule):
    """DistilBERT-based Language Backbone for YOLO-World
    
    This class implements a lightweight DistilBERT text encoder with only 66M parameters,
    suitable for resource-constrained environments.
    """
    
    def __init__(self,
                 model_name: str = 'distilbert-base-uncased',
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.1,
                 embed_dims: int = 512,
                 max_length: int = 512,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.max_length = max_length
        
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        distilbert_config = DistilBertConfig.from_pretrained(model_name)
        distilbert_config.dropout = dropout
        
        self.model = DistilBertModel.from_pretrained(model_name, config=distilbert_config)
        
        # 创建投影层
        distilbert_hidden_size = distilbert_config.hidden_size
        self.projection = nn.Linear(distilbert_hidden_size, embed_dims)
        
        self._freeze_modules()
    
    def _freeze_modules(self):
        """冻结指定的模块"""
        if 'all' in self.frozen_modules:
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            for name, param in self.model.named_parameters():
                for frozen_name in self.frozen_modules:
                    if name.startswith(frozen_name):
                        param.requires_grad = False
                        break
    
    def forward_tokenized(self, text: List[List[str]]):
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        
        tokenized = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch
    
    def forward(self, text: List[List[str]]) -> Tensor:
        tokenized, num_per_batch = self.forward_tokenized(text)
        outputs = self.model(
            input_ids=tokenized['input_ids'],
            attention_mask=tokenized.get('attention_mask', None)
        )
        
        # 使用[CLS] token的表示
        txt_feats = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # L2归一化
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 重新整形为批次格式
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class DialoGPTLanguageBackbone(BaseModule):
    """DialoGPT-based Language Backbone for YOLO-World
    
    This class implements a DialoGPT-small text encoder optimized for dialogue
    understanding, with only 117M parameters.
    """
    
    def __init__(self,
                 model_name: str = 'microsoft/DialoGPT-small',
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.1,
                 embed_dims: int = 512,
                 max_length: int = 512,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.max_length = max_length
        
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        # 为GPT2添加pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        gpt2_config = GPT2Config.from_pretrained(model_name)
        gpt2_config.resid_pdrop = dropout
        gpt2_config.attn_pdrop = dropout
        
        # 使用GPT2LMHeadModel，但只使用其transformer部分
        full_model = GPT2LMHeadModel.from_pretrained(model_name, config=gpt2_config)
        self.model = full_model.transformer
        
        # 创建投影层
        gpt2_hidden_size = gpt2_config.hidden_size
        self.projection = nn.Linear(gpt2_hidden_size, embed_dims)
        
        self._freeze_modules()
    
    def _freeze_modules(self):
        """冻结指定的模块"""
        if 'all' in self.frozen_modules:
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            for name, param in self.model.named_parameters():
                for frozen_name in self.frozen_modules:
                    if name.startswith(frozen_name):
                        param.requires_grad = False
                        break
    
    def forward_tokenized(self, text: List[List[str]]):
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        
        tokenized = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch
    
    def forward(self, text: List[List[str]]) -> Tensor:
        tokenized, num_per_batch = self.forward_tokenized(text)
        outputs = self.model(
            input_ids=tokenized['input_ids'],
            attention_mask=tokenized.get('attention_mask', None)
        )
        
        # 使用最后一个token的表示（GPT风格）
        hidden_states = outputs.last_hidden_state
        attention_mask = tokenized.get('attention_mask', None)
        
        if attention_mask is not None:
            # 获取每个序列的最后一个有效token
            last_token_indices = attention_mask.sum(dim=1) - 1
            txt_feats = hidden_states[torch.arange(hidden_states.size(0)), last_token_indices]
        else:
            txt_feats = hidden_states[:, -1, :]
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # L2归一化
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 重新整形为批次格式
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class Llama32_1BLanguageBackbone(BaseModule):
    """Llama3.2-1B-based Language Backbone for YOLO-World
    
    This class implements a Llama3.2-1B text encoder that provides better performance
    than smaller models while still being lightweight compared to larger LLaMA versions.
    
    Args:
        model_name (str): Llama3.2 model name, default 'meta-llama/Llama-3.2-1B'
        frozen_modules (list): List of module names to freeze
        dropout (float): Dropout rate for text encoder  
        embed_dims (int): Output embedding dimensions, default 512
        aggregation_method (str): Method to aggregate token features ('mean', 'max', 'last')
        max_length (int): Maximum text sequence length
        use_lora (bool): Whether to use LoRA fine-tuning
        lora_r (int): LoRA rank
        lora_alpha (int): LoRA alpha scaling factor
        lora_dropout (float): LoRA dropout rate
        lora_target_modules (list): Target modules for LoRA
        init_cfg (dict): Initialization config
    """
    
    def __init__(self,
                 model_name: str = 'meta-llama/Llama-3.2-1B',
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 embed_dims: int = 512,
                 aggregation_method: str = 'mean',
                 max_length: int = 512,
                 use_lora: bool = False,
                 lora_r: int = 8,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.1,
                 lora_target_modules: List[str] = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.aggregation_method = aggregation_method
        self.max_length = max_length
        self.use_lora = use_lora
        
        try:
            from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
            
            self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
            # 确保tokenizer有pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            llama_config = LlamaConfig.from_pretrained(model_name)
            llama_config.hidden_dropout_prob = dropout
            llama_config.attention_probs_dropout_prob = dropout
            
            self.model = LlamaModel.from_pretrained(model_name, config=llama_config)
            
        except Exception as e:
            print_log(f"Failed to load Llama3.2-1B model: {e}",
                       logger='current')
            # 回退到通用的AutoModel
            from transformers import AutoTokenizer, AutoModel, AutoConfig
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            config = AutoConfig.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name, config=config)
        
        # 创建投影层，将Llama3.2输出映射到目标维度
        llama_hidden_size = getattr(self.model.config, 'hidden_size', 2048)  # Llama3.2-1B典型值
        self.projection = nn.Linear(llama_hidden_size, embed_dims)
        
        # LoRA配置
        if use_lora:
            if lora_target_modules is None:
                # Llama3.2模型的默认target modules
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                inference_mode=False
            )
            self.model = get_peft_model(self.model, lora_config)
        
        self._freeze_modules()
    
    def _freeze_modules(self):
        """冻结指定的模块"""
        if 'all' in self.frozen_modules:
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            for name, param in self.model.named_parameters():
                for frozen_name in self.frozen_modules:
                    if name.startswith(frozen_name):
                        param.requires_grad = False
                        break
        
        # 如果使用LoRA，确保LoRA参数可训练
        if self.use_lora:
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
    
    def forward_tokenized(self, text: List[List[str]]):
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        
        tokenized = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch
    
    def forward(self, text: List[List[str]]) -> Tensor:
        tokenized, num_per_batch = self.forward_tokenized(text)
        outputs = self.model(
            input_ids=tokenized['input_ids'],
            attention_mask=tokenized.get('attention_mask', None)
        )
        
        # 获取文本特征
        hidden_states = outputs.last_hidden_state
        attention_mask = tokenized.get('attention_mask', None)
        
        # 根据聚合方法处理特征
        if self.aggregation_method == 'mean':
            if attention_mask is not None:
                # 计算masked mean
                mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                txt_feats = torch.sum(hidden_states * mask_expanded, dim=1) / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            else:
                txt_feats = hidden_states.mean(dim=1)
        elif self.aggregation_method == 'max':
            txt_feats = hidden_states.max(dim=1)[0]
        elif self.aggregation_method == 'last':
            if attention_mask is not None:
                # 获取每个序列的最后一个有效token
                last_token_indices = attention_mask.sum(dim=1) - 1
                txt_feats = hidden_states[torch.arange(hidden_states.size(0)), last_token_indices]
            else:
                txt_feats = hidden_states[:, -1, :]
        else:
            txt_feats = hidden_states.mean(dim=1)
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # L2归一化
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 重新整形为批次格式
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class Llama32_3BLanguageBackbone(BaseModule):
    """Llama3.2-3B-based Language Backbone for YOLO-World
    
    This class implements a Llama3.2-3B text encoder that provides excellent performance
    while being more manageable than LLaMA-7B in terms of memory requirements.
    
    Args:
        model_name (str): Llama3.2 model name, default 'meta-llama/Llama-3.2-3B'
        frozen_modules (list): List of module names to freeze
        dropout (float): Dropout rate for text encoder
        embed_dims (int): Output embedding dimensions, default 512
        aggregation_method (str): Method to aggregate token features ('mean', 'max', 'last')
        max_length (int): Maximum text sequence length
        use_lora (bool): Whether to use LoRA fine-tuning
        lora_r (int): LoRA rank
        lora_alpha (int): LoRA alpha scaling factor
        lora_dropout (float): LoRA dropout rate
        lora_target_modules (list): Target modules for LoRA
        init_cfg (dict): Initialization config
    """
    
    def __init__(self,
                 model_name: str = 'meta-llama/Llama-3.2-3B',
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 embed_dims: int = 512,
                 aggregation_method: str = 'mean',
                 max_length: int = 512,
                 use_lora: bool = True,  # 3B模型推荐默认启用LoRA
                 lora_r: int = 8,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.1,
                 lora_target_modules: List[str] = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.aggregation_method = aggregation_method
        self.max_length = max_length
        self.use_lora = use_lora
        
        try:
            from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
            
            self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
            # 确保tokenizer有pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            llama_config = LlamaConfig.from_pretrained(model_name)
            llama_config.hidden_dropout_prob = dropout
            llama_config.attention_probs_dropout_prob = dropout
            
            self.model = LlamaModel.from_pretrained(model_name, config=llama_config)
            
        except Exception as e:
            print_log(f"Failed to load Llama3.2-3B model: {e}",
                       logger='current')
            # 回退到通用的AutoModel
            from transformers import AutoTokenizer, AutoModel, AutoConfig
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            config = AutoConfig.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name, config=config)
        
        # 创建投影层，将Llama3.2输出映射到目标维度
        llama_hidden_size = getattr(self.model.config, 'hidden_size', 3072)  # Llama3.2-3B典型值
        self.projection = nn.Linear(llama_hidden_size, embed_dims)
        
        # LoRA配置 - 对于3B模型推荐使用LoRA
        if use_lora:
            if lora_target_modules is None:
                # Llama3.2模型的默认target modules
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                inference_mode=False
            )
            self.model = get_peft_model(self.model, lora_config)
        
        self._freeze_modules()
    
    def _freeze_modules(self):
        """冻结指定的模块"""
        if 'all' in self.frozen_modules:
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            for name, param in self.model.named_parameters():
                for frozen_name in self.frozen_modules:
                    if name.startswith(frozen_name):
                        param.requires_grad = False
                        break
        
        # 如果使用LoRA，确保LoRA参数可训练
        if self.use_lora:
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
    
    def forward_tokenized(self, text: List[List[str]]):
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        
        tokenized = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch
    
    def forward(self, text: List[List[str]]) -> Tensor:
        tokenized, num_per_batch = self.forward_tokenized(text)
        outputs = self.model(
            input_ids=tokenized['input_ids'],
            attention_mask=tokenized.get('attention_mask', None)
        )
        
        # 获取文本特征
        hidden_states = outputs.last_hidden_state
        attention_mask = tokenized.get('attention_mask', None)
        
        # 根据聚合方法处理特征
        if self.aggregation_method == 'mean':
            if attention_mask is not None:
                # 计算masked mean
                mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                txt_feats = torch.sum(hidden_states * mask_expanded, dim=1) / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            else:
                txt_feats = hidden_states.mean(dim=1)
        elif self.aggregation_method == 'max':
            txt_feats = hidden_states.max(dim=1)[0]
        elif self.aggregation_method == 'last':
            if attention_mask is not None:
                # 获取每个序列的最后一个有效token
                last_token_indices = attention_mask.sum(dim=1) - 1
                txt_feats = hidden_states[torch.arange(hidden_states.size(0)), last_token_indices]
            else:
                txt_feats = hidden_states[:, -1, :]
        else:
            txt_feats = hidden_states.mean(dim=1)
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # L2归一化
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 重新整形为批次格式
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class PseudoLanguageBackbone(BaseModule):
    """伪语言骨干网络（Pseudo Language Backbone）
    Args:
        text_embed_path (str): 文本特征文件路径
    """

    def __init__(self,
                 text_embed_path: str = "",
                 test_embed_path: str = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        # 回到最原始的实现，看看是否是我的优化导致的问题
        # 加载训练用的文本特征字典 {text: embed}
        self.text_embed = torch.load(text_embed_path, map_location='cpu')
        # 如果未指定测试特征，则测试时也用训练特征
        if test_embed_path is None:
            self.test_embed = self.text_embed
        else:
            self.test_embed = torch.load(test_embed_path, map_location='cpu')
        # 注册一个buffer用于确定设备
        self.register_buffer("buff", torch.zeros([1]))

    def forward_cache(self, text: List[List[str]]) -> Tensor:
        # 推理时缓存特征，避免重复计算
        if not hasattr(self, "cache"):
            self.cache = self.forward_text(text)
        return self.cache

    def forward(self, text: List[List[str]]) -> Tensor:
        # 训练时每次都重新查表，推理时用缓存
        if self.training:
            return self.forward_text(text)
        else:
            return self.forward_cache(text)

    def forward_text(self, text: List[List[str]]) -> Tensor:
        # 回到完全原始的实现
        # text: List[List[str]]，每个batch的类别文本
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        # 展平成一维列表
        text = list(itertools.chain(*text))
        # 选择训练或测试用的特征字典
        if self.training:
            text_embed_dict = self.text_embed
        else:
            text_embed_dict = self.test_embed
        # 查找每个类别文本的特征（支持带/的情况，取/前部分）
        text_embeds = torch.stack(
            [text_embed_dict[x.split("/")[0]] for x in text])
        # 不需要梯度，强制为float类型，并放到正确设备
        text_embeds = text_embeds.to(
            self.buff.device).requires_grad_(False).float()
        # 还原为(batch, num_class, dim)格式
        text_embeds = text_embeds.reshape(-1, num_per_batch[0],
                                          text_embeds.shape[-1])
        return text_embeds


@MODELS.register_module()
class MultiModalYOLOBackbone(BaseModule):
    """多模态YOLO骨干网络

    同时处理图像和文本两种模态，支持图像条件的文本编码。

    Args:
        image_model (ConfigType): 图像模型配置
        text_model (ConfigType): 文本模型配置
        frozen_stages (int): 冻结的阶段数
        with_text_model (bool): 是否使用文本模型
        use_savpe (bool): 是否使用SAVPE视觉提示编码器 (默认False)
        savpe_config (dict): SAVPE编码器配置 (默认None)
        init_cfg (OptMultiConfig): 初始化配置
    """

    def __init__(self,
                 image_model: ConfigType,
                 text_model: ConfigType,
                 frozen_stages: int = -1,
                 with_text_model: bool = True,
                 use_savpe: bool = False,
                 savpe_config: dict = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg)
        self.with_text_model = with_text_model
        self.use_savpe = use_savpe

        # 构建图像骨干网络
        self.image_model = MODELS.build(image_model)

        # 构建文本模型
        if self.with_text_model:
            self.text_model = MODELS.build(text_model)
        else:
            self.text_model = None

        # 构建SAVPE编码器
        self.savpe_encoder = None
        if self.use_savpe:
            from yolo_world.models.layers.savpe_encoder import SAVPEEncoder

            # 默认配置: P3, P4, P5通道数和输出维度
            default_savpe_config = {
                'in_channels': [256, 512, 512],  # P3, P4, P5
                'embed_dims': 512,
                'num_groups': 16,
                'output_stride': 8
            }

            # 合并用户配置
            if savpe_config is not None:
                default_savpe_config.update(savpe_config)

            # 创建SAVPE编码器
            self.savpe_encoder = SAVPEEncoder(**default_savpe_config)
            print_log(f"SAVPE Encoder已启用: {default_savpe_config}",
                       logger='current')

        self.frozen_stages = frozen_stages
        self._freeze_stages()

    def _freeze_stages(self):
        """Freeze the parameters of the specified stage so that they are no
        longer updated."""
        if self.frozen_stages >= 0:
            for i in range(self.frozen_stages + 1):
                m = getattr(self.image_model, self.image_model.layers[i])
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True):
        """Convert the model into training mode while keep normalization layer
        frozen."""
        super().train(mode)
        self._freeze_stages()
    
    def extract_global_feature(self, img_feats: Tuple[Tensor]):
        """从多尺度特征提取全局特征

        支持两种模式:
        1. 传统GAP模式 (use_savpe=False): 返回单个全局特征
        2. SAVPE模式 (use_savpe=True): 返回visual_condition和visual_guidance

        Args:
            img_feats: (P3, P4, P5) 多尺度特征
                P3: [B, 256, H/8, W/8]
                P4: [B, 512, H/16, W/16]
                P5: [B, 512, H/32, W/32]

        Returns:
            如果use_savpe=False:
                global_feat: [B, 512] 全局图像特征
            如果use_savpe=True:
                visual_condition: [B, 512] 视觉条件向量 (引导文本聚合)
                visual_guidance: [B, 512, H/8, W/8] 视觉引导特征 (增强backbone)
        """
        if self.use_savpe and self.savpe_encoder is not None:
            # 使用SAVPE编码器提取双输出
            visual_condition, visual_guidance = self.savpe_encoder(img_feats)
            return visual_condition, visual_guidance
        else:
            # 传统GAP方法: 对P5做全局平均池化
            p5 = img_feats[2]  # [B, 512, H/32, W/32]
            global_feat = F.adaptive_avg_pool2d(p5, 1).squeeze(-1).squeeze(-1)  # [B, 512]
            return global_feat

    def forward(self, image: Tensor,
                text: List[List[str]]):
        """前向传播

        Args:
            image: 输入图像 [B, 3, H, W]
            text: 文本描述 [B, num_classes]，每个元素可能是列表

        Returns:
            img_feats: 多尺度图像特征 (P3, P4, P5)
            txt_feats: 文本特征 [B, num_classes, text_channels]
            visual_guidance: 视觉引导特征 [B, 512, H/8, W/8] (仅use_savpe=True时)
                           或 None (use_savpe=False时)
        """
        # 提取多尺度图像特征
        img_feats = self.image_model(image)  # (P3, P4, P5)
        # 0: [B, 256, 80, 80] 1: [B, 512, 40, 40] 2: [B, 512, 20, 20]

        visual_guidance = None

        if text is not None and self.with_text_model:
            # 检查文本模型是否支持图像条件（有adapter或aggregator属性）
            if hasattr(self.text_model, 'adapter') or hasattr(self.text_model, 'aggregator'):
                # 提取全局特征用于条件文本编码
                global_feat_result = self.extract_global_feature(img_feats)

                # 处理两种返回情况
                if self.use_savpe and isinstance(global_feat_result, tuple):
                    # SAVPE模式: (visual_condition, visual_guidance)
                    visual_condition, visual_guidance = global_feat_result
                    txt_feats = self.text_model(text, img_global_feat=visual_condition)
                else:
                    # 传统GAP模式: global_feat
                    global_feat = global_feat_result
                    txt_feats = self.text_model(text, img_global_feat=global_feat)
            else:
                # 标准文本编码（不使用图像条件）
                txt_feats = self.text_model(text)

            return img_feats, txt_feats, visual_guidance
        else:
            return img_feats, None, visual_guidance

    def forward_text(self, text: List[List[str]]) -> Tensor:
        assert self.with_text_model, "forward_text() requires a text model"
        txt_feats = self.text_model(text)
        return txt_feats

    def forward_image(self, image: Tensor) -> Tuple[Tensor]:
        return self.image_model(image)


# 基准adapter
class Adapter(nn.Module):
    def __init__(self,
                 input_size: int,
                 bottleneck_size: int,
                 dropout: float = 0.0,
                 init_scale: float = 1e-3,
                 skip: bool = True,
                 scale: float = 1.0):
        super().__init__()
        self.skip = skip    # 是否使用残差连接
        self.scale = scale  # 缩放因子

        # 下投影层
        self.down_proj = nn.Linear(input_size, bottleneck_size)
        # 激活函数
        self.act = nn.GELU()
        # 上投影层
        self.up_proj = nn.Linear(bottleneck_size, input_size)

        # 初始化参数，使得adapter在训练开始的时候影响比较小
        nn.init.normal_(self.down_proj.weight, std=init_scale)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.normal_(self.up_proj.weight, std=init_scale)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        residual = x

        x = self.down_proj(x)
        x = self.act(x)
        x = self.up_proj(x)

        x = x * self.scale

        # 是否残差连接
        if self.skip:
            x = x + residual

        return x

# 增强版Adapter
class EnhancedAdapter(nn.Module):
    def __init__(self,
                 input_size: int,
                 bottleneck_size: int,
                 dropout: float = 0.0,
                 init_scale: float = 1e-3,
                 skip: bool = True,
                 scale: float = 1.0,
                 add_layer_norm: bool = False):  # 新增：是否添加层归一化
        super().__init__()
        self.skip = skip    # 是否使用残差连接
        self.scale = scale  # 缩放因子
        self.add_layer_norm = add_layer_norm  # 是否添加层归一化

        # 下投影层
        self.down_proj = nn.Linear(input_size, bottleneck_size)
        # 激活函数
        self.act = nn.GELU()
        # 上投影层
        self.up_proj = nn.Linear(bottleneck_size, input_size)
        # 可选的Dropout层
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        # 可选的Layer Normalization
        self.layer_norm = nn.LayerNorm(input_size) if add_layer_norm else None

        # 初始化参数
        nn.init.normal_(self.down_proj.weight, std=init_scale)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.normal_(self.up_proj.weight, std=init_scale)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, mix_weights=None, add_residual_after=False):
        """
        增强版forward方法，支持多种使用模式
        Args:
            x: 输入特征
            mix_weights: 如果提供，则使用权重混合模式(original_weight, adapter_weight)
            add_residual_after: 在混合后是否添加残差连接
        """
        # 保存原始输入用于残差连接
        original_x = x
        
        # 可选的层归一化
        if self.layer_norm is not None:
            x = self.layer_norm(x)
            
        # Adapter处理流程
        x = self.down_proj(x)
        x = self.act(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.up_proj(x)
        x = x * self.scale
        
        # 三种工作模式：
        # 1. 权重混合模式
        if mix_weights is not None:
            original_weight, adapter_weight = mix_weights
            result = original_x * original_weight + x * adapter_weight
            # 混合后再添加残差连接（可选）
            if add_residual_after:
                result = result + original_x
            return result
            
        # 2. 标准模式带残差连接
        if self.skip:
            return x + original_x
            
        # 3. 纯Adapter输出模式（无残差）
        return x


# 修改后的CLIPAdapterLanguageBackbone类  只增加了最后两层的adapter
@MODELS.register_module()
class CLIPAdapterLanguageBackbone(BaseModule):
    def __init__(
            self,
            model_name: str,
            frozen_modules: Sequence[str] = (),
            dropout: float = 0.0,
            use_adapter: bool = False,
            adapter_config: Optional[Dict[str, Any]] = None,
            aggregation_strategy: str = 'weighted_avg',  # 新增：聚合策略选择
            temp_factor: float = 0.07,  # 新增：温度系数
            init_cfg: OptMultiConfig = None
    ) -> None:
        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.use_adapter = use_adapter
        self.adapter_config = adapter_config or {}
        
        # 参数兼容性处理：将'weighted'映射为'weighted_avg'
        if aggregation_strategy == 'weighted':
            aggregation_strategy = 'weighted_avg'
        
        self.aggregation_strategy = aggregation_strategy  # 保存聚合策略
        
        self.temp_factor = temp_factor  # 保存温度系数

        # 加载tokenizer和模型
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name, attention_dropout=dropout)
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)

        # 获取隐藏层大小
        self.hidden_size = self.model.text_model.config.hidden_size

        # 冻结指定模块
        self._freeze_modules()

        # 如果使用adapter，添加到最后两层
        if self.use_adapter:
            self._add_adapters()

        # 为混合策略添加可学习权重参数
        if self.aggregation_strategy == 'learnable_mix':
            self.strategy_weights = nn.Parameter(torch.ones(3) / 3.0)

    def _add_adapters(self):
        """添加增强版adapter到CLIP文本模型"""
        # 获取CLIP模型总层数
        total_layers = len(self.model.text_model.encoder.layers)
        
        # 确定要添加adapter的层
        target_layers = self.adapter_config.get('target_layers', [-2, -1])
        adapter_layers = []
        for layer_idx in target_layers:
            # 处理负索引，转换为正索引
            if layer_idx < 0:
                layer_idx = total_layers + layer_idx
            adapter_layers.append(layer_idx)
        
        # 获取adapter配置
        bottleneck_dim = self.adapter_config.get('bottleneck_dim', 64)
        dropout = self.adapter_config.get('dropout', 0.1)
        init_scale = self.adapter_config.get('init_scale', 1e-3)
        add_layer_norm = self.adapter_config.get('add_layer_norm', False)
        use_enhanced = self.adapter_config.get('use_enhanced_adapter', True)
        
        # 创建adapter
        self.adapters = nn.ModuleDict()
        for layer_idx in adapter_layers:
            if layer_idx >= 0 and layer_idx < total_layers:
                if use_enhanced:
                    self.adapters[f'layer_{layer_idx}'] = EnhancedAdapter(
                        input_size=self.hidden_size,
                        bottleneck_size=bottleneck_dim,
                        dropout=dropout,
                        init_scale=init_scale,
                        skip=True,
                        scale=1.0,
                        add_layer_norm=add_layer_norm
                    )
                else:
                    self.adapters[f'layer_{layer_idx}'] = Adapter(
                        input_size=self.hidden_size,
                        bottleneck_size=bottleneck_dim,
                        dropout=dropout,
                        init_scale=init_scale,
                        skip=True,
                        scale=1.0
                    )

        # 注册钩子
        self._register_hooks(adapter_layers)

    def _register_hooks(self, adapter_layers):
        """为CLIP文本模型注册钩子"""
        transformer_layers = self.model.text_model.encoder.layers
        
        # 获取adapter配置参数
        adapter_weight = self.adapter_config.get('adapter_weight', 0.2)
        original_weight = 1.0 - adapter_weight
        add_residual_after = self.adapter_config.get('add_residual_after', False)
        use_enhanced = self.adapter_config.get('use_enhanced_adapter', True)
        
        print_log(f"Adapter权重: {adapter_weight}, 原始模型权重: {original_weight}",
                   logger='current')
        print_log(f"使用增强版Adapter: {use_enhanced}",
                   logger='current')

        def layer_output_hook(layer_idx):
            def hook(module, input, output):
                # 推理时条件判断
                if not self.training and self.adapter_config.get('disable_adapters_in_inference', False):
                    return output

                layer_key = f'layer_{layer_idx}'
                if layer_key in self.adapters:
                    adapter = self.adapters[layer_key]
                    output_tensor = output[0] if isinstance(output, tuple) else output
                    
                    if use_enhanced:
                        # 使用增强版Adapter的统一接口
                        mix_weights = (original_weight, adapter_weight)
                        modified_output = adapter(output_tensor, 
                                                mix_weights=mix_weights,
                                                add_residual_after=add_residual_after)
                    else:
                        # 使用原始方式处理（保持向后兼容性）
                        # 保存原始输出
                        original_output = output_tensor
                        
                        # 获取adapter的输出（不包含残差连接）
                        adapter_output = adapter.down_proj(output_tensor)
                        adapter_output = adapter.act(adapter_output)
                        adapter_output = adapter.up_proj(adapter_output)
                        adapter_output = adapter_output * adapter.scale
                        
                        # 加权组合
                        modified_output = original_output * original_weight + adapter_output * adapter_weight
                    
                    # 返回修改后的输出
                    return (modified_output,) + output[1:] if isinstance(output, tuple) else modified_output
                return output

            return hook

        # 为选定层注册hook
        for layer_idx in adapter_layers:
            if layer_idx < len(transformer_layers):
                transformer_layers[layer_idx].register_forward_hook(layer_output_hook(layer_idx))


    # def forward(self, text: List[List[str]]) -> Tensor:
    #     """前向传播处理文本

    #     Args:
    #         text (List[List[str]]): 输入文本列表

    #     Returns:
    #         torch.Tensor: 文本特征
    #     """
    #     # 检查每个批次中序列数量是否相等
    #     num_per_batch = [len(t) for t in text]
    #     assert max(num_per_batch) == min(num_per_batch), (
    #         'number of sequences not equal in batch')

    #     # 展平文本列表 展平一次
    #     flat_text = list(itertools.chain(*text))

    #     # 获取每个类别的描述数量
    #     num_descriptions_per_class = [len(t) for t in flat_text]

    #     # 再次展平
    #     flat_text = list(itertools.chain(*flat_text))

    #     # 使用tokenizer处理
    #     tokenized = self.tokenizer(text=flat_text, return_tensors='pt', padding=True)
    #     tokenized = tokenized.to(device=self.model.device)

    #     # 获取文本嵌入
    #     txt_outputs = self.model(**tokenized)
    #     txt_feats = txt_outputs.text_embeds

    #     # 对每个类别的描述进行聚合
    #     start_idx = 0
    #     aggregated_features = []

    #     for num_desc in num_descriptions_per_class:
    #         # 提取当前类别的所有描述特征
    #         class_features = txt_feats[start_idx:start_idx + num_desc]
            
    #         # 只有一个描述时直接使用
    #         if num_desc <= 1:
    #             aggregated_features.append(class_features)
    #             start_idx += num_desc
    #             continue
                
    #         # 根据选择的策略聚合特征
    #         if self.aggregation_strategy == 'weighted_avg':
    #             # 方案1: 加权平均，根据特征相似度赋予权重
    #             center = torch.mean(class_features, dim=0, keepdim=True)
    #             similarities = torch.cosine_similarity(class_features, center, dim=1)
    #             weights = F.softmax(similarities / self.temp_factor, dim=0).unsqueeze(1)
    #             weighted_feature = torch.sum(class_features * weights, dim=0, keepdim=True)
    #             aggregated_features.append(weighted_feature)
                
    #         elif self.aggregation_strategy == 'attention_based':
    #             # 方案2: 基于自注意力的聚合
    #             # 计算类别内部的注意力矩阵
    #             attn_scores = torch.matmul(
    #                 class_features, class_features.transpose(0, 1)) / math.sqrt(self.hidden_size)
    #             attn_probs = F.softmax(attn_scores, dim=-1)
    #             # 应用注意力权重
    #             attended_features = torch.matmul(attn_probs, class_features)
    #             # 取平均作为最终表示
    #             avg_attended = torch.mean(attended_features, dim=0, keepdim=True)
    #             aggregated_features.append(avg_attended)
                
    #         elif self.aggregation_strategy == 'distance_based':
    #             # 方案3: 基于距离的聚合
    #             # 计算类内特征的中心点
    #             center = torch.mean(class_features, dim=0, keepdim=True)
    #             # 计算每个特征到中心的欧氏距离
    #             distances = torch.norm(class_features - center, dim=1)
    #             # 将距离转换为反距离权重 (越近权重越大)
    #             inv_distances = 1.0 / (distances + 1e-8)
    #             weights = F.softmax(inv_distances / self.temp_factor, dim=0).unsqueeze(1)
    #             # 加权聚合
    #             weighted_feature = torch.sum(class_features * weights, dim=0, keepdim=True)
    #             aggregated_features.append(weighted_feature)
                
    #         elif self.aggregation_strategy == 'learnable_mix':
    #             # 方案4: 特别方案 - 可学习混合策略
    #             # 首先计算三种基本策略的结果
                
    #             # 1. 相似度加权
    #             center1 = torch.mean(class_features, dim=0, keepdim=True)
    #             similarities = torch.cosine_similarity(class_features, center1, dim=1)
    #             weights1 = F.softmax(similarities / self.temp_factor, dim=0).unsqueeze(1)
    #             weighted_feature1 = torch.sum(class_features * weights1, dim=0, keepdim=True)
                
    #             # 2. 自注意力聚合
    #             attn_scores = torch.matmul(
    #                 class_features, class_features.transpose(0, 1)) / math.sqrt(self.hidden_size)
    #             attn_probs = F.softmax(attn_scores, dim=-1)
    #             attended_features = torch.matmul(attn_probs, class_features)
    #             weighted_feature2 = torch.mean(attended_features, dim=0, keepdim=True)
                
    #             # 3. 距离加权
    #             center3 = torch.mean(class_features, dim=0, keepdim=True)
    #             distances = torch.norm(class_features - center3, dim=1)
    #             inv_distances = 1.0 / (distances + 1e-8)
    #             weights3 = F.softmax(inv_distances / self.temp_factor, dim=0).unsqueeze(1)
    #             weighted_feature3 = torch.sum(class_features * weights3, dim=0, keepdim=True)
                
    #             # 使用可学习权重混合三种策略
    #             strategy_weights = F.softmax(self.strategy_weights, dim=0)
    #             mixed_feature = (weighted_feature1 * strategy_weights[0] + 
    #                             weighted_feature2 * strategy_weights[1] + 
    #                             weighted_feature3 * strategy_weights[2])
                
    #             aggregated_features.append(mixed_feature)
                
    #         else:
    #             # 默认使用简单平均
    #             avg_feature = torch.mean(class_features, dim=0, keepdim=True)
    #             aggregated_features.append(avg_feature)
            
    #         # 更新起始索引
    #         start_idx += num_desc

    #     # 将所有聚合后的特征拼接在一起
    #     aggregated_txt_feats = torch.cat(aggregated_features, dim=0)

    #     # 归一化特征
    #     aggregated_txt_feats = aggregated_txt_feats / aggregated_txt_feats.norm(p=2, dim=-1, keepdim=True)
    #     txt_feats = aggregated_txt_feats.reshape(-1, num_per_batch[0], aggregated_txt_feats.shape[-1])

    #     return txt_feats

    def forward(self, text: List[List[str]]) -> Tensor:
        """
            如果使用无TBS的使用这个
        """
        try:
            # 检查批次中的序列数量
            num_per_batch = [len(t) for t in text]
            assert max(num_per_batch) == min(num_per_batch), (
                'number of sequences not equal in batch')
            
            # 展平文本列表（只展平一次）
            flattened_text = list(itertools.chain(*text))
            
            # 关键修改：确保我们使用的是字符串而不是列表
            # 如果flattened_text的元素是列表，就取其第一个元素
            processed_text = []
            for t in flattened_text:
                if isinstance(t, list) and len(t) > 0:
                    processed_text.append(t[0])  # 取列表的第一个元素作为字符串
                elif isinstance(t, str):
                    processed_text.append(t)
                else:
                    # 如果既不是列表也不是字符串，尝试转换为字符串
                    processed_text.append(str(t))
            
            # 使用处理后的文本进行分词
            tokenized = self.tokenizer(text=processed_text, return_tensors='pt', padding=True)
            tokenized = tokenized.to(device=self.model.device)
            
            # 获取文本嵌入
            txt_outputs = self.model(**tokenized)
            txt_feats = txt_outputs.text_embeds
            txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
            txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
            return txt_feats
        except Exception as e:
            import logging as _logging
            _logging.getLogger(__name__).error(
                "forward方法中发生错误: %s", e, exc_info=True)
            raise

    def _freeze_modules(self):
        """冻结指定的模块"""
        if len(self.frozen_modules) == 0:
            return

        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return

        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        """设置模型为训练模式，同时保持冻结的模块为评估模式"""
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class LLaMALanguageBackbone(BaseModule):
    """LLaMA-based Language Backbone for YOLO-World
    
    This class implements a LLaMA-7B text encoder that can replace CLIP text encoder.
    It provides the same interface as CLIP encoders but with enhanced language understanding.
    
    Args:
        model_name (str): LLaMA model name, default 'meta-llama/Llama-2-7b-hf'
        frozen_modules (list): List of module names to freeze
        dropout (float): Dropout rate for text encoder
        embed_dims (int): Output embedding dimensions, default 512 to match CLIP
        aggregation_method (str): Method to aggregate token features ('mean', 'max', 'last')
        max_length (int): Maximum text sequence length
        use_lora (bool): Whether to use LoRA fine-tuning
        lora_r (int): LoRA rank
        lora_alpha (int): LoRA alpha scaling factor
        lora_dropout (float): LoRA dropout rate
        lora_target_modules (list): Target modules for LoRA
        init_cfg (dict): Initialization config
    """
    
    def __init__(self,
                 model_name: str = 'meta-llama/Llama-2-7b-hf',
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 embed_dims: int = 512,
                 aggregation_method: str = 'mean',
                 max_length: int = 512,
                 use_lora: bool = False,
                 lora_r: int = 8,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.1,
                 lora_target_modules: List[str] = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.aggregation_method = aggregation_method
        self.max_length = max_length
        self.use_lora = use_lora
        
        from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
            
        self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
        # 确保tokenizer有pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        llama_config = LlamaConfig.from_pretrained(model_name)
        self.model = LlamaModel.from_pretrained(model_name, config=llama_config)

        # # 初始化LLaMA tokenizer和模型
        # try:
        #     from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
            
        #     self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
        #     # 确保tokenizer有pad_token
        #     if self.tokenizer.pad_token is None:
        #         self.tokenizer.pad_token = self.tokenizer.eos_token
                
        #     llama_config = LlamaConfig.from_pretrained(model_name)
        #     self.model = LlamaModel.from_pretrained(model_name, config=llama_config)
            
        
        # 添加投影层将模型的输出映射到目标维度
        if hasattr(self.model.config, 'hidden_size'):
            model_hidden_size = self.model.config.hidden_size
        else:
            model_hidden_size = 768  # 默认值
            
        self.projection = nn.Linear(model_hidden_size, embed_dims)
        
        # 可选的LoRA微调
        if use_lora:
            self._setup_lora(lora_r, lora_alpha, lora_dropout, lora_target_modules)
        
        # 冻结指定模块
        self._freeze_modules()
        
    def _setup_lora(self, lora_r: int, lora_alpha: int, lora_dropout: float, 
                    lora_target_modules: List[str]):
        """设置LoRA微调"""
        try:
            from peft import get_peft_model, LoraConfig
            
            if lora_target_modules is None:
                # LLaMA的注意力模块
                lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
            
            peft_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                task_type=None,
                target_modules=lora_target_modules
            )
            
            self.model = get_peft_model(self.model, peft_config)
            
            # 冻结原始权重，只训练LoRA参数
            for name, param in self.model.named_parameters():
                if "lora_" not in name:
                    param.requires_grad = False
                    
            print_log(f"LoRA enabled with r={lora_r}, alpha={lora_alpha}",
                       logger='current')
            
        except ImportError:
            print_log("Warning: PEFT library not available, LoRA disabled",
                       logger='current')
            self.use_lora = False
    
    def forward(self, text: List[List[str]]) -> Tensor:
        """前向传播处理文本
        
        Args:
            text: 嵌套文本列表，格式为 [[class1_desc1, class1_desc2], [class2_desc1], ...]
            
        Returns:
            Tensor: 形状为 (batch_size, num_classes, embed_dims) 的文本特征
        """
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        
        # 展平文本列表
        flattened_text = list(itertools.chain(*text))
        
        # 处理混合类型输入：确保所有元素都是字符串
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])  # 取列表第一个元素
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))  # 强制转换为字符串
        
        # 分词并移动到设备
        tokenized = self.tokenizer(
            text=processed_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        tokenized = tokenized.to(device=self.model.device)
        
        # 获取LLaMA输出
        if len(self.frozen_modules) > 0 and "all" in self.frozen_modules:
            with torch.no_grad():
                outputs = self.model(**tokenized, output_hidden_states=True)
        else:
            outputs = self.model(**tokenized, output_hidden_states=True)
        
        # 提取文本特征
        hidden_states = outputs.last_hidden_state  # Shape: (batch_size, seq_len, hidden_size)
        
        # 根据聚合方法获取句子级特征
        if self.aggregation_method == 'mean':
            # 使用attention mask计算有效token的平均值
            attention_mask = tokenized.get('attention_mask', None)
            if attention_mask is not None:
                # 扩展attention_mask维度以匹配hidden_states
                attention_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                sum_embeddings = torch.sum(hidden_states * attention_mask_expanded, dim=1)
                sum_mask = torch.clamp(attention_mask_expanded.sum(dim=1), min=1e-9)
                txt_feats = sum_embeddings / sum_mask
            else:
                txt_feats = hidden_states.mean(dim=1)
        elif self.aggregation_method == 'max':
            txt_feats = hidden_states.max(dim=1)[0]
        elif self.aggregation_method == 'last':
            # 使用最后一个非padding token的特征
            attention_mask = tokenized.get('attention_mask', None)
            if attention_mask is not None:
                sequence_lengths = attention_mask.sum(dim=1) - 1  # -1 for 0-indexing
                txt_feats = hidden_states[torch.arange(hidden_states.size(0)), sequence_lengths]
            else:
                txt_feats = hidden_states[:, -1, :]  # 使用最后一个token
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # L2归一化（添加eps防止除零造成NaN）
        txt_feats = F.normalize(txt_feats, p=2, dim=-1, eps=1e-6)
        
        # 重塑为期望的形状 (batch_size, num_classes, embed_dims)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        
        return txt_feats
    
    def _freeze_modules(self):
        """冻结指定的模块"""
        if len(self.frozen_modules) == 0:
            return
            
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
            
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break
    
    def train(self, mode=True):
        """设置模型为训练模式，同时保持冻结的模块为评估模式"""
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class QwenPromptLearningBackbone(BaseModule):
    """Qwen with Prompt Learning for YOLO-World
    
    实现Soft Prompt + Descriptive Text策略：
    - 可学习的prompt embeddings
    - 使用详细的类别描述文本
    - 仅训练prompt参数，冻结Qwen模型
    
    Args:
        model_name (str): Qwen model name, default "Qwen/Qwen2-0.5B"
        embed_dims (int): Output embedding dimensions, default 512
        prompt_length (int): Number of learnable prompt tokens, default 10
        prompt_init (str): Prompt initialization method ("random", "pretrained")
        prompt_dropout (float): Dropout rate for prompt embeddings
        use_descriptive_text (bool): Whether to use descriptive text
        descriptive_text_path (str): Path to descriptive text JSON file
        frozen_modules (list): List of module names to freeze (default ["all"])
        aggregation_method (str): Method to aggregate token features ("mean", "max", "last")
        max_length (int): Maximum text sequence length
        init_cfg (dict): Initialization config
    """
    
    def __init__(self,
                 model_name: str = "Qwen/Qwen2-0.5B",
                 embed_dims: int = 512,
                 prompt_length: int = 10,
                 prompt_init: str = "random",
                 prompt_dropout: float = 0.1,
                 use_descriptive_text: bool = True,
                 descriptive_text_path: str = None,
                 frozen_modules: Sequence[str] = ("all",),
                 aggregation_method: str = "mean",
                 max_length: int = 512,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg=init_cfg)
        
        # 检查Qwen2是否可用
        if not QWEN2_AVAILABLE:
            raise ImportError(f"Qwen2模型不可用。请升级transformers到>=4.37.0版本以支持Qwen2模型。")
        
        self.embed_dims = embed_dims
        self.prompt_length = prompt_length
        self.prompt_init = prompt_init
        self.prompt_dropout = prompt_dropout
        self.frozen_modules = frozen_modules
        self.aggregation_method = aggregation_method
        self.max_length = max_length
        
        # 加载Qwen2模型和tokenizer
        self.tokenizer = Qwen2Tokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        qwen_config = Qwen2Config.from_pretrained(model_name)
        self.model = Qwen2Model.from_pretrained(model_name, config=qwen_config)
        
        # 获取模型的hidden size
        self.hidden_size = qwen_config.hidden_size
        
        # 创建可学习的prompt embeddings
        self._init_prompt_embeddings()
        
        # 创建投影层
        self.projection = nn.Linear(self.hidden_size, embed_dims)
        
        # Dropout层
        self.prompt_dropout_layer = nn.Dropout(prompt_dropout)
        
        # 冻结Qwen模型参数
        self._freeze_modules()
    
    def _init_prompt_embeddings(self):
        """初始化prompt embeddings"""
        if self.prompt_init == "random":
            # 更稳定的随机初始化
            self.prompt_embeddings = nn.Parameter(
                torch.zeros(self.prompt_length, self.hidden_size)
            )
            # 使用更保守的Xavier初始化
            nn.init.xavier_uniform_(self.prompt_embeddings, gain=0.01)  # 进一步降低gain
        elif self.prompt_init == "pretrained":
            # 使用预训练token的平均值初始化，更安全的方式
            sample_text = "medical cell detection image analysis"
            tokenized = self.tokenizer(sample_text, return_tensors="pt")
            with torch.no_grad():
                # 直接使用embed_tokens避免完整前向传播
                sample_embeds = self.model.embed_tokens(tokenized["input_ids"])
                # 确保数值稳定性
                init_embeds = torch.clamp(sample_embeds.mean(dim=1), -1.0, 1.0)
                init_embeds = init_embeds.expand(self.prompt_length, -1)
            self.prompt_embeddings = nn.Parameter(init_embeds.detach().clone())
        else:
            raise ValueError(f"Unknown prompt initialization method: {self.prompt_init}")
    
    def _freeze_modules(self):
        """冻结Qwen模型的所有参数"""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def forward_tokenized(self, text: List[List[str]]):
        """处理文本并返回tokenized结果"""
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            "number of sequences not equal in batch")
        
        # 简化的文本处理
        flattened_text = list(itertools.chain(*text))
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))
        flattened_text = processed_text
        
        # Tokenize文本
        tokenized = self.tokenizer(
            flattened_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length - self.prompt_length  # 为prompt预留空间
        )
        tokenized = tokenized.to(self.model.device)
        return tokenized, num_per_batch
    
    def forward(self, text: List[List[str]]) -> Tensor:
        """前向传播，结合soft prompt和描述文本"""
        tokenized, num_per_batch = self.forward_tokenized(text)
        total_sequences = tokenized["input_ids"].shape[0]  # 这是 batch_size * num_classes
        actual_batch_size = len(text)  # 真实的batch size
        num_classes = num_per_batch[0]  # 每个batch的类别数
        
        # 获取文本的token embeddings
        text_embeds = self.model.embed_tokens(tokenized["input_ids"])
        
        # 优化：所有序列共享相同的prompt（class-agnostic prompt）
        # 使用广播而不是显式扩展以节省显存
        shared_prompt = self.prompt_embeddings.unsqueeze(0)  # (1, prompt_length, hidden_size)
        shared_prompt = self.prompt_dropout_layer(shared_prompt)
        # 使用repeat而不是expand - repeat会创建实际的副本但在某些情况下更稳定
        prompt_embeds = shared_prompt.repeat(total_sequences, 1, 1)
        
        # 拼接prompt和文本embeddings
        full_embeds = torch.cat([prompt_embeds, text_embeds], dim=1)
        
        # 创建attention mask
        prompt_mask = torch.ones(total_sequences, self.prompt_length, device=full_embeds.device)
        full_mask = torch.cat([prompt_mask, tokenized["attention_mask"]], dim=1)
        
        # Forward through Qwen model
        outputs = self.model(
            inputs_embeds=full_embeds,
            attention_mask=full_mask
        )
        
        # 获取输出特征
        hidden_states = outputs.last_hidden_state
        
        # 聚合特征（只考虑文本部分，不包括prompt）
        text_start_idx = self.prompt_length
        text_hidden_states = hidden_states[:, text_start_idx:, :]
        text_mask = tokenized["attention_mask"]
        
        # 根据聚合方法处理特征
        if self.aggregation_method == "mean":
            if text_mask is not None:
                # 计算masked mean，增强数值稳定性
                mask_expanded = text_mask.unsqueeze(-1).expand(text_hidden_states.size()).float()
                sum_embeddings = torch.sum(text_hidden_states * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-6)  # 增大最小值防止不稳定
                txt_feats = sum_embeddings / sum_mask
                # 添加NaN检查和修复
                nan_mask = torch.isnan(txt_feats)
                if nan_mask.any():
                    txt_feats = torch.where(nan_mask, torch.zeros_like(txt_feats), txt_feats)
            else:
                txt_feats = text_hidden_states.mean(dim=1)
        elif self.aggregation_method == "max":
            txt_feats = text_hidden_states.max(dim=1)[0]
        elif self.aggregation_method == "last":
            # 使用最后一个非padding token的特征
            if text_mask is not None:
                sequence_lengths = text_mask.sum(dim=1) - 1  # -1 for 0-indexing
                sequence_lengths = torch.clamp(sequence_lengths, min=0)  # 防止负索引
                txt_feats = text_hidden_states[torch.arange(text_hidden_states.size(0)), sequence_lengths]
            else:
                txt_feats = text_hidden_states[:, -1, :]
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        # 投影到目标维度
        txt_feats = self.projection(txt_feats)
        
        # 更稳定的L2归一化
        # 先检查并修复任何NaN或inf值
        txt_feats = torch.where(torch.isnan(txt_feats) | torch.isinf(txt_feats), 
                               torch.zeros_like(txt_feats), txt_feats)
        
        # L2归一化，使用更大的eps和安全检查
        norms = torch.norm(txt_feats, p=2, dim=-1, keepdim=True)
        norms = torch.clamp(norms, min=1e-4)  # 防止范数过小
        txt_feats = txt_feats / norms
        
        # 重塑为期望的形状
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        
        return txt_feats
    
    def get_prompt_embeddings(self):
        """获取当前的prompt embeddings（用于可视化或分析）"""
        return self.prompt_embeddings.detach()
    
    def train(self, mode=True):
        """设置训练模式，但保持Qwen模型为eval模式"""
        super().train(mode)
        # 始终保持Qwen模型为eval模式
        self.model.eval()
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()


# --------------- Conch病理学文本编码器 -----------------
@MODELS.register_module()
class ConchLanguageBackbone(BaseModule):
    """Conch-based Language Backbone for YOLO-World

    Conch (CONtrastive learning from Captions for Histopathology) is a visual-language
    foundation model specifically designed for computational pathology. It was pretrained
    on 1.17M histopathology image-caption pairs and achieves state-of-the-art performance
    on pathology image understanding tasks.

    This implementation uses Conch's text encoder to generate medical/pathology-specific
    text embeddings for the 24 medical cell types in this project.

    Architecture:
        - Text Encoder: L12-E768-H12 (110M params)
        - Output dimension: 512 (same as CLIP for compatibility)
        - Based on OpenCLIP architecture

    Args:
        model_name (str): Conch model identifier, default 'conch_ViT-B-16'
        hf_auth_token (str): HuggingFace authentication token (required for download)
        frozen_modules (Sequence[str]): List of module names to freeze
        dropout (float): Dropout rate (default 0.0)
        embed_dims (int): Output embedding dimensions (default 512)
        max_length (int): Maximum text sequence length (default 77, same as CLIP)
        init_cfg (OptMultiConfig): Initialization config

    Examples:
        >>> # Basic usage with frozen encoder
        >>> text_model = ConchLanguageBackbone(
        ...     model_name='conch_ViT-B-16',
        ...     hf_auth_token='your_hf_token',
        ...     frozen_modules=['all']
        ... )
        >>>
        >>> # Trainable encoder for fine-tuning
        >>> text_model = ConchLanguageBackbone(
        ...     hf_auth_token='your_hf_token',
        ...     frozen_modules=[]
        ... )

    Note:
        - Requires registration on HuggingFace and agreeing to Conch's terms of use
        - Install conch package: pip install conch-fork
        - Model weights: hf_hub:MahmoodLab/conch
        - For academic research use only (non-commercial)
    """

    def __init__(self,
                 model_name: str = 'conch_ViT-B-16',
                 hf_auth_token: str = None,
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 embed_dims: int = 512,
                 max_length: int = 77,
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(init_cfg=init_cfg)

        # 检查Conch是否可用
        if not CONCH_AVAILABLE:
            raise ImportError(
                "Conch模型不可用。请安装conch包:\n"
                "  pip install conch-fork\n"
                "并确保已在HuggingFace上注册并同意使用条款。"
            )

        if hf_auth_token is None:
            raise ValueError(
                "需要HuggingFace认证token才能下载Conch模型。\n"
                "请前往 https://huggingface.co/MahmoodLab/CONCH 注册并获取token，\n"
                "然后设置 hf_auth_token='your_token'"
            )

        self.frozen_modules = frozen_modules
        self.embed_dims = embed_dims
        self.max_length = max_length
        self.hf_auth_token = hf_auth_token

        print_log(f"Loading Conch model: {model_name}",
                   logger='current')
        print_log("Note: This may take a few minutes for first-time download...",
                   logger='current')

        # 使用Conch的专用API加载模型
        try:
            # create_model_from_pretrained 第一个参数是model_cfg，第二个是checkpoint_path
            # 正确的调用方式：model_cfg='conch_ViT-B-16', checkpoint_path='hf_hub:...'
            self.model, self.preprocess = create_model_from_pretrained(
                model_cfg=model_name,  # 'conch_ViT-B-16'
                checkpoint_path="hf_hub:MahmoodLab/conch",
                hf_auth_token=hf_auth_token
            )
            # 获取tokenizer（不需要参数）
            self.tokenizer = get_tokenizer()
            print_log("✓ Conch model loaded successfully!",
                       logger='current')
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Conch model. Error: {str(e)}\n"
                "Please check:\n"
                "1. HuggingFace token is valid\n"
                "2. You have agreed to the model terms at https://huggingface.co/MahmoodLab/CONCH\n"
                "3. conch package is correctly installed"
            )

        # 冻结模块
        self._freeze_modules()

        print_log(f"Conch Text Encoder initialized:",
                   logger='current')
        print_log(f"  - Architecture: L12-E768-H12 (110M params)",
                   logger='current')
        print_log(f"  - Output dims: {embed_dims}",
                   logger='current')
        print_log(f"  - Frozen: {len(frozen_modules) > 0}",
                   logger='current')
        print_log(f"  - Specialized for: Pathology/Medical images",
                   logger='current')

    def _freeze_modules(self):
        """冻结指定的模块"""
        if len(self.frozen_modules) == 0:
            # 不冻结任何模块
            return

        if self.frozen_modules[0] == "all":
            # 冻结所有模块
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return

        # 冻结指定模块
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def forward(self, text: List[List[str]]) -> Tensor:
        """前向传播处理文本

        Args:
            text (List[List[str]]): 批量文本列表
                格式: [[class1, class2, ...], [class1, class2, ...], ...]
                每个batch包含num_classes个类别描述

        Returns:
            Tensor: 文本特征 [batch_size, num_classes, embed_dims]
        """
        # 检查输入格式
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')

        # 展平文本列表
        flattened_text = list(itertools.chain(*text))

        # 处理混合类型输入：确保所有元素都是字符串
        processed_text = []
        for t in flattened_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])  # 取列表第一个元素
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))  # 强制转换为字符串

        # 使用Conch的tokenizer进行分词
        # Conch使用类似CLIP的tokenization方式
        # 重要: 需要 padding=True 确保所有序列长度一致
        tokenized = self.tokenizer(processed_text, padding=True)

        # 将tokenized的list转换为tensor
        # Conch tokenizer返回BatchEncoding，其中的值是list而非tensor
        device = next(self.model.parameters()).device
        tokenized_tensor = {}
        for key, value in tokenized.items():
            if isinstance(value, list):
                # 转换list为tensor
                tokenized_tensor[key] = torch.tensor(value, device=device)
            else:
                # 如果已经是tensor，直接移到设备
                tokenized_tensor[key] = value.to(device=device)
        # Conch的encode_text只需要input_ids，不需要整个dict
        input_ids = tokenized_tensor['input_ids']

        # 使用Conch的encode_text方法获取文本嵌入
        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                # Conch的encode_text返回归一化的特征
                txt_feats = self.model.encode_text(
                    input_ids,
                    normalize=True  # Conch默认进行L2归一化
                )
        else:
            txt_feats = self.model.encode_text(
                input_ids,
                normalize=True
            )

        # txt_feats shape: [total_texts, 512]
        # 重塑为 [batch_size, num_classes, embed_dims]
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])

        return txt_feats

    def train(self, mode=True):
        """设置训练模式"""
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class ImageConditionedConchLanguageBackbone(BaseModule):
    """Image-Conditioned Conch Language Backbone for Medical Cell Detection

    结合了两个强大的特性：
    1. Conch的病理学专用知识（1.17M病理图像预训练）
    2. 图像条件适配器（根据输入图像动态调整文本理解）

    核心思想：
    - Conch提供强大的医学术语理解能力
    - Image-Conditioned Adapter根据当前图像特征动态加权多个文本描述
    - 适用于医学细胞检测中的细微差异识别（如ascus vs asch vs lsil）

    与ImageConditionedCLIPLanguageBackbone的差异：
    - 使用Conch编码器（医学专用）替代CLIP（通用）
    - 更小的adapter（128 vs 256）- Conch已有强先验
    - 更高的dropout（0.2 vs 0.1）- 防止医学数据过拟合
    - 更低的温度（0.05 vs 0.07）- Conch更准确，用更sharp权重
    - 更长的warmup（2000 vs 1000）- Conch对医学数据敏感

    Args:
        model_name (str): Conch模型名称，默认'conch_ViT-B-16'
        hf_auth_token (str): HuggingFace认证token（必需）
        frozen_modules (Sequence[str]): 冻结的模块列表
        dropout (float): Conch的dropout率
        img_channels (int): 图像特征维度（P5层），默认512
        adapter_hidden_dim (int): Adapter MLP隐藏层维度，默认128
        adapter_dropout (float): Adapter dropout率，默认0.2
        temperature (float): Softmax温度系数，默认0.05
        enable_adapter (bool): 是否启用adapter，默认True
        warmup_steps (int): Warmup步数，默认2000
        use_layer_norm (bool): Adapter是否使用LayerNorm，默认True
        use_residual (bool): Adapter是否使用残差连接，默认True
        embed_dims (int): 输出嵌入维度，默认512
        max_length (int): 最大文本序列长度，默认77
        init_cfg (OptMultiConfig): 初始化配置

    Examples:
        >>> # 标准使用（医学细胞检测）
        >>> text_model = ImageConditionedConchLanguageBackbone(
        ...     model_name='conch_ViT-B-16',
        ...     hf_auth_token='your_hf_token',
        ...     frozen_modules=['all'],
        ...     enable_adapter=True,
        ...     warmup_steps=2000
        ... )
        >>>
        >>> # 消融实验：关闭adapter（退化为纯Conch）
        >>> text_model = ImageConditionedConchLanguageBackbone(
        ...     hf_auth_token='your_hf_token',
        ...     enable_adapter=False
        ... )

    Note:
        - 需要TBS知识库（多描述JSON文件）和ALLLoadText数据加载器
        - 显存增加约800MB-1.2GB（相比纯Conch）
        - 预期mAP提升1-3%，稀有类别AP提升3-5%
    """

    def __init__(self,
                 model_name: str = 'conch_ViT-B-16',
                 hf_auth_token: str = None,
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 img_channels: int = 512,
                 adapter_hidden_dim: int = 128,  # 比CLIP版本更小
                 adapter_dropout: float = 0.2,   # 更高dropout
                 temperature: float = 0.05,      # 更低温度
                 enable_adapter: bool = True,
                 warmup_steps: int = 2000,       # 更长warmup
                 use_layer_norm: bool = True,
                 use_residual: bool = True,
                 embed_dims: int = 512,
                 max_length: int = 77,
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(init_cfg=init_cfg)

        # 检查Conch是否可用
        if not CONCH_AVAILABLE:
            raise ImportError(
                "Conch模型不可用。请安装conch包:\n"
                "  pip install conch-fork\n"
                "并确保已在HuggingFace上注册并同意使用条款。"
            )

        if hf_auth_token is None:
            raise ValueError(
                "需要HuggingFace认证token才能下载Conch模型。\n"
                "请前往 https://huggingface.co/MahmoodLab/CONCH 注册并获取token，\n"
                "然后设置 hf_auth_token='your_token'"
            )

        self.frozen_modules = frozen_modules
        self.img_channels = img_channels
        self.temperature = temperature
        self.enable_adapter = enable_adapter
        self.warmup_steps = warmup_steps
        self.embed_dims = embed_dims
        self.max_length = max_length
        self.hf_auth_token = hf_auth_token

        print_log(f"Loading Image-Conditioned Conch model: {model_name}",
                   logger='current')
        print_log("Note: This may take a few minutes for first-time download...",
                   logger='current')

        # 使用Conch的专用API加载模型
        try:
            self.model, self.preprocess = create_model_from_pretrained(
                model_name,
                "hf_hub:MahmoodLab/conch",
                hf_auth_token=hf_auth_token
            )
            # 获取tokenizer
            self.tokenizer = get_tokenizer()
            print_log("✓ Conch model loaded successfully!",
                       logger='current')
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Conch model. Error: {str(e)}\n"
                "Please check:\n"
                "1. HuggingFace token is valid\n"
                "2. You have agreed to the model terms at https://huggingface.co/MahmoodLab/CONCH\n"
                "3. conch package is correctly installed"
            )

        # 获取Conch文本特征维度（与CLIP相同：512）
        self.text_channels = embed_dims

        # 创建图像条件适配器
        if self.enable_adapter:
            from yolo_world.models.layers.image_conditioned_adapter import ImageConditionedTextAdapter
            self.adapter = ImageConditionedTextAdapter(
                img_channels=img_channels,
                text_channels=self.text_channels,
                hidden_dim=adapter_hidden_dim,
                dropout=adapter_dropout,
                use_layer_norm=use_layer_norm,
                use_residual=use_residual
            )
            print_log(f"ImageConditioned Adapter initialized with {self.adapter.get_num_params():,} parameters",
                       logger='current')
            print_log(f"  - Hidden dim: {adapter_hidden_dim} (smaller than CLIP for Conch)",
                       logger='current')
            print_log(f"  - Dropout: {adapter_dropout} (higher to prevent medical data overfitting)",
                       logger='current')
            print_log(f"  - Temperature: {temperature} (lower for sharper weights)",
                       logger='current')
            print_log(f"  - Warmup steps: {warmup_steps} (longer for stable Conch fine-tuning)",
                       logger='current')
            print_log(f"  - LayerNorm: {use_layer_norm}, Residual: {use_residual}",
                       logger='current')
        else:
            self.adapter = None
            print_log("Adapter disabled - using pure Conch encoding",
                       logger='current')

        # 注册warmup步数计数器
        self.register_buffer('adapter_global_step', torch.tensor(0, dtype=torch.long))

        # 冻结Conch参数
        self._freeze_modules()

        print_log(f"Image-Conditioned Conch Text Encoder initialized:",
                   logger='current')
        print_log(f"  - Architecture: L12-E768-H12 (110M params)",
                   logger='current')
        print_log(f"  - Output dims: {embed_dims}",
                   logger='current')
        print_log(f"  - Frozen: {len(frozen_modules) > 0}",
                   logger='current')
        print_log(f"  - Specialized for: Pathology/Medical images",
                   logger='current')
        print_log(f"  - Image-conditioned: {enable_adapter}",
                   logger='current')

    def _freeze_modules(self):
        """冻结Conch模型参数"""
        if len(self.frozen_modules) == 0:
            return

        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return

        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def forward(self, text: List[List[str]], img_global_feat: torch.Tensor = None) -> Tensor:
        """前向传播处理文本（支持图像条件）

        Args:
            text: 批量文本列表 [batch_size, num_classes]
                  每个元素是List[str]，包含该类别的多个描述
                  例如: [[["normal", "normal cell"], ["ascus"]], ...]
            img_global_feat: 图像全局特征 [batch_size, img_channels]
                           从backbone的P5层池化得到

        Returns:
            txt_feats: 文本特征 [batch_size, num_classes, text_channels]
        """
        # 获取batch和类别数量
        batch_size = len(text)
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        num_classes = num_per_batch[0]

        # Step 1: 收集所有描述并记录结构
        all_descriptions = []
        desc_structure = []  # 记录每个batch-class的描述数量

        for batch_texts in text:  # 遍历batch
            for class_descs in batch_texts:  # 遍历类别
                # 处理类别描述（可能是列表或单个字符串）
                if isinstance(class_descs, list):
                    if len(class_descs) == 0:
                        class_descs = [""]  # 空描述
                    # 确保都是字符串
                    processed_descs = []
                    for desc in class_descs:
                        if isinstance(desc, str):
                            processed_descs.append(desc)
                        elif isinstance(desc, list) and len(desc) > 0:
                            processed_descs.append(str(desc[0]))
                        else:
                            processed_descs.append("")
                    all_descriptions.extend(processed_descs)
                    desc_structure.append(len(processed_descs))
                elif isinstance(class_descs, str):
                    all_descriptions.append(class_descs)
                    desc_structure.append(1)
                else:
                    all_descriptions.append("")
                    desc_structure.append(1)

        # Step 2: 使用Conch编码所有描述
        if len(all_descriptions) > 0:
            # 使用Conch的tokenizer
            tokenized = self.tokenizer(all_descriptions, padding=True)

            # 转换为tensor
            device = next(self.model.parameters()).device
            tokenized_tensor = {}
            for key, value in tokenized.items():
                if isinstance(value, list):
                    tokenized_tensor[key] = torch.tensor(value, device=device)
                else:
                    tokenized_tensor[key] = value.to(device=device)

            input_ids = tokenized_tensor['input_ids']

            # 使用Conch编码
            if len(self.frozen_modules) > 0:
                with torch.no_grad():
                    all_desc_embeddings = self.model.encode_text(
                        input_ids,
                        normalize=True  # Conch默认归一化
                    )
            else:
                all_desc_embeddings = self.model.encode_text(
                    input_ids,
                    normalize=True
                )

            # [total_descriptions, text_channels]
            all_desc_embeddings = all_desc_embeddings.float()
        else:
            # 空描述情况
            device = next(self.model.parameters()).device
            all_desc_embeddings = torch.zeros(
                (1, self.text_channels),
                device=device,
                dtype=torch.float32
            )
            desc_structure = [1] * (batch_size * num_classes)

        # Step 3: 根据是否有图像特征进行不同处理
        if img_global_feat is not None and self.enable_adapter and self.adapter is not None:
            # 使用图像条件加权聚合（带Warmup策略）
            # 生成条件向量 [B, text_channels]
            device = next(self.model.parameters()).device
            condition = self.adapter(img_global_feat.to(device))
            # 归一化条件向量，为余弦相似度做准备
            condition = condition / (condition.norm(p=2, dim=-1, keepdim=True) + 1e-6)

            # 计算warmup系数
            if self.training and self.warmup_steps > 0:
                warmup_alpha = min(1.0, self.adapter_global_step.item() / self.warmup_steps)
            else:
                warmup_alpha = 1.0  # 推理时或不使用warmup时，完全使用adapter

            aggregated = []
            desc_idx = 0
            temp = max(self.temperature, 1e-6)

            for batch_idx in range(batch_size):
                for class_idx in range(num_classes):
                    num_desc = desc_structure[batch_idx * num_classes + class_idx]

                    if num_desc == 1:
                        # 只有一个描述，直接使用
                        aggregated.append(all_desc_embeddings[desc_idx])
                        desc_idx += 1
                    else:
                        # 多个描述，使用adapter加权
                        class_embeds = all_desc_embeddings[desc_idx:desc_idx+num_desc]  # [num_desc, D] 已L2归一化

                        # 计算adapter加权embedding
                        # scores: [num_desc]，表示每个描述与条件向量的相似度
                        scores = torch.matmul(class_embeds, condition[batch_idx].unsqueeze(-1)).squeeze(-1)
                        weights = F.softmax(scores / temp, dim=0)  # [num_desc]
                        weighted_emb = (class_embeds * weights.unsqueeze(-1)).sum(0)  # [D]

                        # Warmup策略：在简单平均和adapter加权之间插值
                        if warmup_alpha < 1.0:
                            avg_emb = class_embeds.mean(0)
                            final_emb = warmup_alpha * weighted_emb + (1.0 - warmup_alpha) * avg_emb
                            aggregated.append(final_emb)
                        else:
                            aggregated.append(weighted_emb)

                        desc_idx += num_desc

            txt_feats = torch.stack(aggregated)  # [batch_size * num_classes, text_channels]

            # 训练时更新adapter_global_step
            if self.training:
                self.adapter_global_step += 1

        else:
            # 无图像条件时，简单平均多个描述
            aggregated = []
            desc_idx = 0

            for batch_idx in range(batch_size):
                for class_idx in range(num_classes):
                    num_desc = desc_structure[batch_idx * num_classes + class_idx]

                    if num_desc == 1:
                        aggregated.append(all_desc_embeddings[desc_idx])
                    else:
                        class_embeds = all_desc_embeddings[desc_idx:desc_idx+num_desc]
                        aggregated.append(class_embeds.mean(0))

                    desc_idx += num_desc

            txt_feats = torch.stack(aggregated)  # [batch_size * num_classes, text_channels]

        # 归一化并reshape
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        txt_feats = txt_feats.reshape(batch_size, num_classes, self.text_channels)

        return txt_feats

    def train(self, mode=True):
        """设置训练模式"""
        super().train(mode)
        self._freeze_modules()


# --------------- BiomedCLIP -----------------
@MODELS.register_module()
class BiomedCLIPLanguageBackbone(BaseModule):
    """BiomedCLIP text encoder for biomedical domain.

    Uses microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
    - Text encoder: PubMedBERT (domain-specific, trained on 15M biomedical image-text pairs)
    - Output dim: 512

    Args:
        model_name (str): HuggingFace model name or path.
        frozen_modules (Sequence[str]): Modules to freeze. Use ('all',) to freeze all.
        init_cfg (OptMultiConfig): Initialization config.
    """

    def __init__(self,
                 model_name: str = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
                 frozen_modules: Sequence[str] = ('all',),
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg=init_cfg)

        if not OPEN_CLIP_AVAILABLE:
            raise ImportError(
                'open_clip is not available. Please install: '
                'pip install open_clip_torch>=2.23.0'
            )

        self.frozen_modules = frozen_modules

        # 加载模型和tokenizer
        self.model, _ = open_clip.create_model_from_pretrained(
            model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self._freeze_modules()

        # 缓存设备引用和冻结模式的文本特征字典
        self._device = None
        self._feat_cache = {}

    def _get_device(self):
        if self._device is None:
            self._device = next(self.model.parameters()).device
        return self._device

    def _encode_texts(self, texts):
        """编码文本列表并返回 L2 归一化的特征."""
        tokens = self.tokenizer(texts)
        tokens = tokens.to(self._get_device())
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def forward(self, text: List[List[str]]) -> Tensor:
        """Forward pass for text encoding.

        Args:
            text: Nested list of text descriptions.
                  Format: [[cls1_desc, ...], [cls2_desc, ...], ...]

        Returns:
            Tensor: Text features [batch_size, num_classes, 512]
        """
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')

        # 展平文本列表
        flat_text = list(itertools.chain(*text))

        # 处理混合类型输入
        processed_text = []
        for t in flat_text:
            if isinstance(t, list) and len(t) > 0:
                processed_text.append(t[0])
            elif isinstance(t, str):
                processed_text.append(t)
            else:
                processed_text.append(str(t))

        # 冻结模式：使用字典缓存 (相同文本输出恒定)
        # 注意: 缓存仅在 *完全* 冻结时安全; 部分冻结 ([some_layer])
        # 时 encoder 仍可被反向更新, 缓存会变成过时特征
        cache_enabled = (
            len(self.frozen_modules) > 0
            and self.frozen_modules[0] == 'all')
        if cache_enabled:
            all_feats = []
            uncached = []
            uncached_idx = []

            for i, t in enumerate(processed_text):
                if t in self._feat_cache:
                    all_feats.append(
                        (i, self._feat_cache[t]))
                else:
                    uncached.append(t)
                    uncached_idx.append(i)

            if uncached:
                feats = self._encode_texts(uncached)
                for j, idx in enumerate(uncached_idx):
                    cached = feats[j].detach()
                    self._feat_cache[uncached[j]] = cached
                    all_feats.append((idx, cached))

            all_feats.sort(key=lambda x: x[0])
            txt_feats = torch.stack(
                [f for _, f in all_feats])
        else:
            # 非冻结模式：正常编码 (不缓存)
            tokens = self.tokenizer(processed_text)
            tokens = tokens.to(self._get_device())
            txt_feats = self.model.encode_text(tokens)
            txt_feats = txt_feats / txt_feats.norm(
                dim=-1, keepdim=True)

        txt_feats = txt_feats.reshape(
            -1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats

    def _freeze_modules(self):
        """Freeze model parameters."""
        if len(self.frozen_modules) == 0:
            return
        if self.frozen_modules[0] == 'all':
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        """Set training mode."""
        super().train(mode)
        self._freeze_modules()


# --------------- Hierarchical BiomedCLIP -----------------
@MODELS.register_module()
class HierarchicalBiomedCLIPLanguageBackbone(BaseModule):
    """BiomedCLIP with hierarchical attribute fusion for medical text.

    Encodes structured medical text descriptions with 4 attribute types:
    - morphology: Cell shape and structure
    - nuclear: Nucleus characteristics
    - cytoplasm: Cytoplasm features
    - key_features: Diagnostic key features

    Uses cross-attention to fuse attribute embeddings into a single class embedding.

    Args:
        model_name (str): BiomedCLIP model name on HuggingFace Hub.
        frozen_modules (Sequence[str]): Modules to freeze. Default ('all',).
        num_attr_types (int): Number of attribute types. Default 4.
        embed_dim (int): Embedding dimension. Default 512.
        num_heads (int): Number of attention heads. Default 8.
        dropout (float): Dropout rate in fusion layers. Default 0.1.
        residual_alpha (float): Initial residual weight. Default 0.3.
        freeze_fusion (bool): Whether to freeze fusion layers. Default False.
        init_cfg (OptMultiConfig): Initialization config.

    Input Format:
        text: List[List[List[str]]]
            - Outer list: batch
            - Middle list: classes (num_classes)
            - Inner list: 4 attribute descriptions

    Output:
        txt_feats: Tensor [B, num_classes, 512]
    """

    def __init__(self,
                 model_name: str = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
                 frozen_modules: Sequence[str] = ('all',),
                 num_attr_types: int = 4,
                 embed_dim: int = 512,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 residual_alpha: float = 0.3,
                 freeze_fusion: bool = False,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg=init_cfg)

        if not OPEN_CLIP_AVAILABLE:
            raise ImportError(
                'open_clip is not available. Please install: pip install open_clip_torch>=2.23.0'
            )

        self.num_attr_types = num_attr_types
        self.embed_dim = embed_dim
        self.frozen_modules = frozen_modules
        self.freeze_fusion = freeze_fusion

        # ========== BiomedCLIP Backbone (frozen) ==========
        self.model, _ = open_clip.create_model_from_pretrained(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self._freeze_biomedclip()

        # ========== Hierarchical Fusion Module (learnable) ==========
        # 1. Attribute type embeddings [4, 512]
        self.attr_type_embed = nn.Embedding(num_attr_types, embed_dim)

        # 2. Learnable fusion query (class prototype, like CLS token)
        self.fusion_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # 3. Cross-attention for attribute fusion
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 4. Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # 5. Output projection with residual
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        # 6. Learnable residual weight
        self.alpha = nn.Parameter(torch.tensor(residual_alpha))

        # Initialize fusion layers
        self._init_fusion_weights()

        if freeze_fusion:
            self._freeze_fusion_layers()

    def _freeze_biomedclip(self):
        """Freeze BiomedCLIP parameters."""
        if len(self.frozen_modules) > 0 and self.frozen_modules[0] == 'all':
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

    def _init_fusion_weights(self):
        """Initialize fusion module weights with small values."""
        nn.init.normal_(self.attr_type_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.cross_attn.in_proj_weight, gain=0.1)
        nn.init.xavier_uniform_(self.cross_attn.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

        for m in self.output_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def _freeze_fusion_layers(self):
        """Optionally freeze fusion layers."""
        for param in self.attr_type_embed.parameters():
            param.requires_grad = False
        self.fusion_query.requires_grad = False
        for param in self.cross_attn.parameters():
            param.requires_grad = False
        for param in self.norm1.parameters():
            param.requires_grad = False
        for param in self.norm2.parameters():
            param.requires_grad = False
        for param in self.output_proj.parameters():
            param.requires_grad = False
        self.alpha.requires_grad = False

    def forward(self, text: List[List[List[str]]]) -> Tensor:
        """Forward pass with hierarchical fusion.

        Args:
            text: Nested list [batch][num_classes][4 attributes]
                  Each class has exactly 4 attribute descriptions.

        Returns:
            txt_feats: [B, num_classes, 512]
        """
        # ========== Step 1: Parse input structure ==========
        if not isinstance(text, list) or len(text) == 0:
            raise ValueError('text must be a non-empty batch list.')

        batch_size = len(text)
        num_classes = len(text[0])
        if num_classes == 0:
            raise ValueError('text must contain at least one class per batch.')

        for batch_texts in text:
            if not isinstance(batch_texts, list) or len(batch_texts) != num_classes:
                raise ValueError('All batch entries must have the same number of classes.')

        # Flatten all descriptions for efficient encoding
        all_descriptions = []
        for batch_texts in text:
            for class_attrs in batch_texts:
                # Each class should have exactly num_attr_types descriptions
                if isinstance(class_attrs, list):
                    if len(class_attrs) == 0:
                        attrs = [''] * self.num_attr_types
                    elif len(class_attrs) == self.num_attr_types:
                        attrs = class_attrs
                    else:
                        attrs = class_attrs[:self.num_attr_types]
                        while len(attrs) < self.num_attr_types:
                            attrs.append(attrs[-1] if attrs else '')
                    all_descriptions.extend([str(attr) for attr in attrs])
                else:
                    # Single description: replicate
                    desc = str(class_attrs)
                    all_descriptions.extend([desc] * self.num_attr_types)

        # ========== Step 2: BiomedCLIP Encoding (frozen) ==========
        tokens = self.tokenizer(all_descriptions)
        device = next(self.model.parameters()).device
        tokens = tokens.to(device)

        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                attr_embeds = self.model.encode_text(tokens)  # [B*C*4, 512]
                attr_embeds = attr_embeds / attr_embeds.norm(dim=-1, keepdim=True)
        else:
            attr_embeds = self.model.encode_text(tokens)  # [B*C*4, 512]
            attr_embeds = attr_embeds / attr_embeds.norm(dim=-1, keepdim=True)

        # ========== Step 3: Reshape to [B, num_classes, 4, 512] ==========
        attr_embeds = attr_embeds.reshape(
            batch_size, num_classes, self.num_attr_types, self.embed_dim)

        # ========== Step 4: Add attribute type embeddings ==========
        # [1, 1, 4, 512] - broadcast to all batches and classes
        attr_type_emb = self.attr_type_embed.weight.unsqueeze(0).unsqueeze(0)
        attr_embeds = attr_embeds + attr_type_emb

        # ========== Step 5: Cross-attention fusion (per class) ==========
        # Reshape for attention: [B*num_classes, 4, 512]
        attr_flat = attr_embeds.reshape(
            batch_size * num_classes, self.num_attr_types, self.embed_dim)

        # Expand fusion query: [B*num_classes, 1, 512]
        query = self.fusion_query.expand(batch_size * num_classes, -1, -1)

        # Cross-attention: query attends to attribute embeddings
        query_normed = self.norm1(query)
        attr_normed = self.norm1(attr_flat)

        fused, attn_weights = self.cross_attn(
            query=query_normed,
            key=attr_normed,
            value=attr_flat,  # Use unnormalized values
            need_weights=False
        )  # fused: [B*C, 1, 512]

        # Remove singleton dimension
        fused = fused.squeeze(1)  # [B*C, 512]

        # ========== Step 6: Output projection with residual ==========
        fused_normed = self.norm2(fused)
        proj_out = self.output_proj(fused_normed)

        # Residual: blend with mean of attribute embeddings
        attr_mean = attr_flat.mean(dim=1)  # [B*C, 512]
        output = self.alpha * proj_out + (1 - self.alpha) * attr_mean

        # Final L2 normalization
        output = output / output.norm(dim=-1, keepdim=True)

        # ========== Step 7: Reshape to [B, num_classes, 512] ==========
        txt_feats = output.reshape(batch_size, num_classes, self.embed_dim)

        return txt_feats

    def train(self, mode=True):
        """Set training mode while keeping BiomedCLIP frozen."""
        super().train(mode)
        self._freeze_biomedclip()
        if self.freeze_fusion:
            self._freeze_fusion_layers()


@MODELS.register_module()
class HierarchicalCLIPLanguageBackbone(BaseModule):
    """OpenAI CLIP with hierarchical attribute fusion for medical text.

    Similar to HierarchicalBiomedCLIPLanguageBackbone but uses OpenAI CLIP
    from HuggingFace transformers instead of BiomedCLIP.

    Args:
        model_name (str): CLIP model name. Default 'openai/clip-vit-base-patch32'.
        frozen_modules (Sequence[str]): Modules to freeze. Default ('all',).
        num_attr_types (int): Number of attribute types. Default 4.
        embed_dim (int): Embedding dimension. Default 512.
        num_heads (int): Number of attention heads. Default 8.
        dropout (float): Dropout rate in fusion layers. Default 0.1.
        residual_alpha (float): Initial residual weight. Default 0.3.
        freeze_fusion (bool): Whether to freeze fusion layers. Default False.

    Input Format:
        text: List[List[List[str]]]
            - Outer list: batch
            - Middle list: classes (num_classes)
            - Inner list: 4 attribute descriptions

    Output:
        txt_feats: Tensor [B, num_classes, 512]
    """

    def __init__(self,
                 model_name: str = 'openai/clip-vit-base-patch32',
                 frozen_modules: Sequence[str] = ('all',),
                 num_attr_types: int = 4,
                 embed_dim: int = 512,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 residual_alpha: float = 0.3,
                 freeze_fusion: bool = False,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg=init_cfg)

        self.num_attr_types = num_attr_types
        self.embed_dim = embed_dim
        self.frozen_modules = frozen_modules
        self.freeze_fusion = freeze_fusion

        # ========== OpenAI CLIP Backbone ==========
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name)
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)
        self._freeze_clip()

        # ========== Hierarchical Fusion Module (learnable) ==========
        # 1. Attribute type embeddings [4, 512]
        self.attr_type_embed = nn.Embedding(num_attr_types, embed_dim)

        # 2. Learnable fusion query (class prototype)
        self.fusion_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # 3. Cross-attention for attribute fusion
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 4. Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # 5. Output projection with residual
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        # 6. Learnable residual weight
        self.alpha = nn.Parameter(torch.tensor(residual_alpha))

        # Initialize fusion layers
        self._init_fusion_weights()

        if freeze_fusion:
            self._freeze_fusion_layers()

    def _freeze_clip(self):
        """Freeze CLIP parameters."""
        if len(self.frozen_modules) > 0 and self.frozen_modules[0] == 'all':
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

    def _init_fusion_weights(self):
        """Initialize fusion module weights."""
        nn.init.normal_(self.attr_type_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.cross_attn.in_proj_weight, gain=0.1)
        nn.init.xavier_uniform_(self.cross_attn.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

        for m in self.output_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def _freeze_fusion_layers(self):
        """Optionally freeze fusion layers."""
        for param in self.attr_type_embed.parameters():
            param.requires_grad = False
        self.fusion_query.requires_grad = False
        for param in self.cross_attn.parameters():
            param.requires_grad = False
        for param in self.norm1.parameters():
            param.requires_grad = False
        for param in self.norm2.parameters():
            param.requires_grad = False
        for param in self.output_proj.parameters():
            param.requires_grad = False
        self.alpha.requires_grad = False

    def forward(self, text: List[List[List[str]]]) -> Tensor:
        """Forward pass with hierarchical fusion.

        Args:
            text: Nested list [batch][num_classes][4 attributes]

        Returns:
            txt_feats: [B, num_classes, 512]
        """
        if not isinstance(text, list) or len(text) == 0:
            raise ValueError('text must be a non-empty batch list.')

        batch_size = len(text)
        num_classes = len(text[0])
        if num_classes == 0:
            raise ValueError('text must contain at least one class per batch.')

        for batch_texts in text:
            if not isinstance(batch_texts, list) or len(batch_texts) != num_classes:
                raise ValueError('All batch entries must have the same number of classes.')

        # Flatten all descriptions
        all_descriptions = []
        for batch_texts in text:
            for class_attrs in batch_texts:
                if isinstance(class_attrs, list):
                    if len(class_attrs) == 0:
                        attrs = [''] * self.num_attr_types
                    elif len(class_attrs) == self.num_attr_types:
                        attrs = class_attrs
                    else:
                        attrs = class_attrs[:self.num_attr_types]
                        while len(attrs) < self.num_attr_types:
                            attrs.append(attrs[-1] if attrs else '')
                    all_descriptions.extend([str(attr) for attr in attrs])
                else:
                    desc = str(class_attrs)
                    all_descriptions.extend([desc] * self.num_attr_types)

        # Tokenize
        tokens = self.tokenizer(
            text=all_descriptions,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=77
        )
        tokens = tokens.to(device=self.model.device)

        # CLIP encoding
        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                txt_outputs = self.model(**tokens)
                attr_embeds = txt_outputs.text_embeds  # [B*C*4, 512]
                attr_embeds = attr_embeds / attr_embeds.norm(dim=-1, keepdim=True)
        else:
            txt_outputs = self.model(**tokens)
            attr_embeds = txt_outputs.text_embeds
            attr_embeds = attr_embeds / attr_embeds.norm(dim=-1, keepdim=True)

        # Reshape to [B, num_classes, 4, 512]
        attr_embeds = attr_embeds.reshape(
            batch_size, num_classes, self.num_attr_types, self.embed_dim)

        # Add attribute type embeddings
        attr_type_emb = self.attr_type_embed.weight.unsqueeze(0).unsqueeze(0)
        attr_embeds = attr_embeds + attr_type_emb

        # Cross-attention fusion
        attr_flat = attr_embeds.reshape(
            batch_size * num_classes, self.num_attr_types, self.embed_dim)
        query = self.fusion_query.expand(batch_size * num_classes, -1, -1)

        query_normed = self.norm1(query)
        attr_normed = self.norm1(attr_flat)

        fused, _ = self.cross_attn(
            query=query_normed,
            key=attr_normed,
            value=attr_flat,
            need_weights=False
        )
        fused = fused.squeeze(1)

        # Output projection with residual
        fused_normed = self.norm2(fused)
        proj_out = self.output_proj(fused_normed)

        attr_mean = attr_flat.mean(dim=1)
        output = self.alpha * proj_out + (1 - self.alpha) * attr_mean

        # Final L2 normalization
        output = output / output.norm(dim=-1, keepdim=True)

        txt_feats = output.reshape(batch_size, num_classes, self.embed_dim)
        return txt_feats

    def train(self, mode=True):
        """Set training mode while keeping CLIP frozen."""
        super().train(mode)
        self._freeze_clip()
        if self.freeze_fusion:
            self._freeze_fusion_layers()


class EnhancedAdapter(nn.Module):
    """Enhanced Adapter module with residual connection and gating.

    A lightweight adapter that can be inserted into transformer layers
    to enable parameter-efficient fine-tuning.

    Args:
        embed_dim (int): Input/output embedding dimension.
        bottleneck_dim (int): Bottleneck dimension for compression.
        dropout (float): Dropout rate. Default 0.1.
        init_scale (float): Scale for weight initialization. Default 1e-3.
    """

    def __init__(self,
                 embed_dim: int,
                 bottleneck_dim: int,
                 dropout: float = 0.1,
                 init_scale: float = 1e-3):
        super().__init__()
        self.down_proj = nn.Linear(embed_dim, bottleneck_dim)
        self.up_proj = nn.Linear(bottleneck_dim, embed_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(bottleneck_dim)

        # Initialize with small weights
        nn.init.normal_(self.down_proj.weight, std=init_scale)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.normal_(self.up_proj.weight, std=init_scale)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input tensor [B, seq_len, embed_dim]

        Returns:
            Output tensor [B, seq_len, embed_dim]
        """
        h = self.down_proj(x)
        h = self.layer_norm(h)
        h = self.act(h)
        h = self.dropout(h)
        h = self.up_proj(h)
        return h


@MODELS.register_module()
class HierarchicalCLIPAdapterLanguageBackbone(BaseModule):
    """CLIP with hierarchical attribute fusion and adapter fine-tuning.

    Combines:
    - OpenAI CLIP backbone (frozen except adapters)
    - Adapter modules injected into transformer layers
    - Hierarchical 4-attribute fusion (morphology, nuclear, cytoplasm, key_features)

    Args:
        model_name (str): CLIP model name. Default 'openai/clip-vit-base-patch32'.
        frozen_modules (Sequence[str]): Modules to freeze. Default ('all',).
        num_attr_types (int): Number of attribute types. Default 4.
        embed_dim (int): Embedding dimension. Default 512.
        num_heads (int): Number of attention heads. Default 8.
        dropout (float): Dropout rate. Default 0.1.
        residual_alpha (float): Initial residual weight. Default 0.3.
        freeze_fusion (bool): Whether to freeze fusion layers. Default False.
        use_adapter (bool): Whether to use adapters. Default True.
        adapter_config (dict): Adapter configuration. Default None.
            - target_layers (list): Layer indices for adapters. Default [-2, -1].
            - bottleneck_dim (int): Bottleneck dimension. Default 64.
            - dropout (float): Adapter dropout. Default 0.1.
            - init_scale (float): Weight init scale. Default 1e-3.
            - adapter_weight (float): Weight for adapter output. Default 0.2.
        init_cfg (dict): Initialization config. Default None.

    Input Format:
        text: List[List[List[str]]]
            - Outer list: batch
            - Middle list: classes (num_classes)
            - Inner list: 4 attribute descriptions

    Output:
        txt_feats: Tensor [B, num_classes, 512]
    """

    def __init__(self,
                 model_name: str = 'openai/clip-vit-base-patch32',
                 frozen_modules: Sequence[str] = ('all',),
                 num_attr_types: int = 4,
                 embed_dim: int = 512,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 residual_alpha: float = 0.3,
                 freeze_fusion: bool = False,
                 use_adapter: bool = True,
                 adapter_config: Optional[dict] = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg=init_cfg)

        self.num_attr_types = num_attr_types
        self.embed_dim = embed_dim
        self.frozen_modules = frozen_modules
        self.freeze_fusion = freeze_fusion
        self.use_adapter = use_adapter

        # Default adapter config
        self.adapter_config = adapter_config or {}
        self.target_layers = self.adapter_config.get('target_layers', [-2, -1])
        self.bottleneck_dim = self.adapter_config.get('bottleneck_dim', 64)
        self.adapter_dropout = self.adapter_config.get('dropout', 0.1)
        self.init_scale = self.adapter_config.get('init_scale', 1e-3)
        self.adapter_weight = self.adapter_config.get('adapter_weight', 0.2)

        # ========== OpenAI CLIP Backbone ==========
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name)
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)

        # ========== Create Adapters (before freezing) ==========
        self.adapters = nn.ModuleDict()
        self._adapter_outputs = {}  # Store adapter outputs
        if self.use_adapter:
            self._create_adapters()

        # ========== Freeze CLIP ==========
        self._freeze_clip()

        # ========== Hierarchical Fusion Module (learnable) ==========
        # 1. Attribute type embeddings [4, 512]
        self.attr_type_embed = nn.Embedding(num_attr_types, embed_dim)

        # 2. Learnable fusion query (class prototype)
        self.fusion_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # 3. Cross-attention for attribute fusion
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 4. Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # 5. Output projection with residual
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        # 6. Learnable residual weight
        self.alpha = nn.Parameter(torch.tensor(residual_alpha))

        # Initialize fusion layers
        self._init_fusion_weights()

        if freeze_fusion:
            self._freeze_fusion_layers()

    def _create_adapters(self):
        """Create adapter modules for target layers."""
        num_layers = self.model.text_model.config.num_hidden_layers

        for layer_idx in self.target_layers:
            # Convert negative indices to positive
            pos_idx = layer_idx if layer_idx >= 0 else num_layers + layer_idx
            adapter = EnhancedAdapter(
                embed_dim=self.embed_dim,
                bottleneck_dim=self.bottleneck_dim,
                dropout=self.adapter_dropout,
                init_scale=self.init_scale
            )
            self.adapters[f'layer_{pos_idx}'] = adapter

            # Register forward hook
            layer = self.model.text_model.encoder.layers[pos_idx]
            layer.register_forward_hook(
                self._make_adapter_hook(f'layer_{pos_idx}')
            )

    def _make_adapter_hook(self, adapter_name: str):
        """Create a forward hook for adapter injection."""
        def hook(module, input, output):
            # output is (hidden_states, attention_weights)
            hidden_states = output[0]

            # Apply adapter
            adapter = self.adapters[adapter_name]
            adapter_out = adapter(hidden_states)

            # Weighted combination
            w = self.adapter_weight
            modified = (1 - w) * hidden_states + w * adapter_out

            # Return modified output
            if len(output) > 1:
                return (modified,) + output[1:]
            return (modified,)
        return hook

    def _freeze_clip(self):
        """Freeze CLIP parameters (except adapters)."""
        if len(self.frozen_modules) > 0 and self.frozen_modules[0] == 'all':
            self.model.eval()
            for name, param in self.model.named_parameters():
                param.requires_grad = False

    def _init_fusion_weights(self):
        """Initialize fusion module weights."""
        nn.init.normal_(self.attr_type_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.cross_attn.in_proj_weight, gain=0.1)
        nn.init.xavier_uniform_(self.cross_attn.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

        for m in self.output_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def _freeze_fusion_layers(self):
        """Optionally freeze fusion layers."""
        for param in self.attr_type_embed.parameters():
            param.requires_grad = False
        self.fusion_query.requires_grad = False
        for param in self.cross_attn.parameters():
            param.requires_grad = False
        for param in self.norm1.parameters():
            param.requires_grad = False
        for param in self.norm2.parameters():
            param.requires_grad = False
        for param in self.output_proj.parameters():
            param.requires_grad = False
        self.alpha.requires_grad = False

    def forward(self, text: List[List[List[str]]]) -> Tensor:
        """Forward pass with hierarchical fusion and adapter.

        Args:
            text: Nested list [batch][num_classes][4 attributes]

        Returns:
            txt_feats: [B, num_classes, 512]
        """
        if not isinstance(text, list) or len(text) == 0:
            raise ValueError('text must be a non-empty batch list.')

        batch_size = len(text)
        num_classes = len(text[0])
        if num_classes == 0:
            raise ValueError('text must contain at least one class per batch.')

        for batch_texts in text:
            if not isinstance(batch_texts, list):
                raise ValueError('Each batch entry must be a list.')
            if len(batch_texts) != num_classes:
                raise ValueError(
                    'All batch entries must have the same number of classes.')

        # Flatten all descriptions
        all_descriptions = []
        for batch_texts in text:
            for class_attrs in batch_texts:
                if isinstance(class_attrs, list):
                    if len(class_attrs) == 0:
                        attrs = [''] * self.num_attr_types
                    elif len(class_attrs) == self.num_attr_types:
                        attrs = class_attrs
                    else:
                        attrs = class_attrs[:self.num_attr_types]
                        while len(attrs) < self.num_attr_types:
                            attrs.append(attrs[-1] if attrs else '')
                    all_descriptions.extend([str(attr) for attr in attrs])
                else:
                    desc = str(class_attrs)
                    all_descriptions.extend([desc] * self.num_attr_types)

        # Tokenize
        tokens = self.tokenizer(
            text=all_descriptions,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=77
        )
        tokens = tokens.to(device=self.model.device)

        # CLIP encoding - NO torch.no_grad() to allow adapter gradients
        txt_outputs = self.model(**tokens)
        attr_embeds = txt_outputs.text_embeds  # [B*C*4, 512]
        attr_embeds = attr_embeds / attr_embeds.norm(dim=-1, keepdim=True)

        # Reshape to [B, num_classes, 4, 512]
        attr_embeds = attr_embeds.reshape(
            batch_size, num_classes, self.num_attr_types, self.embed_dim)

        # Add attribute type embeddings
        attr_type_emb = self.attr_type_embed.weight.unsqueeze(0).unsqueeze(0)
        attr_embeds = attr_embeds + attr_type_emb

        # Cross-attention fusion
        attr_flat = attr_embeds.reshape(
            batch_size * num_classes, self.num_attr_types, self.embed_dim)
        query = self.fusion_query.expand(batch_size * num_classes, -1, -1)

        query_normed = self.norm1(query)
        attr_normed = self.norm1(attr_flat)

        fused, _ = self.cross_attn(
            query=query_normed,
            key=attr_normed,
            value=attr_flat,
            need_weights=False
        )
        fused = fused.squeeze(1)

        # Output projection with residual
        fused_normed = self.norm2(fused)
        proj_out = self.output_proj(fused_normed)

        attr_mean = attr_flat.mean(dim=1)
        output = self.alpha * proj_out + (1 - self.alpha) * attr_mean

        # Final L2 normalization
        output = output / output.norm(dim=-1, keepdim=True)

        txt_feats = output.reshape(batch_size, num_classes, self.embed_dim)
        return txt_feats

    def train(self, mode=True):
        """Set training mode while keeping CLIP frozen (except adapters)."""
        super().train(mode)
        # Keep CLIP in eval mode
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Adapters should be trainable
        if self.use_adapter:
            for adapter in self.adapters.values():
                adapter.train(mode)

        if self.freeze_fusion:
            self._freeze_fusion_layers()


@MODELS.register_module()
class RandomEmbeddingBackbone(BaseModule):
    """Randomly initialized learnable text embeddings (no text encoder).

    Ablation baseline: replaces CLIP/BiomedCLIP with nn.Embedding to test
    whether text semantic encoding actually contributes to performance.

    Args:
        class_text_path (str): Path to JSON [[text, ...], ...] covering ALL
            classes (base + novel). Base class embeddings are trained;
            novel class embeddings stay randomly initialized.
        embed_dim (int): Embedding dimension, must match neck guide_channels.
    """

    def __init__(self,
                 class_text_path: str,
                 embed_dim: int = 512,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        with open(class_text_path) as f:
            class_texts = json.load(f)
        self.text_to_idx = {}
        for idx, texts in enumerate(class_texts):
            for t in texts:
                self.text_to_idx[t] = idx
        num_classes = len(class_texts)
        self.embedding = nn.Embedding(num_classes, embed_dim)

    def forward(self, text):
        # Mirror CLIP's batched-text handling so output is [B, N, embed_dim].
        # yolow_collate batches per-sample texts into a 2D/3D structure:
        #   train:  [[cls1, cls2, ..., clsN], [cls1, ..., clsN], ...]  [B, N]
        #   val:    [[[cls1], [cls2], ...], [[cls1], ...], ...]         [B, N, 1]
        # reparameterize passes [['cls1'], ['cls2'], ..., ['clsN']]     [N, 1]
        if text and isinstance(text[0], list):
            num_per_batch = [len(t) for t in text]
            assert len(set(num_per_batch)) == 1, (
                f'RandomEmbeddingBackbone: unequal text counts per batch '
                f'item {num_per_batch}. Padding may have caused a mismatch.')
            flat = list(itertools.chain(*text))
            # each element may be a string (train) or a single-item list (val)
            keys = [t[0] if isinstance(t, list) else t for t in flat]
        else:
            keys = list(text)
            num_per_batch = [len(keys)]
        missing = [k for k in keys if k not in self.text_to_idx]
        if missing:
            raise KeyError(
                f'RandomEmbeddingBackbone: unknown class names {missing}. '
                f'Check that class_text_path covers all evaluated classes.')
        device = self.embedding.weight.device
        indices = torch.tensor(
            [self.text_to_idx[k] for k in keys],
            dtype=torch.long, device=device)
        txt_feats = self.embedding(indices)  # [B*N or N, embed_dim]
        # reshape to [B, N, embed_dim] — same convention as CLIP backbone
        txt_feats = txt_feats.reshape(-1, num_per_batch[0],
                                      txt_feats.shape[-1])
        return txt_feats
