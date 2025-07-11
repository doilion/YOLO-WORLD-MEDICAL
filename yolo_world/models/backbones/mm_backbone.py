# Copyright (c) Tencent Inc. All rights reserved.
import itertools
from typing import List, Sequence, Tuple, Optional, Dict, Any
import torch
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig, ConfigType
from transformers import (AutoTokenizer, AutoModel, CLIPTextConfig)
from transformers import CLIPTextModelWithProjection as CLIPTP
import torch.nn as nn
import torch.nn.functional as F
import math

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

        self._freeze_modules()

    def forward(self, image: Tensor) -> Tuple[Tensor]:
        encoded_dict = self.image_model(pixel_values=image,
                                        output_hidden_states=True)
        hidden_states = encoded_dict.hidden_states
        img_feats = encoded_dict.get('reshaped_hidden_states', hidden_states)
        img_feats = [img_feats[i] for i in self.image_out_indices]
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


@MODELS.register_module()
class HuggingCLIPLanguageBackbone(BaseModule):
    def __init__(self,
                 model_name: str,
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.0,
                 training_use_cache: bool = False,
                 aggregation_method: str = 'auto',  # 新增参数：auto, weighted, mean
                 temperature: float = 0.07,  # 权重计算的温度系数
                 auto_threshold: int = 3,  # 自动模式的阈值
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.aggregation_method = aggregation_method
        self.temperature = temperature
        self.auto_threshold = auto_threshold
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

    # def forward(self, text: List[List[str]]) -> Tensor:
    #     """前向传播处理文本，支持多种特征聚合方式
        
    #     Args:
    #         text (List[List[str]]): 输入文本列表
            
    #     Returns:
    #         torch.Tensor: 文本特征
    #     """
    #     # 检查每个批次中序列数量是否相等
    #     num_per_batch = [len(t) for t in text]
    #     assert max(num_per_batch) == min(num_per_batch), (
    #         'number of sequences not equal in batch')

    #     # 展平文本列表
    #     flat_text = list(itertools.chain(*text))
        
    #     # 获取每个类别的描述数量
    #     num_descriptions_per_class = [len(t) for t in flat_text]
        
    #     # 再次展平文本
    #     flat_text = list(itertools.chain(*flat_text))
        
    #     # 使用tokenizer处理
    #     tokenized = self.tokenizer(text=flat_text, return_tensors='pt', padding=True)
    #     tokenized = tokenized.to(device=self.model.device)
        
    #     # 获取文本嵌入
    #     txt_outputs = self.model(**tokenized)
    #     txt_feats = txt_outputs.text_embeds
        
    #     # 开始特征聚合
    #     start_idx = 0
    #     aggregated_features = []
        
    #     for num_desc in num_descriptions_per_class:
    #         # 提取当前类别的所有描述特征
    #         class_features = txt_feats[start_idx:start_idx + num_desc]
            
    #         # 确定使用哪种聚合方法
    #         method = self.aggregation_method
    #         if method == 'auto':
    #             # 自动选择：描述数量大于阈值时使用加权平均，否则使用普通均值
    #             method = 'weighted' if num_desc >= self.auto_threshold else 'mean'
            
    #         # 根据选择的方法进行聚合
    #         if method == 'weighted' and num_desc > 1:
    #             # 加权平均，根据特征相似度赋予权重
    #             center = torch.mean(class_features, dim=0, keepdim=True)
    #             similarities = torch.cosine_similarity(class_features, center, dim=1)
    #             weights = F.softmax(similarities / self.temperature, dim=0).unsqueeze(1)
    #             aggregated_feature = torch.sum(class_features * weights, dim=0, keepdim=True)
    #         else:
    #             # 普通均值
    #             aggregated_feature = torch.mean(class_features, dim=0, keepdim=True)
            
    #         aggregated_features.append(aggregated_feature)
            
    #         # 更新起始索引
    #         start_idx += num_desc
            
    #     # 将所有聚合后的特征拼接在一起
    #     aggregated_txt_feats = torch.cat(aggregated_features, dim=0)
        
    #     # 归一化特征
    #     aggregated_txt_feats = aggregated_txt_feats / aggregated_txt_feats.norm(p=2, dim=-1, keepdim=True)
    #     txt_feats = aggregated_txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        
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
            print(f"forward方法中发生错误: {e}")
            import traceback
            traceback.print_exc()
            raise


    def _freeze_modules(self):
        """冻结指定模块的参数
        
        根据self.frozen_modules中指定的模块名称,将对应模块设置为eval模式,
        并将其参数的requires_grad设置为False,从而在训练时不更新这些参数。
        
        有三种情况:
        1. frozen_modules为空 - 不冻结任何模块
        2. frozen_modules[0]为"all" - 冻结所有模块
        3. frozen_modules包含具体模块名 - 只冻结指定的模块
        """
        if len(self.frozen_modules) == 0:
            # 如果frozen_modules为空,不冻结任何模块
            return
            
        if self.frozen_modules[0] == "all":
            # 如果指定冻结所有模块,将整个模型设为eval模式
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
            
        # 冻结指定名称的模块
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    # 将模块设为eval模式并冻结参数
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class PseudoLanguageBackbone(BaseModule):
    """Pseudo Language Backbone
    Args:
        text_embed_path (str): path to the text embedding file
    """

    def __init__(self,
                 text_embed_path: str = "",
                 test_embed_path: str = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        # {text:embed}
        self.text_embed = torch.load(text_embed_path, map_location='cpu')
        if test_embed_path is None:
            self.test_embed = self.text_embed
        else:
            self.test_embed = torch.load(test_embed_path)
        self.register_buffer("buff", torch.zeros([
            1,
        ]))

    def forward_cache(self, text: List[List[str]]) -> Tensor:
        if not hasattr(self, "cache"):
            self.cache = self.forward_text(text)
        return self.cache

    def forward(self, text: List[List[str]]) -> Tensor:
        if self.training:
            return self.forward_text(text)
        else:
            return self.forward_cache(text)

    def forward_text(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        text = list(itertools.chain(*text))
        if self.training:
            text_embed_dict = self.text_embed
        else:
            text_embed_dict = self.test_embed
        text_embeds = torch.stack(
            [text_embed_dict[x.split("/")[0]] for x in text])
        # requires no grad and force to float
        text_embeds = text_embeds.to(
            self.buff.device).requires_grad_(False).float()
        text_embeds = text_embeds.reshape(-1, num_per_batch[0],
                                          text_embeds.shape[-1])
        return text_embeds


@MODELS.register_module()
class MultiModalYOLOBackbone(BaseModule):

    def __init__(self,
                 image_model: ConfigType,
                 text_model: ConfigType,
                 frozen_stages: int = -1,
                 with_text_model: bool = True,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg)
        self.with_text_model = with_text_model
        self.image_model = MODELS.build(image_model)
        if self.with_text_model:
            self.text_model = MODELS.build(text_model)
        else:
            self.text_model = None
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

    def forward(self, image: Tensor,
                text: List[List[str]]) -> Tuple[Tuple[Tensor], Tensor]:
        img_feats = self.image_model(image)
        if text is not None and self.with_text_model:
            txt_feats = self.text_model(text)
            return img_feats, txt_feats
        else:
            return img_feats, None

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
        
        print(f"Adapter权重: {adapter_weight}, 原始模型权重: {original_weight}")
        print(f"使用增强版Adapter: {use_enhanced}")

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
            print(f"forward方法中发生错误: {e}")
            import traceback
            traceback.print_exc()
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