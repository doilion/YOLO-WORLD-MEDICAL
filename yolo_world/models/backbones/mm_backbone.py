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
from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
import torch.nn as nn
import torch.nn.functional as F
import math
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextConfig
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
            max_length=77
        )
        tokenized = tokenized.to(device=self.model.device)

        # 获取文本嵌入
        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                txt_outputs = self.model(**tokenized)
                txt_feats = txt_outputs.text_embeds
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
        longer updated."""  # 冻结前面的几个层 不更新参数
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
        
        # 初始化LLaMA tokenizer和模型
        try:
            from transformers import LlamaTokenizer, LlamaModel, LlamaConfig
            
            self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
            # 确保tokenizer有pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            llama_config = LlamaConfig.from_pretrained(model_name)
            self.model = LlamaModel.from_pretrained(model_name, config=llama_config)
            
        except Exception:
            # 如果模型不可用，回退到一个较小的模型或创建测试配置
            print(f"Failed to load {model_name}, trying alternative models...")
            try:
                # 尝试使用其他可用的LLaMA模型
                alternative_models = [
                    'huggyllama/llama-7b',
                    'decapoda-research/llama-7b-hf'
                ]
                for alt_model in alternative_models:
                    try:
                        self.tokenizer = LlamaTokenizer.from_pretrained(alt_model)
                        if self.tokenizer.pad_token is None:
                            self.tokenizer.pad_token = self.tokenizer.eos_token
                        self.model = LlamaModel.from_pretrained(alt_model)
                        print(f"Successfully loaded {alt_model}")
                        break
                    except:
                        continue
                else:
                    # 创建一个模拟的配置用于测试
                    print("No LLaMA model available, creating test configuration...")
                    from transformers import AutoTokenizer, AutoModel
                    
                    # 使用一个较小的模型作为替代用于测试
                    try:
                        self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
                        if self.tokenizer.pad_token is None:
                            self.tokenizer.pad_token = self.tokenizer.eos_token
                        self.model = AutoModel.from_pretrained('distilbert-base-uncased')
                        print("Using DistilBERT as fallback for testing")
                    except:
                        raise Exception("No suitable language model available")
                        
            except Exception as e2:
                raise Exception(f"Failed to load any language model: {e2}")
        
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
                    
            print(f"LoRA enabled with r={lora_r}, alpha={lora_alpha}")
            
        except ImportError:
            print("Warning: PEFT library not available, LoRA disabled")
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
        
        # L2归一化
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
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