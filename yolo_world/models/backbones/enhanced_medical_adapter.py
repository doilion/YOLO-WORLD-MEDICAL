# Copyright (c) Medical Enhancement
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Sequence, List
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig
from transformers import CLIPTextModelWithProjection as CLIPTP
from transformers import AutoTokenizer
import torch.nn.functional as F


class MedicalTermAdapter(nn.Module):
    """医学术语专用Adapter
    
    专门针对医学术语和领域知识设计的Adapter，包含：
    1. 多层级特征提取
    2. 医学术语词汇表增强
    3. 语义层次化处理
    """
    
    def __init__(self,
                 input_size: int,
                 bottleneck_size: int,
                 num_medical_layers: int = 2,
                 dropout: float = 0.1,
                 init_scale: float = 1e-3,
                 skip: bool = True,
                 scale: float = 1.0,
                 use_medical_vocab: bool = True):
        super().__init__()
        
        self.input_size = input_size
        self.bottleneck_size = bottleneck_size
        self.num_medical_layers = num_medical_layers
        self.skip = skip
        self.scale = scale
        self.use_medical_vocab = use_medical_vocab
        
        # 医学术语专用层
        self.medical_layers = nn.ModuleList()
        for i in range(num_medical_layers):
            layer = nn.Sequential(
                nn.Linear(input_size, bottleneck_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(bottleneck_size, input_size)
            )
            self.medical_layers.append(layer)
        
        # 层次化注意力机制
        self.attention_weights = nn.Parameter(torch.ones(num_medical_layers) / num_medical_layers)
        
        # 医学词汇表增强
        if use_medical_vocab:
            self.vocab_enhancer = nn.Sequential(
                nn.Linear(input_size, input_size // 2),
                nn.ReLU(),
                nn.Linear(input_size // 2, input_size),
                nn.Tanh()
            )
        
        # 初始化权重
        self._init_weights(init_scale)
    
    def _init_weights(self, init_scale: float):
        """初始化权重"""
        for layer in self.medical_layers:
            for module in layer:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=init_scale)
                    nn.init.zeros_(module.bias)
        
        if hasattr(self, 'vocab_enhancer'):
            for module in self.vocab_enhancer:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=init_scale)
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        original_x = x
        
        # 多层医学特征提取
        layer_outputs = []
        for layer in self.medical_layers:
            layer_output = layer(x)
            layer_outputs.append(layer_output)
        
        # 加权融合多层输出
        attention_weights = F.softmax(self.attention_weights, dim=0)
        weighted_output = sum(w * output for w, output in zip(attention_weights, layer_outputs))
        
        # 医学词汇表增强
        if self.use_medical_vocab:
            vocab_enhanced = self.vocab_enhancer(weighted_output)
            weighted_output = weighted_output + vocab_enhanced * 0.1
        
        # 残差连接
        if self.skip:
            output = original_x + weighted_output * self.scale
        else:
            output = weighted_output * self.scale
        
        return output


class OrganSpecificAdapter(nn.Module):
    """器官特异性Adapter
    
    针对不同器官（宫颈、甲状腺、呼吸道等）的特异性特征提取
    """
    
    def __init__(self,
                 input_size: int,
                 bottleneck_size: int,
                 organ_types: List[str],
                 dropout: float = 0.1,
                 init_scale: float = 1e-3):
        super().__init__()
        
        self.input_size = input_size
        self.bottleneck_size = bottleneck_size
        self.organ_types = organ_types
        
        # 为每个器官创建专用的Adapter
        self.organ_adapters = nn.ModuleDict()
        for organ in organ_types:
            adapter = nn.Sequential(
                nn.Linear(input_size, bottleneck_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(bottleneck_size, input_size)
            )
            self.organ_adapters[organ] = adapter
        
        # 器官类型分类器
        self.organ_classifier = nn.Sequential(
            nn.Linear(input_size, len(organ_types)),
            nn.Softmax(dim=-1)
        )
        
        # 初始化权重
        self._init_weights(init_scale)
    
    def _init_weights(self, init_scale: float):
        """初始化权重"""
        for adapter in self.organ_adapters.values():
            for module in adapter:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=init_scale)
                    nn.init.zeros_(module.bias)
        
        for module in self.organ_classifier:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=init_scale)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, organ_hint: Optional[str] = None) -> torch.Tensor:
        """前向传播"""
        if organ_hint and organ_hint in self.organ_adapters:
            # 如果提供了器官提示，直接使用对应的Adapter
            adapter_output = self.organ_adapters[organ_hint](x)
        else:
            # 否则使用器官分类器自动选择
            organ_probs = self.organ_classifier(x)
            adapter_outputs = []
            
            for organ, adapter in self.organ_adapters.items():
                adapter_output = adapter(x)
                adapter_outputs.append(adapter_output)
            
            # 加权融合所有器官的输出
            adapter_outputs = torch.stack(adapter_outputs, dim=0)
            organ_probs = organ_probs.unsqueeze(0).unsqueeze(-1)
            adapter_output = torch.sum(adapter_outputs * organ_probs, dim=0)
        
        return x + adapter_output * 0.1  # 残差连接


@MODELS.register_module()
class EnhancedMedicalCLIPAdapter(BaseModule):
    """增强版医学CLIP Adapter
    
    结合了多种医学特定的Adapter机制
    """
    
    def __init__(self,
                 model_name: str,
                 frozen_modules: Sequence[str] = (),
                 dropout: float = 0.1,
                 use_medical_adapter: bool = True,
                 use_organ_adapter: bool = True,
                 medical_adapter_config: Optional[Dict[str, Any]] = None,
                 organ_adapter_config: Optional[Dict[str, Any]] = None,
                 target_layers: List[int] = [-4, -3, -2, -1],
                 aggregation_strategy: str = 'weighted_avg',
                 temp_factor: float = 0.07,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)
        
        self.model_name = model_name
        self.frozen_modules = frozen_modules
        self.dropout = dropout
        self.use_medical_adapter = use_medical_adapter
        self.use_organ_adapter = use_organ_adapter
        self.target_layers = target_layers
        self.aggregation_strategy = aggregation_strategy
        self.temp_factor = temp_factor
        
        # 加载CLIP文本模型
        self.text_model = CLIPTP.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 配置默认参数
        medical_config = medical_adapter_config or {}
        organ_config = organ_adapter_config or {}
        
        # 创建医学术语Adapter
        if use_medical_adapter:
            self.medical_adapters = nn.ModuleDict()
            for layer_idx in target_layers:
                layer_name = f'layer_{layer_idx}'
                adapter = MedicalTermAdapter(
                    input_size=self.text_model.config.hidden_size,
                    bottleneck_size=medical_config.get('bottleneck_size', 128),
                    num_medical_layers=medical_config.get('num_medical_layers', 2),
                    dropout=dropout,
                    init_scale=medical_config.get('init_scale', 1e-3),
                    use_medical_vocab=medical_config.get('use_medical_vocab', True)
                )
                self.medical_adapters[layer_name] = adapter
        
        # 创建器官特异性Adapter
        if use_organ_adapter:
            self.organ_adapters = nn.ModuleDict()
            organ_types = organ_config.get('organ_types', [
                'cervical', 'thyroid', 'respiratory', 'urinary', 'serous'
            ])
            
            for layer_idx in target_layers:
                layer_name = f'layer_{layer_idx}'
                adapter = OrganSpecificAdapter(
                    input_size=self.text_model.config.hidden_size,
                    bottleneck_size=organ_config.get('bottleneck_size', 64),
                    organ_types=organ_types,
                    dropout=dropout,
                    init_scale=organ_config.get('init_scale', 1e-3)
                )
                self.organ_adapters[layer_name] = adapter
        
        # 冻结指定模块
        self._freeze_modules()
        
        # 注册Hook
        self._register_hooks()
    
    def _freeze_modules(self):
        """冻结指定模块"""
        for name, module in self.text_model.named_modules():
            for frozen_name in self.frozen_modules:
                if frozen_name == 'all' or name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break
    
    def _register_hooks(self):
        """注册前向Hook"""
        self.hooks = []
        
        # 获取目标层
        layers = self.text_model.text_model.encoder.layers
        
        for layer_idx in self.target_layers:
            if layer_idx < 0:
                layer_idx = len(layers) + layer_idx
            
            if 0 <= layer_idx < len(layers):
                layer = layers[layer_idx]
                layer_name = f'layer_{self.target_layers[self.target_layers.index(layer_idx)]}'
                
                def create_hook(layer_name):
                    def hook_fn(module, input_args, output):
                        _ = input_args  # 标记使用，避免警告
                        # 应用医学术语Adapter
                        if self.use_medical_adapter and layer_name in self.medical_adapters:
                            output = self.medical_adapters[layer_name](output)
                        
                        # 应用器官特异性Adapter
                        if self.use_organ_adapter and layer_name in self.organ_adapters:
                            output = self.organ_adapters[layer_name](output)
                        
                        return output
                    return hook_fn
                
                hook = layer.register_forward_hook(create_hook(layer_name))
                self.hooks.append(hook)
    
    def forward(self, texts: List[str]) -> torch.Tensor:
        """前向传播"""
        # 文本编码
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        )
        
        # 移动到正确的设备
        device = next(self.text_model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        
        # 通过CLIP文本模型
        with torch.cuda.amp.autocast():
            outputs = self.text_model(**encoded)
            text_features = outputs.text_embeds
            
            # 正则化
            text_features = F.normalize(text_features, dim=-1)
        
        return text_features
    
    def __del__(self):
        """清理Hook"""
        if hasattr(self, 'hooks'):
            for hook in self.hooks:
                hook.remove()


# 用于配置的帮助函数
def create_medical_adapter_config(
    bottleneck_size: int = 128,
    num_medical_layers: int = 2,
    use_medical_vocab: bool = True,
    init_scale: float = 1e-3
) -> Dict[str, Any]:
    """创建医学Adapter配置"""
    return {
        'bottleneck_size': bottleneck_size,
        'num_medical_layers': num_medical_layers,
        'use_medical_vocab': use_medical_vocab,
        'init_scale': init_scale
    }


def create_organ_adapter_config(
    organ_types: List[str] = None,
    bottleneck_size: int = 64,
    init_scale: float = 1e-3
) -> Dict[str, Any]:
    """创建器官特异性Adapter配置"""
    if organ_types is None:
        organ_types = ['cervical', 'thyroid', 'respiratory', 'urinary', 'serous']
    
    return {
        'organ_types': organ_types,
        'bottleneck_size': bottleneck_size,
        'init_scale': init_scale
    }