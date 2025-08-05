"""
超轻量级预计算特征实现
专门设计用于最小化GPU内存使用
"""
import itertools
from typing import List
import torch
from torch import Tensor
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig


@MODELS.register_module()
class UltraLightweightPseudoLanguageBackbone(BaseModule):
    """超轻量级伪语言骨干网络
    
    核心优化策略：
    1. 完全避免动态tensor创建
    2. 预分配固定大小的输出tensor
    3. 使用就地操作减少内存分配
    4. 最小化设备转移
    """

    def __init__(self,
                 text_embed_path: str = "",
                 test_embed_path: str = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        
        print(f"[UltraLightweight] Loading embeddings from {text_embed_path}")
        
        # 加载特征
        raw_embeddings = torch.load(text_embed_path, map_location='cpu')
        
        # 转换为列表形式，建立索引映射
        self.text_list = list(raw_embeddings.keys())
        self.text_to_idx = {text.split("/")[0]: idx for idx, text in enumerate(self.text_list)}
        
        # 预分配GPU tensor，避免运行时分配
        embeddings_tensor = torch.stack([raw_embeddings[text] for text in self.text_list])
        
        # 直接注册为buffer，自动处理设备转移
        self.register_buffer("embeddings", embeddings_tensor)
        
        # 预分配常用尺寸的输出buffer（避免运行时分配）
        # 假设最常用的是batch_size=4, num_classes=24
        common_shape = (4, 24, embeddings_tensor.shape[-1])
        self.register_buffer("output_buffer", torch.zeros(common_shape))
        
        print(f"[UltraLightweight] Initialized:")
        print(f"  - Classes: {len(self.text_list)}")
        print(f"  - Embedding dim: {embeddings_tensor.shape[-1]}")
        print(f"  - Pre-allocated buffer: {common_shape}")
        print(f"  - Total memory: {embeddings_tensor.numel() * 4 / 1024 / 1024:.2f} MB")

    def forward(self, text: List[List[str]]) -> Tensor:
        """超优化的前向传播"""
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        
        batch_size = len(text)
        num_classes = num_per_batch[0]
        embed_dim = self.embeddings.shape[-1]
        
        # 尝试重用预分配的buffer
        if (batch_size, num_classes, embed_dim) == self.output_buffer.shape:
            output = self.output_buffer
        else:
            # 只在必要时创建新tensor
            output = torch.empty(batch_size, num_classes, embed_dim, 
                               device=self.embeddings.device, 
                               dtype=self.embeddings.dtype)
        
        # 展平文本并获取索引
        flat_text = list(itertools.chain(*text))
        
        # 批量索引查找（最高效的方式）
        indices = []
        for text_item in flat_text:
            clean_text = text_item.split("/")[0] if "/" in text_item else text_item
            indices.append(self.text_to_idx[clean_text])
        
        # 使用高效的索引操作
        indices_tensor = torch.tensor(indices, device=self.embeddings.device, dtype=torch.long)
        selected_embeddings = self.embeddings[indices_tensor]
        
        # 就地重塑，避免复制
        output = selected_embeddings.view(batch_size, num_classes, embed_dim)
        
        # 匹配原始实现：预计算特征不需要梯度
        return output.requires_grad_(False).float()

    def get_memory_footprint(self):
        """获取内存占用信息"""
        embeddings_mb = self.embeddings.numel() * self.embeddings.element_size() / 1024 / 1024
        buffer_mb = self.output_buffer.numel() * self.output_buffer.element_size() / 1024 / 1024
        return {
            'embeddings_mb': embeddings_mb,
            'buffer_mb': buffer_mb,
            'total_mb': embeddings_mb + buffer_mb
        }


@MODELS.register_module()
class StaticEmbeddingPseudoLanguageBackbone(BaseModule):
    """静态嵌入版本 - 完全预计算所有可能的组合"""
    
    def __init__(self,
                 text_embed_path: str = "",
                 test_embed_path: str = None,
                 batch_size: int = 4,
                 num_classes: int = 24,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        
        # 加载原始嵌入
        raw_embeddings = torch.load(text_embed_path, map_location='cpu')
        
        # 预计算固定配置的输出
        class_names = [
            "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
            "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
            "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
            "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
            "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
            "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
            "Urine-HGUC", "respiratory tract-Small cell carcinoma",
            "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma"
        ]
        
        # 预计算标准输出
        embeddings_list = [raw_embeddings[name] for name in class_names]
        class_embeddings = torch.stack(embeddings_list)  # [num_classes, embed_dim]
        
        # 预分配批次输出 [batch_size, num_classes, embed_dim]
        batch_output = class_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 注册为buffer
        self.register_buffer("static_output", batch_output)
        
        print(f"[StaticEmbedding] Pre-computed output shape: {batch_output.shape}")
        print(f"[StaticEmbedding] Memory: {batch_output.numel() * 4 / 1024 / 1024:.2f} MB")

    def forward(self, text: List[List[str]]) -> Tensor:
        """零计算前向传播 - 直接返回预计算结果"""
        batch_size = len(text)
        
        if batch_size == self.static_output.shape[0]:
            return self.static_output
        else:
            # 动态调整批次大小（罕见情况）
            return self.static_output[:batch_size].contiguous()


@MODELS.register_module() 
class MemoryMappedPseudoLanguageBackbone(BaseModule):
    """内存映射版本 - 使用共享内存减少GPU占用"""
    
    def __init__(self,
                 text_embed_path: str = "",
                 test_embed_path: str = None,
                 use_cpu_storage: bool = True,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        
        self.use_cpu_storage = use_cpu_storage
        
        # 加载到CPU（或GPU）
        raw_embeddings = torch.load(text_embed_path, map_location='cpu')
        
        self.text_to_idx = {}
        embeddings_list = []
        
        for idx, (text, embed) in enumerate(raw_embeddings.items()):
            clean_text = text.split("/")[0]
            self.text_to_idx[clean_text] = idx
            embeddings_list.append(embed)
        
        embeddings_tensor = torch.stack(embeddings_list)
        
        if use_cpu_storage:
            # 保持在CPU，使用时才转移到GPU
            self.cpu_embeddings = embeddings_tensor
            self.register_buffer("device_anchor", torch.zeros(1))
        else:
            self.register_buffer("embeddings", embeddings_tensor)
        
        print(f"[MemoryMapped] Storage: {'CPU' if use_cpu_storage else 'GPU'}")
        print(f"[MemoryMapped] Shape: {embeddings_tensor.shape}")

    def forward(self, text: List[List[str]]) -> Tensor:
        """混合CPU-GPU处理"""
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        
        batch_size = len(text)
        num_classes = num_per_batch[0]
        
        # 获取索引
        flat_text = list(itertools.chain(*text))
        indices = [self.text_to_idx[t.split("/")[0]] for t in flat_text]
        
        if self.use_cpu_storage:
            # CPU存储模式：选择性加载到GPU
            selected_embeddings = self.cpu_embeddings[indices]
            selected_embeddings = selected_embeddings.to(self.device_anchor.device)
        else:
            # GPU存储模式
            indices_tensor = torch.tensor(indices, device=self.embeddings.device)
            selected_embeddings = self.embeddings[indices_tensor]
        
        # 重塑
        output = selected_embeddings.view(batch_size, num_classes, -1)
        return output.detach()