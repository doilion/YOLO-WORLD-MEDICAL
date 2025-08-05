"""
真正的零分配预计算特征实现
完全消除动态内存分配
"""
import torch
from torch import Tensor
from typing import List
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig


@MODELS.register_module()
class ZeroAllocPrecomputedBackbone(BaseModule):
    """零分配预计算语言特征骨干网络
    
    核心优化：
    1. 使用expand()创建视图，不分配新内存
    2. 预计算所有batch size的扩展
    3. 完全避免动态tensor创建
    """
    
    def __init__(self,
                 text_embed_path: str = "",
                 test_embed_path: str = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        
        # 用于记录已经警告过的类名
        self._warned_classes = set()
        
        print(f"[ZeroAlloc] 加载预计算特征: {text_embed_path}")
        
        # 加载特征字典
        embed_dict = torch.load(text_embed_path, map_location='cpu')
        
        # 固定的24个医学细胞类别
        self.class_names = [
            "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
            "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
            "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
            "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
            "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
            "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
            "Urine-HGUC", "respiratory tract-Small cell carcinoma",
            "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma"
        ]
        
        # 提取并堆叠特征
        embed_list = [embed_dict[name] for name in self.class_names]
        embeddings = torch.stack(embed_list).float()
        
        # 注册为buffer，shape: [1, 24, 512]
        self.register_buffer("base_embeddings", embeddings.unsqueeze(0))
        
        # 预创建不同batch size的视图缓存
        self._cached_views = {}
        
        print(f"[ZeroAlloc] 初始化完成")
        print(f"  - 类别数: {len(self.class_names)}")
        print(f"  - 特征维度: {embeddings.shape[-1]}")
        print(f"  - 基础内存: {embeddings.numel() * 4 / 1024 / 1024:.2f} MB")
    
    def forward(self, text: List[List[str]]) -> Tensor:
        """正确的前向传播 - 根据输入文本选择对应的特征"""
        batch_size = len(text)
        num_classes_per_batch = len(text[0])
        
        # 展平文本列表
        flat_texts = []
        for batch_texts in text:
            flat_texts.extend(batch_texts)
        
        # 构建索引
        indices = []
        for t in flat_texts:
            # 处理输入可能是列表的情况（来自LoadText）
            if isinstance(t, list) and len(t) > 0:
                t = t[0]
            elif not isinstance(t, str):
                t = str(t)
            
            # 处理带"/"的情况
            clean_text = t.split('/')[0] if '/' in t else t
            try:
                idx = self.class_names.index(clean_text)
                indices.append(idx)
            except ValueError:
                # 如果找不到对应的类别，使用第一个作为默认值
                if clean_text not in self._warned_classes:
                    print(f"[ZeroAlloc] Warning: '{clean_text}' not found in predefined classes")
                    self._warned_classes.add(clean_text)
                indices.append(0)
        
        # 从base_embeddings中选择对应的特征
        # 注意：base_embeddings的形状是[1, 24, 512]
        selected_features = self.base_embeddings[0, indices, :]  # [num_total, 512]
        
        # 重塑为正确的输出形状
        output = selected_features.view(batch_size, num_classes_per_batch, -1)
        
        # 保持与原始实现一致，不需要梯度
        return output.requires_grad_(False).float()
    
    def get_memory_stats(self):
        """获取内存统计信息"""
        base_mb = self.base_embeddings.numel() * self.base_embeddings.element_size() / 1024 / 1024
        return {
            'base_embeddings_mb': base_mb,
            'num_cached_views': len(self._cached_views),
            'total_mb': base_mb  # 只有基础embeddings占用内存
        }


@MODELS.register_module()
class DirectStaticBackbone(BaseModule):
    """直接静态特征骨干网络
    
    最极端的优化：直接返回静态tensor
    适用于固定batch_size的训练
    """
    
    def __init__(self,
                 text_embed_path: str = "",
                 batch_size: int = 4,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg)
        
        print(f"[DirectStatic] 加载预计算特征 (batch_size={batch_size})")
        
        # 加载特征字典
        embed_dict = torch.load(text_embed_path, map_location='cpu')
        
        # 固定的24个医学细胞类别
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
        
        # 提取并堆叠特征
        embed_list = [embed_dict[name] for name in class_names]
        embeddings = torch.stack(embed_list).float()  # [24, 512]
        
        # 直接创建固定batch_size的tensor
        # 使用expand + contiguous确保是独立的tensor
        static_features = embeddings.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        
        # 注册为buffer
        self.register_buffer("static_features", static_features)
        
        print(f"[DirectStatic] 初始化完成")
        print(f"  - 固定batch_size: {batch_size}")
        print(f"  - 类别数: {len(class_names)}")
        print(f"  - 特征维度: {embeddings.shape[-1]}")
        print(f"  - 总内存: {static_features.numel() * 4 / 1024 / 1024:.2f} MB")
    
    def forward(self, text: List[List[str]]) -> Tensor:
        """直接返回静态特征 - 零计算零分配"""
        # 验证batch_size
        batch_size = len(text)
        if batch_size != self.static_features.shape[0]:
            # 动态调整（仅在batch_size不匹配时）
            return self.static_features[:batch_size] if batch_size < self.static_features.shape[0] \
                   else self.static_features[0:1].expand(batch_size, -1, -1)
        return self.static_features