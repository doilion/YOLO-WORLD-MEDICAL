# Copyright (c) Tencent Inc. All rights reserved.
import itertools
from typing import List, Sequence
import torch
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig
from transformers import AutoTokenizer
from transformers import CLIPTextModelWithProjection as CLIPTP


@MODELS.register_module()
class HuggingCLIPLanguageBackbone(BaseModule):
    """优化后的CLIP语言backbone，移除了无用参数
    
    Args:
        model_name (str): 预训练模型名称
        frozen_modules (Sequence[str]): 需要冻结的模块列表
        init_cfg (OptMultiConfig): 初始化配置
    """
    def __init__(self,
                 model_name: str,
                 frozen_modules: Sequence[str] = (),
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # 使用默认配置，无需额外的dropout参数（冻结时无效）
        self.model = CLIPTP.from_pretrained(model_name)
        self._freeze_modules()

    def forward(self, text: List[List[str]]) -> Tensor:
        """前向传播处理文本
        
        Args:
            text (List[List[str]]): 批次文本列表
            
        Returns:
            Tensor: 归一化的文本特征张量
        """
        # 验证批次中序列数量一致性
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
            truncation=True,  # 添加截断以避免过长文本
            max_length=77     # CLIP标准最大长度
        )
        tokenized = tokenized.to(device=self.model.device)
        
        # 获取文本嵌入并归一化
        txt_outputs = self.model(**tokenized)
        txt_feats = txt_outputs.text_embeds
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 重塑为期望的形状
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats

    def _freeze_modules(self):
        """冻结指定模块的参数
        
        支持三种模式：
        1. 空列表 - 不冻结任何模块
        2. ['all'] - 冻结所有模块
        3. 具体模块名列表 - 冻结指定模块
        """
        if not self.frozen_modules:
            return
            
        if self.frozen_modules[0] == "all":
            # 冻结整个模型
            self.model.eval()
            for param in self.model.parameters():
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

    def train(self, mode=True):
        """训练模式设置，确保冻结模块保持eval状态"""
        super().train(mode)
        self._freeze_modules()