# Copyright (c) Medical Enhancement
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np
from mmdet.registry import MODELS
from mmdet.models.losses.utils import weight_reduce_loss


@MODELS.register_module()
class MedicalFocalLoss(nn.Module):
    """医学检测专用Focal Loss
    
    针对医学细胞检测中的类别不平衡问题设计，包含：
    1. 标准Focal Loss
    2. 类别权重调整
    3. 医学优先级权重
    4. 动态难例挖掘
    """
    
    def __init__(self,
                 alpha: float = 0.25,
                 gamma: float = 2.0,
                 class_weights: Optional[Dict[str, float]] = None,
                 medical_priority_weights: Optional[Dict[str, float]] = None,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 use_dynamic_alpha: bool = True,
                 use_hard_mining: bool = True,
                 hard_mining_ratio: float = 0.7):
        """初始化医学Focal Loss
        
        Args:
            alpha: 平衡正负样本的权重因子
            gamma: 调节难易样本权重的指数
            class_weights: 各类别权重字典
            medical_priority_weights: 医学优先级权重
            reduction: 损失降维方式
            loss_weight: 损失权重
            use_dynamic_alpha: 是否使用动态alpha
            use_hard_mining: 是否使用难例挖掘
            hard_mining_ratio: 难例挖掘比例
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.use_dynamic_alpha = use_dynamic_alpha
        self.use_hard_mining = use_hard_mining
        self.hard_mining_ratio = hard_mining_ratio
        
        # 设置默认医学类别权重
        if class_weights is None:
            class_weights = self._get_default_medical_weights()
        self.class_weights = class_weights
        
        # 设置医学优先级权重
        if medical_priority_weights is None:
            medical_priority_weights = self._get_default_priority_weights()
        self.medical_priority_weights = medical_priority_weights
        
        # 注册权重缓存
        self.register_buffer('_class_weight_tensor', torch.ones(1))
        self.register_buffer('_priority_weight_tensor', torch.ones(1))
        self._weights_initialized = False
    
    def _get_default_medical_weights(self) -> Dict[str, float]:
        """获取默认的医学类别权重"""
        return {
            # 恶性肿瘤类别 - 高权重
            'hsil_scc_omn': 3.0,
            'agc_adenocarcinoma_em': 3.0,
            'Thyroid gland-Malignant tumour': 3.0,
            'Thyroid gland-Papillary cancer': 3.0,
            'Serous effusion-Ovarian cancer': 3.0,
            'Serous effusion-Breast cancer': 3.0,
            'respiratory tract-Small cell carcinoma': 3.0,
            'respiratory tract-Squamous cell cinoma': 3.0,
            'respiratory tract-adenocarcinoma': 3.0,
            'Urine-HGUC': 2.5,
            
            # 可疑恶性类别 - 中高权重
            'Thyroid gland-Suspicious for Malignancy': 2.0,
            'respiratory tract-Suspicious for Malignancy': 2.0,
            'lsil': 1.8,
            'Urine-AUC': 1.8,
            
            # 异常细胞类别 - 中等权重
            'ascus': 1.5,
            'asch': 1.5,
            'Serous effusion-Diseased cells': 1.5,
            'respiratory tract-Diseased cells': 1.5,
            'Urine-SHGUC': 1.5,
            
            # 炎症感染类别 - 中低权重
            'dysbacteriosis_herpes_act': 1.2,
            'vaginalis': 1.2,
            'monilia': 1.2,
            'Serous effusion-adenocarcinoma': 1.3,
            'ec': 1.1,
            
            # 正常/阴性类别 - 低权重
            'normal': 0.5,
            'Urine-NILM': 0.5,
            'Thyroid gland-Negative samples': 0.5,
            'Serous effusion-Negative samples': 0.5,
            'respiratory tract-Negative samples': 0.5
        }
    
    def _get_default_priority_weights(self) -> Dict[str, float]:
        """获取默认的医学优先级权重"""
        return {
            # 恶性肿瘤 - 最高优先级
            'malignant': 5.0,
            # 可疑恶性 - 高优先级
            'suspicious': 3.0,
            # 异常细胞 - 中等优先级
            'abnormal': 2.0,
            # 炎症感染 - 中低优先级
            'inflammatory': 1.5,
            # 正常细胞 - 低优先级
            'normal': 1.0
        }
    
    def _classify_medical_priority(self, class_name: str) -> str:
        """根据类别名称分类医学优先级"""
        class_name = class_name.lower()
        
        if any(term in class_name for term in [
            'malignant', 'cancer', 'carcinoma', 'scc', 'adenocarcinoma', 'hguc'
        ]):
            return 'malignant'
        elif any(term in class_name for term in [
            'suspicious', 'lsil', 'auc'
        ]):
            return 'suspicious'
        elif any(term in class_name for term in [
            'diseased', 'ascus', 'asch', 'shguc'
        ]):
            return 'abnormal'
        elif any(term in class_name for term in [
            'dysbacteriosis', 'herpes', 'vaginalis', 'monilia', 'ec'
        ]):
            return 'inflammatory'
        else:
            return 'normal'
    
    def _initialize_weights(self, class_names: List[str], device: torch.device):
        """初始化权重张量"""
        if self._weights_initialized:
            return
        
        num_classes = len(class_names)
        class_weights = torch.ones(num_classes, device=device)
        priority_weights = torch.ones(num_classes, device=device)
        
        for i, class_name in enumerate(class_names):
            # 类别权重
            if class_name in self.class_weights:
                class_weights[i] = self.class_weights[class_name]
            
            # 优先级权重
            priority = self._classify_medical_priority(class_name)
            if priority in self.medical_priority_weights:
                priority_weights[i] = self.medical_priority_weights[priority]
        
        self._class_weight_tensor = class_weights
        self._priority_weight_tensor = priority_weights
        self._weights_initialized = True
    
    def _compute_dynamic_alpha(self, targets: torch.Tensor) -> torch.Tensor:
        """计算动态alpha值"""
        if not self.use_dynamic_alpha:
            return torch.full_like(targets, self.alpha, dtype=torch.float)
        
        # 计算每个类别的样本数量
        unique_classes, counts = torch.unique(targets, return_counts=True)
        total_samples = targets.numel()
        
        # 动态调整alpha - 样本少的类别获得更高的alpha值
        dynamic_alpha = torch.full_like(targets, self.alpha, dtype=torch.float)
        for cls, count in zip(unique_classes, counts):
            if cls >= 0:  # 忽略背景类
                freq = count.float() / total_samples
                # alpha与频率成反比
                alpha_val = min(0.9, max(0.1, self.alpha / freq))
                dynamic_alpha[targets == cls] = alpha_val
        
        return dynamic_alpha
    
    def _focal_loss_with_weights(self,
                                 pred: torch.Tensor,
                                 target: torch.Tensor,
                                 class_names: List[str]) -> torch.Tensor:
        """带权重的Focal Loss计算"""
        device = pred.device
        self._initialize_weights(class_names, device)
        
        # 计算基础focal loss
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        
        # 动态alpha
        if self.use_dynamic_alpha:
            alpha_t = self._compute_dynamic_alpha(target)
        else:
            alpha_t = torch.full_like(target, self.alpha, dtype=torch.float)
        
        # Focal权重
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        
        # 类别权重
        class_weight = self._class_weight_tensor[target]
        
        # 医学优先级权重
        priority_weight = self._priority_weight_tensor[target]
        
        # 组合所有权重
        total_weight = focal_weight * class_weight * priority_weight
        
        # 应用权重
        focal_loss = total_weight * ce_loss
        
        return focal_loss
    
    def _hard_negative_mining(self, loss: torch.Tensor) -> torch.Tensor:
        """难例挖掘"""
        if not self.use_hard_mining:
            return loss
        
        # 选择损失最大的样本
        num_samples = int(loss.numel() * self.hard_mining_ratio)
        _, indices = torch.topk(loss.view(-1), num_samples)
        
        # 只保留难例的损失
        hard_loss = torch.zeros_like(loss.view(-1))
        hard_loss[indices] = loss.view(-1)[indices]
        
        return hard_loss.view(loss.shape)
    
    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                class_names: List[str],
                weight: Optional[torch.Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> torch.Tensor:
        """前向传播
        
        Args:
            pred: 预测logits, shape (N, num_classes)
            target: 目标标签, shape (N,)
            class_names: 类别名称列表
            weight: 样本权重
            avg_factor: 平均因子
            reduction_override: 降维方式覆盖
        
        Returns:
            损失值
        """
        reduction = reduction_override if reduction_override else self.reduction
        
        # 计算focal loss
        focal_loss = self._focal_loss_with_weights(pred, target, class_names)
        
        # 难例挖掘
        focal_loss = self._hard_negative_mining(focal_loss)
        
        # 应用额外权重
        if weight is not None:
            focal_loss = focal_loss * weight
        
        # 降维
        focal_loss = weight_reduce_loss(
            focal_loss, weight=None, reduction=reduction, avg_factor=avg_factor
        )
        
        return focal_loss * self.loss_weight


@MODELS.register_module()
class MedicalHierarchicalLoss(nn.Module):
    """医学层次化损失函数
    
    考虑医学诊断的层次结构：
    1. 正常 vs 异常
    2. 良性 vs 恶性
    3. 具体细胞类型
    """
    
    def __init__(self,
                 hierarchy_weights: Optional[Dict[str, float]] = None,
                 level_weights: Optional[List[float]] = None,
                 loss_weight: float = 1.0):
        """初始化层次化损失
        
        Args:
            hierarchy_weights: 层次权重字典
            level_weights: 各层级权重
            loss_weight: 总体损失权重
        """
        super().__init__()
        if level_weights is None:
            level_weights = [1.0, 2.0, 3.0]
        self.loss_weight = loss_weight
        self.level_weights = level_weights
        
        # 定义医学诊断层次结构
        self.hierarchy = self._build_medical_hierarchy()
        
        # 创建各层级的损失函数
        self.level_losses = nn.ModuleList([
            nn.CrossEntropyLoss(reduction='mean') for _ in range(len(level_weights))
        ])
    
    def _build_medical_hierarchy(self) -> Dict[str, Dict]:
        """构建医学诊断层次结构"""
        return {
            # 第一层：正常 vs 异常
            'level_0': {
                'normal': 0,
                'abnormal': 1
            },
            # 第二层：良性 vs 恶性
            'level_1': {
                'normal': 0,
                'benign': 1,
                'malignant': 2
            },
            # 第三层：具体类型（原始类别）
            'level_2': {}  # 动态填充
        }
    
    def _map_to_hierarchy_levels(self, class_names: List[str], targets: torch.Tensor) -> List[torch.Tensor]:
        """将原始标签映射到各层次级别"""
        level_targets = []
        
        # 更新第三层映射
        for i, name in enumerate(class_names):
            self.hierarchy['level_2'][name] = i
        
        for level in range(len(self.level_weights)):
            if level == 0:
                # 第一层：正常 vs 异常
                level_target = torch.zeros_like(targets)
                for i, name in enumerate(class_names):
                    if any(term in name.lower() for term in ['negative', 'normal', 'nilm']):
                        level_target[targets == i] = 0  # 正常
                    else:
                        level_target[targets == i] = 1  # 异常
                level_targets.append(level_target)
                
            elif level == 1:
                # 第二层：良性 vs 恶性
                level_target = torch.zeros_like(targets)
                for i, name in enumerate(class_names):
                    if any(term in name.lower() for term in ['negative', 'normal', 'nilm']):
                        level_target[targets == i] = 0  # 正常
                    elif any(term in name.lower() for term in [
                        'malignant', 'cancer', 'carcinoma', 'scc', 'adenocarcinoma'
                    ]):
                        level_target[targets == i] = 2  # 恶性
                    else:
                        level_target[targets == i] = 1  # 良性异常
                level_targets.append(level_target)
                
            else:
                # 第三层：原始类别
                level_targets.append(targets)
        
        return level_targets
    
    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                class_names: List[str]) -> torch.Tensor:
        """前向传播"""
        # 映射到各层次级别
        level_targets = self._map_to_hierarchy_levels(class_names, target)
        
        total_loss = 0.0
        
        for level, (weight, level_target) in enumerate(zip(self.level_weights, level_targets)):
            if level < 2:
                # 前两层需要重新构建预测
                num_classes = len(torch.unique(level_target))
                if num_classes > 1:
                    # 聚合预测到相应的层次级别
                    level_pred = self._aggregate_predictions(pred, level_target, class_names, level)
                    loss = self.level_losses[level](level_pred, level_target)
                    total_loss += weight * loss
            else:
                # 第三层使用原始预测
                loss = self.level_losses[level](pred, level_target)
                total_loss += weight * loss
        
        return total_loss * self.loss_weight
    
    def _aggregate_predictions(self, pred: torch.Tensor, target: torch.Tensor, 
                              class_names: List[str], level: int) -> torch.Tensor:
        """聚合预测到相应层次级别"""
        device = pred.device
        num_samples = pred.shape[0]
        num_level_classes = len(torch.unique(target))
        
        level_pred = torch.zeros(num_samples, num_level_classes, device=device)
        
        # 根据层次级别聚合
        for i, name in enumerate(class_names):
            if level == 0:
                # 正常 vs 异常
                if any(term in name.lower() for term in ['negative', 'normal', 'nilm']):
                    level_pred[:, 0] += pred[:, i]  # 正常
                else:
                    level_pred[:, 1] += pred[:, i]  # 异常
            elif level == 1:
                # 正常 vs 良性 vs 恶性
                if any(term in name.lower() for term in ['negative', 'normal', 'nilm']):
                    level_pred[:, 0] += pred[:, i]  # 正常
                elif any(term in name.lower() for term in [
                    'malignant', 'cancer', 'carcinoma', 'scc', 'adenocarcinoma'
                ]):
                    level_pred[:, 2] += pred[:, i]  # 恶性
                else:
                    level_pred[:, 1] += pred[:, i]  # 良性异常
        
        return level_pred


class MedicalBalancedSampler:
    """医学数据平衡采样器
    
    用于训练时的类别平衡采样
    """
    
    def __init__(self,
                 oversample_ratio: float = 2.0,
                 undersample_ratio: float = 0.5,
                 priority_classes: List[str] = None):
        """初始化平衡采样器
        
        Args:
            oversample_ratio: 过采样比率
            undersample_ratio: 欠采样比率
            priority_classes: 优先采样的类别
        """
        self.oversample_ratio = oversample_ratio
        self.undersample_ratio = undersample_ratio
        self.priority_classes = priority_classes or [
            'hsil_scc_omn', 'agc_adenocarcinoma_em', 
            'Thyroid gland-Malignant tumour', 'Thyroid gland-Papillary cancer'
        ]
    
    def sample(self, dataset, batch_size: int) -> List[int]:
        """采样批次数据
        
        Args:
            dataset: 数据集
            batch_size: 批次大小
        
        Returns:
            采样的索引列表
        """
        # 统计各类别的样本数量
        class_counts = {}
        class_indices = {}
        
        for idx in range(len(dataset)):
            # 假设数据集有get_ann_info方法
            ann_info = dataset.get_ann_info(idx)
            for label in ann_info['labels']:
                class_name = dataset.CLASSES[label]
                if class_name not in class_counts:
                    class_counts[class_name] = 0
                    class_indices[class_name] = []
                class_counts[class_name] += 1
                class_indices[class_name].append(idx)
        
        # 计算采样权重
        total_samples = sum(class_counts.values())
        sampling_weights = {}
        
        for class_name, count in class_counts.items():
            base_weight = total_samples / (len(class_counts) * count)
            
            if class_name in self.priority_classes:
                # 优先类别过采样
                sampling_weights[class_name] = base_weight * self.oversample_ratio
            elif count > total_samples / len(class_counts):
                # 高频类别欠采样
                sampling_weights[class_name] = base_weight * self.undersample_ratio
            else:
                sampling_weights[class_name] = base_weight
        
        # 根据权重采样
        sampled_indices = []
        for _ in range(batch_size):
            # 随机选择类别
            classes = list(sampling_weights.keys())
            weights = list(sampling_weights.values())
            weights = np.array(weights) / sum(weights)
            
            selected_class = np.random.choice(classes, p=weights)
            
            # 从选定类别中随机选择样本
            if class_indices[selected_class]:
                selected_idx = np.random.choice(class_indices[selected_class])
                sampled_indices.append(selected_idx)
        
        return sampled_indices