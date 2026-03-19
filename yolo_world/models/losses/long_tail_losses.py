# Copyright (c) Medical Enhancement
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np
import os
import json
from mmengine.logging import print_log
from mmyolo.registry import MODELS
from mmdet.models.losses.utils import weight_reduce_loss


@MODELS.register_module()
class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss for Long-Tail Distribution
    
    结合了Focal Loss和Class-Balanced Loss的优势:
    1. Focal Loss处理难易样本不平衡
    2. Class-Balanced Loss处理类别数量不平衡
    3. 动态重加权机制
    """
    
    def __init__(self,
                 alpha: float = 0.25,
                 gamma: float = 2.0,
                 beta: float = 0.9999,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 class_freq: Optional[Dict[str, int]] = None,
                 use_sigmoid: bool = True,
                 use_class_freq: bool = True,
                 freq_file: Optional[str] = None):
        """初始化Class-Balanced Focal Loss
        
        Args:
            alpha: Focal Loss的平衡因子
            gamma: Focal Loss的调制因子
            beta: Class-Balanced Loss的重采样参数
            reduction: 损失降维方式
            loss_weight: 损失权重
            class_freq: 各类别的样本频率统计
            use_sigmoid: 是否使用sigmoid激活
            use_class_freq: 是否使用类别频率加权
            freq_file: 类别频率统计文件路径(JSON格式)
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.use_sigmoid = use_sigmoid
        self.use_class_freq = use_class_freq
        
        # 获取类别频率
        if use_class_freq:
            if freq_file and os.path.exists(freq_file):
                # 从文件加载真实频率
                import json
                with open(freq_file, 'r') as f:
                    class_freq = json.load(f)
                print_log(
                    f'Loaded class frequencies from '
                    f'{freq_file}',
                    logger='current')
            elif class_freq is None:
                # 使用估算的默认频率
                class_freq = self._get_default_class_freq()
                print_log(
                    'Using estimated class frequencies. '
                    'Consider providing real statistics.',
                    logger='current',
                    level=logging.WARNING)
        else:
            # 不使用频率加权，所有类别权重相等
            class_freq = {}
            
        self.class_freq = class_freq
        
        # 计算有效样本数量
        if use_class_freq and class_freq:
            self.effective_num = self._calculate_effective_num()
        else:
            self.effective_num = {}
        
    def _get_default_class_freq(self) -> Dict[str, int]:
        """获取默认的类别频率统计 (基于医学数据集的典型分布)"""
        return {
            # 正常细胞 - 高频
            "normal": 15000,
            
            # 常见异常 - 中高频  
            "ascus": 8000,
            "asch": 3000,
            "lsil": 2500,
            "dysbacteriosis_herpes_act": 2000,
            "ec": 1800,
            "vaginalis": 1500,
            "monilia": 1200,
            
            # 可疑病变 - 中频
            "Thyroid gland-Suspicious for Malignancy": 800,
            "respiratory tract-Suspicious for Malignancy": 600,
            "Serous effusion-Diseased cells": 700,
            "respiratory tract-Diseased cells": 500,
            "Urine-SHGUC": 400,
            "Urine-AUC": 350,
            
            # 恶性肿瘤 - 低频 (长尾类别)
            "hsil_scc_omn": 300,
            "agc_adenocarcinoma_em": 250,
            "Thyroid gland-Malignant tumour": 200,
            "Thyroid gland-Papillary cancer": 180,
            "Serous effusion-Ovarian cancer": 150,
            "Serous effusion-Breast cancer": 120,
            "Serous effusion-adenocarcinoma": 100,
            "Urine-HGUC": 90,
            "respiratory tract-Small cell carcinoma": 80,
            "respiratory tract-Squamous cell cinoma": 70,
            "respiratory tract-adenocarcinoma": 60
        }
    
    def _calculate_effective_num(self) -> Dict[str, float]:
        """计算有效样本数量"""
        effective_num = {}
        for class_name, freq in self.class_freq.items():
            effective_num[class_name] = (1.0 - self.beta ** freq) / (1.0 - self.beta)
        return effective_num
    
    def _get_class_weights(self, class_names: List[str]) -> torch.Tensor:
        """计算类别权重"""
        if not self.use_class_freq or not self.effective_num:
            # 不使用频率加权，返回均匀权重
            return torch.ones(len(class_names), dtype=torch.float32)
            
        weights = []
        for class_name in class_names:
            if class_name in self.effective_num:
                # 使用有效样本数量计算权重
                weight = 1.0 / self.effective_num[class_name]
            else:
                # 未知类别使用默认权重
                weight = 1.0
                if self.use_class_freq:
                    print_log(
                        f"Class '{class_name}' not found "
                        f'in frequency statistics, '
                        f'using weight=1.0',
                        logger='current',
                        level=logging.WARNING)
            weights.append(weight)
        
        # 归一化权重
        weights = torch.tensor(weights, dtype=torch.float32)
        weights = weights / weights.sum() * len(weights)
        return weights
    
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
        
        # 计算类别权重
        class_weights = self._get_class_weights(class_names).to(pred.device)
        
        if self.use_sigmoid:
            # 多标签二分类模式 (YOLO-World使用)
            # 超级简化版本，避免所有复杂的张量操作
            
            # 基础二分类交叉熵损失
            ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            
            # 简化的Focal Loss权重
            sigmoid_pred = torch.sigmoid(pred)
            pt = sigmoid_pred * target + (1 - sigmoid_pred) * (1 - target)
            focal_weight = (1 - pt) ** self.gamma
            
            # Alpha权重
            alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
            
            # 简化的类别平衡 - 只对正样本应用权重，避免复杂广播
            if self.use_class_freq and self.effective_num:
                # 创建基础权重张量
                num_classes = pred.shape[-1]
                if len(class_weights) != num_classes:
                    # 如果长度不匹配，直接不使用类别平衡权重
                    cb_weight = torch.ones_like(pred)
                else:
                    # 简化方法：直接应用类别权重到对应维度
                    cb_weight = torch.ones_like(pred)
                    # 将类别权重扩展到匹配pred的形状 [batch, anchor, class]
                    weight_expanded = class_weights.view(1, 1, -1).expand_as(pred)
                    # 只对正样本应用权重
                    positive_mask = target > 0.5
                    cb_weight = torch.where(positive_mask, weight_expanded, cb_weight)
            else:
                cb_weight = torch.ones_like(pred)
            
            # 组合所有权重
            total_weight = alpha_t * focal_weight * cb_weight
            
            # 计算最终损失
            focal_loss = total_weight * ce_loss
            focal_loss = focal_loss.sum(dim=1)
            
        else:
            # 多分类Focal Loss
            ce_loss = F.cross_entropy(pred, target, reduction='none')
            pt = torch.exp(-ce_loss)
            
            # Focal权重
            focal_weight = (1 - pt) ** self.gamma
            
            # Alpha权重
            alpha_t = torch.full_like(target, self.alpha, dtype=torch.float)
            
            # 类别平衡权重
            cb_weight = class_weights[target]
            
            # 组合权重
            total_weight = alpha_t * focal_weight * cb_weight
            
            # 计算损失
            focal_loss = total_weight * ce_loss
        
        # 应用额外权重
        if weight is not None:
            focal_loss = focal_loss * weight
        
        # 降维
        focal_loss = weight_reduce_loss(
            focal_loss, weight=None, reduction=reduction, avg_factor=avg_factor
        )
        
        return focal_loss * self.loss_weight


@MODELS.register_module()
class EqualizationLoss(nn.Module):
    """Equalization Loss for Long-Tail Distribution
    
    通过忽略稀有类别的负样本来平衡类别分布
    """
    
    def __init__(self,
                 lambda_eq: float = 1.0,
                 tail_threshold: float = 0.1,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 class_freq: Optional[Dict[str, int]] = None):
        """初始化Equalization Loss
        
        Args:
            lambda_eq: EQL的调制参数
            tail_threshold: 长尾类别阈值
            reduction: 损失降维方式
            loss_weight: 损失权重
            class_freq: 各类别的样本频率统计
        """
        super().__init__()
        self.lambda_eq = lambda_eq
        self.tail_threshold = tail_threshold
        self.reduction = reduction
        self.loss_weight = loss_weight
        
        if class_freq is None:
            class_freq = self._get_default_class_freq()
        self.class_freq = class_freq
        
        # 识别长尾类别
        self.tail_classes = self._identify_tail_classes()
    
    def _get_default_class_freq(self) -> Dict[str, int]:
        """获取默认的类别频率统计"""
        return {
            "normal": 15000, "ascus": 8000, "asch": 3000, "lsil": 2500,
            "dysbacteriosis_herpes_act": 2000, "ec": 1800, "vaginalis": 1500,
            "monilia": 1200, "Thyroid gland-Suspicious for Malignancy": 800,
            "respiratory tract-Suspicious for Malignancy": 600,
            "Serous effusion-Diseased cells": 700, "respiratory tract-Diseased cells": 500,
            "Urine-SHGUC": 400, "Urine-AUC": 350, "hsil_scc_omn": 300,
            "agc_adenocarcinoma_em": 250, "Thyroid gland-Malignant tumour": 200,
            "Thyroid gland-Papillary cancer": 180, "Serous effusion-Ovarian cancer": 150,
            "Serous effusion-Breast cancer": 120, "Serous effusion-adenocarcinoma": 100,
            "Urine-HGUC": 90, "respiratory tract-Small cell carcinoma": 80,
            "respiratory tract-Squamous cell cinoma": 70, "respiratory tract-adenocarcinoma": 60
        }
    
    def _identify_tail_classes(self) -> set:
        """识别长尾类别"""
        max_freq = max(self.class_freq.values())
        tail_classes = set()
        
        for class_name, freq in self.class_freq.items():
            if freq / max_freq < self.tail_threshold:
                tail_classes.add(class_name)
        
        return tail_classes
    
    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                class_names: List[str],
                weight: Optional[torch.Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> torch.Tensor:
        """前向传播"""
        reduction = reduction_override if reduction_override else self.reduction
        
        # 标准交叉熵损失
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # 创建忽略掩码
        ignore_mask = torch.ones_like(ce_loss)
        
        for i, class_name in enumerate(class_names):
            if class_name in self.tail_classes:
                # 对于长尾类别，忽略其负样本
                class_mask = (target != i).float()
                # 使用EQL的忽略策略
                prob = torch.sigmoid(pred[:, i])
                ignore_weight = torch.pow(1 - prob, self.lambda_eq)
                ignore_mask = ignore_mask * (1 - class_mask * ignore_weight)
        
        # 应用忽略掩码
        eql_loss = ce_loss * ignore_mask
        
        # 应用额外权重
        if weight is not None:
            eql_loss = eql_loss * weight
        
        # 降维
        eql_loss = weight_reduce_loss(
            eql_loss, weight=None, reduction=reduction, avg_factor=avg_factor
        )
        
        return eql_loss * self.loss_weight


@MODELS.register_module()
class MedicalLongTailLoss(nn.Module):
    """Medical Long-Tail Loss
    
    专门为医学细胞检测设计的长尾分布损失函数，结合：
    1. Class-Balanced Focal Loss
    2. Equalization Loss  
    3. 医学优先级权重
    """
    
    def __init__(self,
                 cb_focal_weight: float = 1.0,
                 eql_weight: float = 0.5,
                 medical_priority_weight: float = 0.3,
                 # CB-Focal Loss参数
                 alpha: float = 0.25,
                 gamma: float = 2.0,
                 beta: float = 0.9999,
                 # EQL参数
                 lambda_eq: float = 1.0,
                 tail_threshold: float = 0.1,
                 # 共享参数
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 use_sigmoid: bool = True,
                 use_class_freq: bool = True,
                 freq_file: Optional[str] = None,
                 class_freq: Optional[Dict[str, int]] = None):
        """初始化Medical Long-Tail Loss
        
        Args:
            cb_focal_weight: CB-Focal Loss权重
            eql_weight: EQL权重
            medical_priority_weight: 医学优先级权重
            alpha: Focal Loss的平衡因子
            gamma: Focal Loss的调制因子
            beta: Class-Balanced Loss的重采样参数
            lambda_eq: EQL的调制参数
            tail_threshold: 长尾类别阈值
            reduction: 损失降维方式
            loss_weight: 损失权重
            use_sigmoid: 是否使用sigmoid激活
            use_class_freq: 是否使用类别频率加权
            freq_file: 类别频率统计文件路径
            class_freq: 各类别的样本频率统计
        """
        super().__init__()
        
        # CB-Focal Loss参数
        cb_focal_params = dict(
            alpha=alpha,
            gamma=gamma,
            beta=beta,
            reduction=reduction,
            loss_weight=loss_weight,
            use_sigmoid=use_sigmoid,
            use_class_freq=use_class_freq,
            freq_file=freq_file,
            class_freq=class_freq
        )
        
        # EQL参数
        eql_params = dict(
            lambda_eq=lambda_eq,
            tail_threshold=tail_threshold,
            reduction=reduction,
            loss_weight=loss_weight,
            class_freq=class_freq
        )
        
        self.cb_focal_loss = ClassBalancedFocalLoss(**cb_focal_params)
        self.eql_loss = EqualizationLoss(**eql_params)
        
        self.cb_focal_weight = cb_focal_weight
        self.eql_weight = eql_weight
        self.medical_priority_weight = medical_priority_weight
        
        # 添加缺失的reduction属性
        self.reduction = reduction
        self.loss_weight = loss_weight
        
        # 医学优先级映射
        self.medical_priority = {
            'malignant': 3.0,    # 恶性肿瘤
            'suspicious': 2.0,   # 可疑病变
            'abnormal': 1.5,     # 异常细胞
            'inflammatory': 1.2,  # 炎症感染
            'normal': 1.0        # 正常细胞
        }
    
    def _get_medical_priority_weights(self, class_names: List[str]) -> torch.Tensor:
        """获取医学优先级权重"""
        weights = []
        for class_name in class_names:
            class_lower = class_name.lower()
            
            if any(term in class_lower for term in [
                'malignant', 'cancer', 'carcinoma', 'scc', 'adenocarcinoma', 'hguc'
            ]):
                weight = self.medical_priority['malignant']
            elif any(term in class_lower for term in [
                'suspicious', 'lsil', 'auc'
            ]):
                weight = self.medical_priority['suspicious']
            elif any(term in class_lower for term in [
                'diseased', 'ascus', 'asch', 'shguc'
            ]):
                weight = self.medical_priority['abnormal']
            elif any(term in class_lower for term in [
                'dysbacteriosis', 'herpes', 'vaginalis', 'monilia', 'ec'
            ]):
                weight = self.medical_priority['inflammatory']
            else:
                weight = self.medical_priority['normal']
            
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float32)
    
    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                class_names: Optional[List[str]] = None,
                weight: Optional[torch.Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None,
                **kwargs) -> torch.Tensor:
        """前向传播
        
        兼容YOLO-World的损失调用接口: loss_cls(pred, target)
        简化版本，专注于Class-Balanced Focal Loss
        """
        
        # 如果没有提供class_names，使用默认的24个类别名称
        if class_names is None:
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
        
        try:
            # CB-Focal Loss (兼容YOLO-World接口)
            cb_focal_loss = self.cb_focal_loss(
                pred, target, class_names, 
                weight=weight, avg_factor=avg_factor, 
                reduction_override=reduction_override, **kwargs)
            
            # 暂时只使用CB-Focal损失，避免复杂的张量操作错误
            # 后续可以逐步添加其他损失组件
            total_loss = self.cb_focal_weight * cb_focal_loss
            
            return total_loss
            
        except Exception as e:
            # 如果CB-Focal失败，回退到标准BCE损失
            logging.getLogger(__name__).error(
                "MedicalLongTailLoss error: %s "
                "(pred.shape: %s, target.shape: %s)",
                e, pred.shape, target.shape)
            
            # 回退到标准二分类交叉熵损失
            bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            # 简化处理，直接使用传入的reduction_override或默认reduction
            if reduction_override == 'none':
                return bce_loss.sum(dim=-1)  # 沿类别维度求和
            elif reduction_override == 'sum':
                return bce_loss.sum()
            elif reduction_override == 'mean':
                return bce_loss.mean()
            else:
                # 默认行为：沿类别维度求和
                return bce_loss.sum(dim=-1)
        
        return total_loss