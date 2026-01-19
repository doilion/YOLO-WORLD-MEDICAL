# Copyright (c) Tencent Inc. All rights reserved.
"""
YOLO-World PAFPN网络实现

本文件实现了YOLO-World中的Path Aggregation Feature Pyramid Network (PAFPN)，
在原始YOLOv8 PAFPN基础上增加了文本-图像特征融合功能。

主要组件：
- YOLOWorldPAFPN: 基础的多模态PAFPN网络
- YOLOWorldDualPAFPN: 带文本增强器的双路径PAFPN网络

维度说明：
- img_feats: List[Tensor], 图像特征 [B, C_i, H_i, W_i] for i in [P3, P4, P5]
- txt_feats: Tensor, 文本特征 [B, num_classes, text_channels]
"""
import copy
from typing import List, Union

import torch
import torch.nn as nn
from torch import Tensor
from mmdet.utils import ConfigType, OptMultiConfig

from mmyolo.registry import MODELS
from mmyolo.models.utils import make_divisible, make_round
from mmyolo.models.necks.yolov8_pafpn import YOLOv8PAFPN


@MODELS.register_module()
class YOLOWorldPAFPN(YOLOv8PAFPN):
    """
    YOLO-World路径聚合网络 (Path Aggregation Network)
    
    继承自YOLOv8PAFPN，增加了文本-图像特征融合功能。
    通过Cross-Attention机制实现多模态特征交互。
    
    Args:
        in_channels (List[int]): 输入特征图通道数列表，对应backbone的P3,P4,P5层
        out_channels (Union[List[int], int]): 输出特征图通道数列表
        guide_channels (int): 文本特征的通道数，用于指导图像特征融合
        embed_channels (List[int]): 注意力机制中的嵌入维度列表，对应不同尺度
        num_heads (List[int]): 多头注意力的头数列表，对应不同尺度
        deepen_factor (float): 网络深度缩放因子
        widen_factor (float): 网络宽度缩放因子
        num_csp_blocks (int): CSP块的数量
        freeze_all (bool): 是否冻结所有参数
        block_cfg (ConfigType): CSP块的配置
        norm_cfg (ConfigType): 归一化层配置
        act_cfg (ConfigType): 激活函数配置
        init_cfg (OptMultiConfig): 初始化配置
    
    维度流程：
        输入: img_feats [B,C1,H1,W1], [B,C2,H2,W2], [B,C3,H3,W3]
             txt_feats [B, num_classes, guide_channels]
        输出: 3个尺度的融合特征图 [B,out_C1,H1,W1], [B,out_C2,H2,W2], [B,out_C3,H3,W3]
    """
    def __init__(self,
                 in_channels: List[int],              # 例如: [256, 512, 512] for YOLOv8-L
                 out_channels: Union[List[int], int], # 例如: [256, 512, 512]
                 guide_channels: int,                 # 例如: 512 (CLIP文本特征维度)
                 embed_channels: List[int],           # 例如: [128, 256, 256] (不同尺度的嵌入维度)
                 num_heads: List[int],                # 例如: [4, 8, 8] (多头注意力头数)
                 deepen_factor: float = 1.0,          # 网络深度缩放因子 (L版本=1.0)
                 widen_factor: float = 1.0,           # 网络宽度缩放因子 (L版本=1.0)
                 num_csp_blocks: int = 3,             # CSP块数量
                 freeze_all: bool = False,            # 是否冻结所有参数
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),  # CSP块配置
                 norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),  # BN配置
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),            # SiLU激活函数
                 init_cfg: OptMultiConfig = None) -> None:
        
        # 保存文本-图像融合相关参数
        self.guide_channels = guide_channels    # 文本特征维度，用于Cross-Attention
        self.embed_channels = embed_channels    # 各尺度的嵌入维度 [128, 256, 256]
        self.num_heads = num_heads             # 各尺度的注意力头数 [4, 8, 8]
        self.block_cfg = block_cfg             # CSP块配置，包含Cross-Attention
        
        # 调用父类初始化，构建基础PAFPN结构
        super().__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         deepen_factor=deepen_factor,
                         widen_factor=widen_factor,
                         num_csp_blocks=num_csp_blocks,
                         freeze_all=freeze_all,
                         norm_cfg=norm_cfg,
                         act_cfg=act_cfg,
                         init_cfg=init_cfg)

    def build_top_down_layer(self, idx: int) -> nn.Module:
        """
        构建Top-Down路径的融合层
        
        Top-Down路径从高层语义特征向低层传递信息，同时融合文本特征。
        每个Top-Down层接收两个图像特征输入和文本特征，输出融合后的特征。
        
        Args:
            idx (int): 层索引，对应不同的特征金字塔级别 (1或2，对应P4->P3, P5->P4)
        
        Returns:
            nn.Module: 构建的Top-Down融合层，通常是CSPLayerWithTwoConv + Cross-Attention
            
        维度流程 (以idx=1, P5->P4为例):
            输入: 
                - 上采样特征: [B, C_high, H_low, W_low] 
                - 当前层特征: [B, C_low, H_low, W_low]
                - 文本特征: [B, num_classes, guide_channels]
            输出: [B, out_channels[idx-1], H_low, W_low]
        """
        # 深拷贝基础配置，避免修改原始配置
        block_cfg = copy.deepcopy(self.block_cfg)
        
        # 更新配置参数，适配当前层的维度需求
        block_cfg.update(
            dict(
                # 输入通道数 = 上一层通道数 + 当前层通道数 (拼接后的通道数)
                in_channels=make_divisible(
                    (self.in_channels[idx - 1] + self.in_channels[idx]),
                    self.widen_factor),
                    
                # 输出通道数 = 目标输出通道数
                out_channels=make_divisible(self.out_channels[idx - 1],
                                            self.widen_factor),
                
                # 文本特征通道数，用于Cross-Attention的Key/Value
                guide_channels=self.guide_channels,
                
                # 注意力机制的嵌入维度 (Q,K,V的投影维度)
                embed_channels=make_round(self.embed_channels[idx - 1],
                                          self.widen_factor),
                
                # 多头注意力的头数
                num_heads=make_round(self.num_heads[idx - 1],
                                     self.widen_factor),
                
                # CSP块的数量 (根据深度因子调整)
                num_blocks=make_round(self.num_csp_blocks,
                                      self.deepen_factor),
                
                # 不使用残差连接 (因为输入输出维度可能不同)
                add_identity=False,
                
                # 归一化和激活函数配置
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))
        
        # 根据配置构建实际的网络层
        return MODELS.build(block_cfg)

    def build_bottom_up_layer(self, idx: int) -> nn.Module:
        """
        构建Bottom-Up路径的融合层
        
        Bottom-Up路径从低层细节特征向高层传递信息，同时融合文本特征。
        每个Bottom-Up层接收两个图像特征输入和文本特征，输出融合后的特征。
        
        Args:
            idx (int): 层索引，对应不同的特征金字塔级别 (0或1，对应P3->P4, P4->P5)
        
        Returns:
            nn.Module: 构建的Bottom-Up融合层，通常是CSPLayerWithTwoConv + Cross-Attention
            
        维度流程 (以idx=0, P3->P4为例):
            输入:
                - 下采样特征: [B, C_low, H_high//2, W_high//2]
                - 高层特征: [B, C_high, H_high//2, W_high//2] 
                - 文本特征: [B, num_classes, guide_channels]
            输出: [B, out_channels[idx+1], H_high//2, W_high//2]
        """
        # 深拷贝基础配置，避免修改原始配置
        block_cfg = copy.deepcopy(self.block_cfg)
        
        # 更新配置参数，适配当前层的维度需求
        block_cfg.update(
            dict(
                # 输入通道数 = 当前层输出通道数 + 下一层输出通道数 (拼接后的通道数)
                in_channels=make_divisible(
                    (self.out_channels[idx] + self.out_channels[idx + 1]),
                    self.widen_factor),
                    
                # 输出通道数 = 目标层的输出通道数
                out_channels=make_divisible(self.out_channels[idx + 1],
                                            self.widen_factor),
                
                # 文本特征通道数，用于Cross-Attention的Key/Value
                guide_channels=self.guide_channels,
                
                # 注意力机制的嵌入维度 (对应目标层)
                embed_channels=make_round(self.embed_channels[idx + 1],
                                          self.widen_factor),
                
                # 多头注意力的头数 (对应目标层)
                num_heads=make_round(self.num_heads[idx + 1],
                                     self.widen_factor),
                
                # CSP块的数量 (根据深度因子调整)
                num_blocks=make_round(self.num_csp_blocks,
                                      self.deepen_factor),
                
                # 不使用残差连接 (因为输入输出维度可能不同)
                add_identity=False,
                
                # 归一化和激活函数配置
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))
        
        # 根据配置构建实际的网络层
        return MODELS.build(block_cfg)

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor = None) -> tuple:
        """
        YOLO-World PAFPN前向传播
        
        实现多尺度图像特征与文本特征的融合，遵循PAFPN的Top-Down和Bottom-Up路径。
        
        Args:
            img_feats (List[Tensor]): 多尺度图像特征列表
                - img_feats[0]: P3特征 [B, C1, H1, W1] (高分辨率, 低语义)
                - img_feats[1]: P4特征 [B, C2, H2, W2] (中分辨率, 中语义)  
                - img_feats[2]: P5特征 [B, C3, H3, W3] (低分辨率, 高语义)
            txt_feats (Tensor, optional): 文本特征 [B, num_classes, guide_channels]
                
        Returns:
            tuple: 3个尺度的融合后特征图
                - [B, out_C1, H1, W1]: P3输出特征
                - [B, out_C2, H2, W2]: P4输出特征  
                - [B, out_C3, H3, W3]: P5输出特征
                
        网络流程:
            1. Reduce layers: 统一输入特征的通道数
            2. Top-Down path: P5->P4->P3，传递高层语义信息
            3. Bottom-Up path: P3->P4->P5，传递低层细节信息
            4. Output layers: 生成最终的多尺度特征
        """
        assert len(img_feats) == len(self.in_channels), \
            f"输入特征数量({len(img_feats)})与配置的输入通道数量({len(self.in_channels)})不匹配"
        
        # =================== 1. Reduce Layers ===================
        # 将不同backbone层的特征图统一到相同的通道数，便于后续融合
        # 维度: [B, in_channels[i], Hi, Wi] -> [B, out_channels[i], Hi, Wi]
        reduce_outs = []
        for idx in range(len(self.in_channels)):
            reduce_outs.append(self.reduce_layers[idx](img_feats[idx]))

        # =================== 2. Top-Down Path ===================
        # 从高层语义特征(P5)向低层传递信息，同时融合文本特征
        # 路径: P5 -> P4 -> P3
        inner_outs = [reduce_outs[-1]]  # 初始化为P5特征 [B, out_C3, H3, W3]
        
        for idx in range(len(self.in_channels) - 1, 0, -1):  # idx: 2->1, 1->0
            # 获取高层特征和当前层特征
            feat_high = inner_outs[0]           # 来自上一次Top-Down的输出
            feat_low = reduce_outs[idx - 1]     # 当前层的Reduce输出
            
            # 上采样高层特征以匹配低层特征的空间分辨率
            # 维度: [B, C_high, H_high, W_high] -> [B, C_high, H_low, W_low]
            upsample_feat = self.upsample_layers[len(self.in_channels) - 1 - idx](feat_high)
            
            # 拼接上采样特征和当前层特征
            if self.upsample_feats_cat_first:
                # 上采样特征在前: [upsample, current]
                top_down_layer_inputs = torch.cat([upsample_feat, feat_low], 1)
            else:
                # 当前层特征在前: [current, upsample]  
                top_down_layer_inputs = torch.cat([feat_low, upsample_feat], 1)
            
            # 通过Top-Down层进行特征融合，同时融合文本特征
            # 维度: [B, C_concat, H_low, W_low] + [B, num_classes, guide_channels] 
            #    -> [B, out_channels[idx-1], H_low, W_low]
            inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
                top_down_layer_inputs, txt_feats)
            inner_outs.insert(0, inner_out)  # 插入到列表开头

        # =================== 3. Bottom-Up Path ===================
        # 从低层细节特征(P3)向高层传递信息，同时融合文本特征
        # 路径: P3 -> P4 -> P5
        outs = [inner_outs[0]]  # 初始化为P3的Top-Down输出 [B, out_C1, H1, W1]
        
        for idx in range(len(self.in_channels) - 1):  # idx: 0->1, 1->2
            # 获取低层特征和高层特征
            feat_low = outs[-1]              # 来自上一次Bottom-Up的输出
            feat_high = inner_outs[idx + 1]  # 来自Top-Down的对应层输出
            
            # 下采样低层特征以匹配高层特征的空间分辨率
            # 维度: [B, C_low, H_low, W_low] -> [B, C_low, H_high, W_high]
            downsample_feat = self.downsample_layers[idx](feat_low)
            
            # 通过Bottom-Up层进行特征融合，同时融合文本特征
            # 维度: [B, C_down+C_high, H_high, W_high] + [B, num_classes, guide_channels]
            #    -> [B, out_channels[idx+1], H_high, W_high]
            out = self.bottom_up_layers[idx](torch.cat([downsample_feat, feat_high], 1), txt_feats)
            outs.append(out)

        # =================== 4. Output Layers ===================
        # 通过输出层生成最终的多尺度特征图
        # 维度保持不变，主要是通道数的最后调整
        results = []
        for idx in range(len(self.in_channels)):
            results.append(self.out_layers[idx](outs[idx]))

        return tuple(results)


@MODELS.register_module()
class YOLOWorldDualPAFPN(YOLOWorldPAFPN):
    """
    YOLO-World双路径增强PAFPN网络 (Dual Path Aggregation Feature Pyramid Network)
    
    相比基础YOLOWorldPAFPN，增加了文本增强器(Text Enhancer)模块，
    实现更深度的图像-文本特征交互。
    
    核心改进:
    1. 增加ImagePoolingAttentionModule作为文本增强器
    2. 在Top-Down和Bottom-Up之间插入文本特征增强步骤
    3. 通过池化注意力机制提升文本特征的表达能力
    
    Args:
        in_channels (List[int]): 输入特征图通道数列表 [C1, C2, C3]
        out_channels (Union[List[int], int]): 输出特征图通道数列表 [out_C1, out_C2, out_C3]
        guide_channels (int): 文本特征通道数，用于Cross-Attention
        embed_channels (List[int]): 注意力嵌入维度列表 [embed1, embed2, embed3]
        num_heads (List[int]): 多头注意力头数列表 [heads1, heads2, heads3]
        deepen_factor (float): 网络深度缩放因子
        widen_factor (float): 网络宽度缩放因子  
        num_csp_blocks (int): CSP块数量
        freeze_all (bool): 是否冻结所有参数
        text_enhancder (ConfigType): 文本增强器配置
            - type: 'ImagePoolingAttentionModule' 
            - embed_channels: 增强器的嵌入维度
            - num_heads: 增强器的注意力头数
            - pool_size: 池化窗口大小
        block_cfg (ConfigType): CSP块配置
        norm_cfg (ConfigType): 归一化配置
        act_cfg (ConfigType): 激活函数配置
        init_cfg (OptMultiConfig): 初始化配置
        
    网络流程:
        1. Reduce layers: 统一输入特征通道数
        2. Top-Down path: P5->P4->P3 + 文本融合
        3. Text Enhancement: 通过ImagePoolingAttention增强文本特征
        4. Bottom-Up path: P3->P4->P5 + 增强后的文本融合
        5. Output layers: 生成最终多尺度特征
    """
    def __init__(self,
                 in_channels: List[int],              # 例如: [256, 512, 512] for YOLOv8-L
                 out_channels: Union[List[int], int], # 例如: [256, 512, 512]
                 guide_channels: int,                 # 例如: 512 (CLIP文本特征维度)
                 embed_channels: List[int],           # 例如: [128, 256, 256]
                 num_heads: List[int],                # 例如: [4, 8, 8]
                 deepen_factor: float = 1.0,          # 深度缩放因子
                 widen_factor: float = 1.0,           # 宽度缩放因子
                 num_csp_blocks: int = 3,             # CSP块数量
                 freeze_all: bool = False,            # 是否冻结参数
                 text_enhancder: ConfigType = dict(   # 文本增强器配置
                     type='ImagePoolingAttentionModule',
                     embed_channels=256,              # 增强器嵌入维度
                     num_heads=8,                     # 增强器注意力头数
                     pool_size=3),                    # 池化窗口大小
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),
                 norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None) -> None:
        # 调用父类初始化，构建基础PAFPN结构
        super().__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         guide_channels=guide_channels,
                         embed_channels=embed_channels,
                         num_heads=num_heads,
                         deepen_factor=deepen_factor,
                         widen_factor=widen_factor,
                         num_csp_blocks=num_csp_blocks,
                         freeze_all=freeze_all,
                         block_cfg=block_cfg,
                         norm_cfg=norm_cfg,
                         act_cfg=act_cfg,
                         init_cfg=init_cfg)

        # =================== 构建文本增强器 ===================
        # 更新文本增强器配置，设置与当前网络匹配的参数
        text_enhancder.update(
            dict(
                # 图像特征通道数列表，对应P3,P4,P5的输出通道数（考虑宽度因子）
                image_channels=[int(x * widen_factor) for x in out_channels],
                
                # 文本特征通道数，与guide_channels保持一致
                text_channels=guide_channels,
                
                # 特征图数量，对应P3,P4,P5三个尺度
                num_feats=len(out_channels),
            ))
        
        # 打印配置信息用于调试（生产环境可能需要移除）
        print("Text Enhancer Config:", text_enhancder)
        
        # 构建文本增强器模块
        # ImagePoolingAttentionModule通过池化注意力机制增强文本特征
        # 输入: txt_feats [B, num_classes, guide_channels], img_feats [3个尺度]
        # 输出: 增强后的txt_feats [B, num_classes, guide_channels]
        self.text_enhancer = MODELS.build(text_enhancder)

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor) -> tuple:
        """
        YOLO-World双路径PAFPN前向传播
        
        相比基础PAFPN，在Top-Down和Bottom-Up之间增加了文本增强步骤，
        通过ImagePoolingAttention提升文本特征的表达能力。
        
        Args:
            img_feats (List[Tensor]): 多尺度图像特征列表
                - img_feats[0]: P3特征 [B, C1, H1, W1] (高分辨率, 低语义)
                - img_feats[1]: P4特征 [B, C2, H2, W2] (中分辨率, 中语义)
                - img_feats[2]: P5特征 [B, C3, H3, W3] (低分辨率, 高语义)
            txt_feats (Tensor): 文本特征 [B, num_classes, guide_channels]
                注意：DualPAFPN中txt_feats是必需的（非可选）
                
        Returns:
            tuple: 3个尺度的融合后特征图
                - [B, out_C1, H1, W1]: P3输出特征
                - [B, out_C2, H2, W2]: P4输出特征
                - [B, out_C3, H3, W3]: P5输出特征
                
        网络流程:
            1. Reduce layers: 统一输入特征通道数
            2. Top-Down path: P5->P4->P3 + 原始文本特征融合
            3. Text Enhancement: 基于Top-Down结果增强文本特征
            4. Bottom-Up path: P3->P4->P5 + 增强后文本特征融合
            5. Output layers: 生成最终多尺度特征
        """
        assert len(img_feats) == len(self.in_channels), \
            f"输入特征数量({len(img_feats)})与配置的输入通道数量({len(self.in_channels)})不匹配"
        
        # =================== 1. Reduce Layers ===================
        # 将不同backbone层的特征图统一到相同的通道数，便于后续融合
        # 维度: [B, in_channels[i], Hi, Wi] -> [B, out_channels[i], Hi, Wi]
        reduce_outs = []
        for idx in range(len(self.in_channels)):
            reduce_outs.append(self.reduce_layers[idx](img_feats[idx]))

        # =================== 2. Top-Down Path ===================
        # 从高层语义特征(P5)向低层传递信息，同时融合原始文本特征
        # 路径: P5 -> P4 -> P3
        inner_outs = [reduce_outs[-1]]  # 初始化为P5特征 [B, out_C3, H3, W3]
        
        for idx in range(len(self.in_channels) - 1, 0, -1):  # idx: 2->1, 1->0
            # 获取高层特征和当前层特征
            feat_high = inner_outs[0]           # 来自上一次Top-Down的输出
            feat_low = reduce_outs[idx - 1]     # 当前层的Reduce输出
            
            # 上采样高层特征以匹配低层特征的空间分辨率
            # 维度: [B, C_high, H_high, W_high] -> [B, C_high, H_low, W_low]
            upsample_feat = self.upsample_layers[len(self.in_channels) - 1 - idx](feat_high)
            
            # 拼接上采样特征和当前层特征
            if self.upsample_feats_cat_first:
                # 上采样特征在前: [upsample, current]
                top_down_layer_inputs = torch.cat([upsample_feat, feat_low], 1)
            else:
                # 当前层特征在前: [current, upsample]
                top_down_layer_inputs = torch.cat([feat_low, upsample_feat], 1)
            
            # 通过Top-Down层进行特征融合，使用原始文本特征
            # 维度: [B, C_concat, H_low, W_low] + [B, num_classes, guide_channels]
            #    -> [B, out_channels[idx-1], H_low, W_low]
            inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
                top_down_layer_inputs, txt_feats)
            inner_outs.insert(0, inner_out)  # 插入到列表开头

        # =================== 3. Text Enhancement ===================
        # 关键创新点：基于Top-Down结果增强文本特征
        # ImagePoolingAttentionModule利用图像特征信息增强文本表示
        # 输入: 原始文本特征 [B, num_classes, guide_channels] + Top-Down结果 [3个尺度]
        # 输出: 增强后的文本特征 [B, num_classes, guide_channels]
        txt_feats = self.text_enhancer(txt_feats, inner_outs)
        
        # =================== 4. Bottom-Up Path ===================
        # 从低层细节特征(P3)向高层传递信息，使用增强后的文本特征
        # 路径: P3 -> P4 -> P5
        outs = [inner_outs[0]]  # 初始化为P3的Top-Down输出 [B, out_C1, H1, W1]
        
        for idx in range(len(self.in_channels) - 1):  # idx: 0->1, 1->2
            # 获取低层特征和高层特征
            feat_low = outs[-1]              # 来自上一次Bottom-Up的输出
            feat_high = inner_outs[idx + 1]  # 来自Top-Down的对应层输出
            
            # 下采样低层特征以匹配高层特征的空间分辨率
            # 维度: [B, C_low, H_low, W_low] -> [B, C_low, H_high, W_high]
            downsample_feat = self.downsample_layers[idx](feat_low)
            
            # 通过Bottom-Up层进行特征融合，使用增强后的文本特征
            # 维度: [B, C_down+C_high, H_high, W_high] + [B, num_classes, guide_channels]
            #    -> [B, out_channels[idx+1], H_high, W_high]
            out = self.bottom_up_layers[idx](torch.cat([downsample_feat, feat_high], 1), txt_feats)
            outs.append(out)

        # =================== 5. Output Layers ===================
        # 通过输出层生成最终的多尺度特征图
        # 维度保持不变，主要是通道数的最后调整
        results = []
        for idx in range(len(self.in_channels)):
            results.append(self.out_layers[idx](outs[idx]))

        return tuple(results)


@MODELS.register_module()
class YOLOWorldICMFPAFPN(YOLOWorldPAFPN):
    """
    YOLO-World ICMF 增强 PAFPN 网络

    使用迭代跨模态融合 (ICMF) 替代 ImagePoolingAttentionModule，
    通过多次迭代的双向注意力加深图像-文本特征交互。

    核心改进:
    1. 使用 IterativeCrossModalFusion 进行多次迭代融合
    2. 参数共享设计，控制模型增量
    3. 可选的医学严重程度先验约束

    Args:
        in_channels (List[int]): 输入特征图通道数列表
        out_channels (Union[List[int], int]): 输出特征图通道数列表
        guide_channels (int): 文本特征通道数
        embed_channels (List[int]): 注意力嵌入维度列表
        num_heads (List[int]): 多头注意力头数列表
        icmf_cfg (ConfigType): ICMF 模块配置
            - type: 'IterativeCrossModalFusion' 或 'ICMFWithSeverity'
            - num_iters: 迭代次数 (默认 3)
            - sample_size: 图像特征采样大小 (默认 7)
            - embed_dim: 融合嵌入维度 (默认 256)
        其他参数同 YOLOWorldPAFPN
    """

    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 guide_channels: int,
                 embed_channels: List[int],
                 num_heads: List[int],
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 num_csp_blocks: int = 3,
                 freeze_all: bool = False,
                 icmf_cfg: ConfigType = dict(
                     type='IterativeCrossModalFusion',
                     num_iters=3,
                     sample_size=7,
                     embed_dim=256,
                     num_heads=8,
                     dropout=0.0,
                     use_layer_scale=True,
                     init_scale=0.1),
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),
                 norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None) -> None:

        super().__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         guide_channels=guide_channels,
                         embed_channels=embed_channels,
                         num_heads=num_heads,
                         deepen_factor=deepen_factor,
                         widen_factor=widen_factor,
                         num_csp_blocks=num_csp_blocks,
                         freeze_all=freeze_all,
                         block_cfg=block_cfg,
                         norm_cfg=norm_cfg,
                         act_cfg=act_cfg,
                         init_cfg=init_cfg)

        # =================== 构建 ICMF 模块 ===================
        # 更新 ICMF 配置，设置与当前网络匹配的参数
        icmf_cfg = copy.deepcopy(icmf_cfg)
        icmf_cfg.update(
            dict(
                # 图像特征通道数 (取最大值，因为 ICMF 会统一处理多尺度)
                img_channels=int(max(out_channels) * widen_factor),
                # 文本特征通道数
                txt_channels=guide_channels,
            ))

        print("ICMF Config:", icmf_cfg)

        # 构建 ICMF 模块
        self.icmf = MODELS.build(icmf_cfg)

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor) -> tuple:
        """
        YOLO-World ICMF PAFPN 前向传播

        使用迭代跨模态融合增强文本特征，实现更深度的图像-文本交互。

        Args:
            img_feats (List[Tensor]): 多尺度图像特征列表
            txt_feats (Tensor): 文本特征 [B, num_classes, guide_channels]

        Returns:
            tuple: 3个尺度的融合后特征图
        """
        assert len(img_feats) == len(self.in_channels)

        # =================== 1. Reduce Layers ===================
        reduce_outs = []
        for idx in range(len(self.in_channels)):
            reduce_outs.append(self.reduce_layers[idx](img_feats[idx]))

        # =================== 2. Top-Down Path ===================
        inner_outs = [reduce_outs[-1]]

        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = reduce_outs[idx - 1]

            upsample_feat = self.upsample_layers[len(self.in_channels) - 1 - idx](feat_high)

            if self.upsample_feats_cat_first:
                top_down_layer_inputs = torch.cat([upsample_feat, feat_low], 1)
            else:
                top_down_layer_inputs = torch.cat([feat_low, upsample_feat], 1)

            inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
                top_down_layer_inputs, txt_feats)
            inner_outs.insert(0, inner_out)

        # =================== 3. ICMF 迭代融合 ===================
        # 关键改进：使用 ICMF 进行多次迭代的双向融合
        # 输入: 多尺度图像特征 + 原始文本特征
        # 输出: 增强后的文本特征 (经过多次迭代调整)
        txt_feats = self.icmf(inner_outs, txt_feats)

        # =================== 4. Bottom-Up Path ===================
        outs = [inner_outs[0]]

        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]

            downsample_feat = self.downsample_layers[idx](feat_low)

            out = self.bottom_up_layers[idx](
                torch.cat([downsample_feat, feat_high], 1), txt_feats)
            outs.append(out)

        # =================== 5. Output Layers ===================
        results = []
        for idx in range(len(self.in_channels)):
            results.append(self.out_layers[idx](outs[idx]))

        return tuple(results)
