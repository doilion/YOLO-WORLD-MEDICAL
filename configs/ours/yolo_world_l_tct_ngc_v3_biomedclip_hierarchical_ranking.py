# ========== 基础配置 ==========
"""
TCT_NGC V3 数据集 Base 训练配置 (BiomedCLIP + 层次化医学文本编码 + 排序损失)
- 继承自: yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py
- 新增: 医学语义排序损失 (MedicalRankingLoss)
- 目标: 通过 TBS 分级等医学知识约束特征空间，提升零样本泛化
"""
_base_ = './yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py'

# ========== 类别名称 (与严重程度配置对应) ==========
# 注意: 顺序必须与 train_base_v2.json 中的 category_id 一致
base_classes = [
    # 宫颈细胞 (8类)
    "normal",
    "ascus",
    "asch",
    "lsil",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "dysbacteriosis_herpes_act",
    "ec",
    # 浆膜腔积液 (3类)
    "Serous effusion-Negative samples",
    "Serous effusion-Diseased cells",
    "Serous effusion-Breast cancer",
    # 甲状腺 (3类)
    "Thyroid gland-Papillary cancer",
    "Thyroid gland-Negative samples",
    "Thyroid gland-Suspicious for Malignancy",
    # 尿液 (3类)
    "Urine-Negative",
    "Urine-SHGUC",
    "Urine-AUC",
    # 呼吸道 (3类)
    "respiratory tract-Negative samples",
    "respiratory tract-Diseased cells",
    "respiratory tract-adenocarcinoma",
]

# ========== 模型配置 (使用新的 RankingHead) ==========
model = dict(
    bbox_head=dict(
        type='YOLOWorldRankingHead',  # 使用带排序损失的 Head
        ranking_loss=dict(
            type='MedicalRankingLoss',
            severity_path='data/severity/tct_ngc_v3_severity.json',
            base_margin=0.1,      # 基础间隔
            margin_scale=0.05,    # 每级严重程度差异增加的间隔
            loss_weight=0.1,      # 排序损失权重 (相对于检测损失)
            max_triplets=-1,      # -1 表示不限制三元组数量
        ),
        class_names=base_classes,
    )
)

# ========== 工作目录 ==========
work_dir = 'work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking'
