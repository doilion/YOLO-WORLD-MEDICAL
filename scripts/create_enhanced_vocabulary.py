#!/usr/bin/env python3
"""
创建增强医学词汇表的脚本
"""
import sys
import os
sys.path.append('/root/code/YOLO-World')

from yolo_world.datasets.medical_vocabulary import create_enhanced_medical_vocabulary

# 25类医学细胞类别
medical_classes = [
    "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
    "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
    "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
    "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
    "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
    "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
    "Urine-HGUC", "respiratory tract-Small cell carcinoma", "respiratory tract-Squamous cell cinoma",
    "respiratory tract-adenocarcinoma", "respiratory tract-Suspicious for Malignancy"
]

if __name__ == "__main__":
    print("Creating enhanced medical vocabulary...")
    create_enhanced_medical_vocabulary(
        class_names=medical_classes,
        output_dir="/root/code/YOLO-World/data/enhanced_texts/"
    )
    print("Enhanced medical vocabulary created successfully!")