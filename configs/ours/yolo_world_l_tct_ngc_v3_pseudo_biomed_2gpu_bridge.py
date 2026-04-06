# 2-GPU Bridge Config for BiomedCLIP
_base_ = './yolo_world_l_tct_ngc_v3_pseudo_biomed.py'

# 2-GPU training settings
model = dict(
    type='YOLOX',
    backbone=dict(
        type='ResNet', 
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3)),
    neck=dict(
        type='YOLOXPAFPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256),
    bbox_head=dict(
        type='YOLOXHead', 
        num_classes=20,
        in_channels=256))
