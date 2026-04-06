# BiomedCLIP V2 configuration
# YOLO-World model with BiomedCLIP V2 backbone

# Model
model = dict(
    type='YOLOWorldDetector',
    detector='YOLOX',
    backbone='BiomedCLIP',
    neck='FPN',
    head='YOLOXHead'
)