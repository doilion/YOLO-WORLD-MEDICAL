# Copyright (c) Medical Cell Detection Enhancement
import random
import numpy as np
import cv2
from typing import Dict, List, Tuple
from mmyolo.registry import TRANSFORMS
from mmcv.transforms import BaseTransform


@TRANSFORMS.register_module()
class MedicalCellStainAugmentation(BaseTransform):
    """医学细胞染色增强
    
    模拟不同染色条件下的细胞外观变化，包括：
    1. H&E染色强度调整
    2. 色调偏移模拟不同批次染色
    3. 饱和度调整模拟染色深浅
    4. 亮度调整模拟显微镜光照条件
    """
    
    def __init__(self,
                 hue_shift_limit: Tuple[int, int] = (-10, 10),
                 sat_shift_limit: Tuple[float, float] = (0.7, 1.3),
                 val_shift_limit: Tuple[float, float] = (0.8, 1.2),
                 stain_intensity_limit: Tuple[float, float] = (0.6, 1.4),
                 prob: float = 0.5):
        """初始化医学细胞染色增强
        
        Args:
            hue_shift_limit: 色调偏移范围
            sat_shift_limit: 饱和度调整范围
            val_shift_limit: 亮度调整范围
            stain_intensity_limit: 染色强度调整范围
            prob: 应用概率
        """
        super().__init__()
        self.hue_shift_limit = hue_shift_limit
        self.sat_shift_limit = sat_shift_limit
        self.val_shift_limit = val_shift_limit
        self.stain_intensity_limit = stain_intensity_limit
        self.prob = prob
    
    def transform(self, results: Dict) -> Dict:
        """应用染色增强变换"""
        if random.random() > self.prob:
            return results
        
        img = results['img']
        if img is None:
            return results
        
        # 转换到HSV色彩空间
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # 色调偏移（模拟不同批次染色）
        hue_shift = random.uniform(*self.hue_shift_limit)
        h = cv2.add(h, np.uint8(hue_shift))
        
        # 饱和度调整（模拟染色深浅）
        sat_factor = random.uniform(*self.sat_shift_limit)
        s = cv2.multiply(s, sat_factor)
        s = np.clip(s, 0, 255).astype(np.uint8)
        
        # 亮度调整（模拟显微镜光照）
        val_factor = random.uniform(*self.val_shift_limit)
        v = cv2.multiply(v, val_factor)
        v = np.clip(v, 0, 255).astype(np.uint8)
        
        # 合并并转换回BGR
        hsv_modified = cv2.merge([h, s, v])
        img_modified = cv2.cvtColor(hsv_modified, cv2.COLOR_HSV2BGR)
        
        # 染色强度整体调整
        stain_factor = random.uniform(*self.stain_intensity_limit)
        img_modified = cv2.multiply(img_modified, stain_factor)
        img_modified = np.clip(img_modified, 0, 255).astype(np.uint8)
        
        results['img'] = img_modified
        return results


@TRANSFORMS.register_module()
class MedicalCellMorphologyAugmentation(BaseTransform):
    """医学细胞形态学增强
    
    模拟细胞形态的自然变化，包括：
    1. 轻微的弹性变形
    2. 细胞核/细胞质比例调整
    3. 细胞边界模糊化
    """
    
    def __init__(self,
                 elastic_alpha: float = 1.0,
                 elastic_sigma: float = 0.05,
                 blur_kernel_size: Tuple[int, int] = (1, 3),
                 prob: float = 0.3):
        """初始化细胞形态学增强
        
        Args:
            elastic_alpha: 弹性变形强度
            elastic_sigma: 弹性变形平滑度
            blur_kernel_size: 模糊核大小范围
            prob: 应用概率
        """
        super().__init__()
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.blur_kernel_size = blur_kernel_size
        self.prob = prob
    
    def transform(self, results: Dict) -> Dict:
        """应用形态学增强变换"""
        if random.random() > self.prob:
            return results
        
        img = results['img']
        if img is None:
            return results
        
        # 轻微的高斯模糊（模拟细胞边界模糊）
        kernel_size = random.choice(range(*self.blur_kernel_size, 2))
        if kernel_size > 1:
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        
        results['img'] = img
        return results


@TRANSFORMS.register_module()
class MedicalCellDensityAugmentation(BaseTransform):
    """医学细胞密度增强
    
    模拟不同细胞密度的样本，通过调整对比度和噪声来模拟：
    1. 细胞密集区域的重叠效应
    2. 细胞稀疏区域的背景变化
    """
    
    def __init__(self,
                 contrast_limit: Tuple[float, float] = (0.8, 1.2),
                 noise_std: float = 5.0,
                 prob: float = 0.4):
        """初始化细胞密度增强
        
        Args:
            contrast_limit: 对比度调整范围
            noise_std: 噪声标准差
            prob: 应用概率
        """
        super().__init__()
        self.contrast_limit = contrast_limit
        self.noise_std = noise_std
        self.prob = prob
    
    def transform(self, results: Dict) -> Dict:
        """应用密度增强变换"""
        if random.random() > self.prob:
            return results
        
        img = results['img']
        if img is None:
            return results
        
        # 对比度调整
        contrast = random.uniform(*self.contrast_limit)
        img = cv2.convertScaleAbs(img, alpha=contrast, beta=0)
        
        # 添加轻微噪声
        noise = np.random.normal(0, self.noise_std, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        results['img'] = img
        return results


@TRANSFORMS.register_module()
class MedicalClassSpecificAugmentation(BaseTransform):
    """医学类别特定增强
    
    根据不同的医学细胞类型应用特定的增强策略：
    1. 恶性细胞：增强对比度和边缘锐化
    2. 正常细胞：轻微模糊和亮度调整
    3. 炎症细胞：颜色饱和度调整
    """
    
    def __init__(self,
                 malignant_classes: List[str] = None,
                 normal_classes: List[str] = None,
                 inflammatory_classes: List[str] = None,
                 prob: float = 0.6):
        """初始化类别特定增强
        
        Args:
            malignant_classes: 恶性细胞类别列表
            normal_classes: 正常细胞类别列表
            inflammatory_classes: 炎症细胞类别列表
            prob: 应用概率
        """
        super().__init__()
        self.malignant_classes = malignant_classes or [
            'hsil_scc_omn', 'agc_adenocarcinoma_em', 'Thyroid gland-Malignant tumour',
            'Thyroid gland-Papillary cancer', 'Serous effusion-Ovarian cancer',
            'Serous effusion-Breast cancer', 'respiratory tract-Small cell carcinoma',
            'respiratory tract-Squamous cell cinoma', 'respiratory tract-adenocarcinoma'
        ]
        self.normal_classes = normal_classes or [
            'normal', 'Urine-NILM', 'Thyroid gland-Negative samples',
            'Serous effusion-Negative samples', 'respiratory tract-Negative samples'
        ]
        self.inflammatory_classes = inflammatory_classes or [
            'ascus', 'asch', 'dysbacteriosis_herpes_act', 'vaginalis', 'monilia'
        ]
        self.prob = prob
    
    def transform(self, results: Dict) -> Dict:
        """应用类别特定增强变换"""
        if random.random() > self.prob:
            return results
        
        img = results['img']
        if img is None:
            return results
        
        # 获取当前样本的类别信息
        class_names = results.get('class_names', [])
        if not class_names:
            return results
        
        # 判断主要类别类型
        is_malignant = any(cls in self.malignant_classes for cls in class_names)
        is_normal = any(cls in self.normal_classes for cls in class_names)
        is_inflammatory = any(cls in self.inflammatory_classes for cls in class_names)
        
        if is_malignant:
            # 恶性细胞：增强对比度和锐化
            img = cv2.convertScaleAbs(img, alpha=1.1, beta=10)
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            img = cv2.filter2D(img, -1, kernel)
            
        elif is_normal:
            # 正常细胞：轻微模糊和亮度调整
            img = cv2.GaussianBlur(img, (3, 3), 0)
            img = cv2.convertScaleAbs(img, alpha=0.95, beta=5)
            
        elif is_inflammatory:
            # 炎症细胞：颜色饱和度调整
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.15)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        results['img'] = img
        return results


@TRANSFORMS.register_module()
class MedicalMultiScaleAugmentation(BaseTransform):
    """医学多尺度增强
    
    模拟不同显微镜放大倍数下的细胞外观：
    1. 高倍镜：细节清晰，噪声较少
    2. 中倍镜：适中的细节和噪声
    3. 低倍镜：细节模糊，整体形态为主
    """
    
    def __init__(self,
                 scale_factors: List[float] = None,
                 detail_levels: List[str] = None,
                 prob: float = 0.3):
        """初始化多尺度增强
        
        Args:
            scale_factors: 缩放因子列表
            detail_levels: 细节级别列表
            prob: 应用概率
        """
        super().__init__()
        if scale_factors is None:
            scale_factors = [0.5, 1.0, 1.5, 2.0]
        if detail_levels is None:
            detail_levels = ['low', 'medium', 'high']
        self.scale_factors = scale_factors
        self.detail_levels = detail_levels
        self.prob = prob
    
    def transform(self, results: Dict) -> Dict:
        """应用多尺度增强变换"""
        if random.random() > self.prob:
            return results
        
        img = results['img']
        if img is None:
            return results
        
        # 随机选择细节级别
        detail_level = random.choice(self.detail_levels)
        
        if detail_level == 'low':
            # 低倍镜：模糊处理
            img = cv2.GaussianBlur(img, (5, 5), 1.0)
        elif detail_level == 'high':
            # 高倍镜：锐化处理
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            img = cv2.filter2D(img, -1, kernel)
        
        results['img'] = img
        return results


@TRANSFORMS.register_module()
class MedicalRobustnessAugmentation(BaseTransform):
    """医学鲁棒性增强
    
    提高模型对医学图像常见问题的鲁棒性：
    1. 对焦问题模拟
    2. 光照不均匀
    3. 色彩偏移
    4. 图像压缩伪影
    """
    
    def __init__(self,
                 focus_blur_prob: float = 0.2,
                 illumination_prob: float = 0.3,
                 color_shift_prob: float = 0.2,
                 compression_prob: float = 0.1):
        """初始化鲁棒性增强
        
        Args:
            focus_blur_prob: 对焦模糊概率
            illumination_prob: 光照不均匀概率
            color_shift_prob: 颜色偏移概率
            compression_prob: 压缩伪影概率
        """
        super().__init__()
        self.focus_blur_prob = focus_blur_prob
        self.illumination_prob = illumination_prob
        self.color_shift_prob = color_shift_prob
        self.compression_prob = compression_prob
    
    def transform(self, results: Dict) -> Dict:
        """应用鲁棒性增强变换"""
        img = results['img']
        if img is None:
            return results
        
        # 对焦模糊
        if random.random() < self.focus_blur_prob:
            kernel_size = random.choice([3, 5, 7])
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        
        # 光照不均匀
        if random.random() < self.illumination_prob:
            h, w = img.shape[:2]
            # 创建径向渐变
            center = (w // 2, h // 2)
            Y, X = np.ogrid[:h, :w]
            dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
            max_dist = np.max(dist_from_center)
            vignette = 1.0 - (dist_from_center / max_dist) * 0.3
            vignette = np.clip(vignette, 0.5, 1.0)
            
            for i in range(3):
                img[:, :, i] = img[:, :, i] * vignette
        
        # 颜色偏移
        if random.random() < self.color_shift_prob:
            # 随机调整各颜色通道
            b_shift = random.uniform(-20, 20)
            g_shift = random.uniform(-20, 20)
            r_shift = random.uniform(-20, 20)
            
            img = img.astype(np.float32)
            img[:, :, 0] += b_shift
            img[:, :, 1] += g_shift
            img[:, :, 2] += r_shift
            img = np.clip(img, 0, 255).astype(np.uint8)
        
        # 模拟JPEG压缩伪影
        if random.random() < self.compression_prob:
            quality = random.randint(70, 95)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, encimg = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(encimg, 1)
        
        results['img'] = img
        return results