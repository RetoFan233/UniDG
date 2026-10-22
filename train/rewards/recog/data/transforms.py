"""数据增强Pipeline"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


def get_train_transforms(image_size=(512, 512), augmentation_config=None):
    """获取训练数据增强
    
    Args:
        image_size: 目标图像尺寸 (height, width)
        augmentation_config: 增强配置字典
        
    Returns:
        albumentations.Compose对象
    """
    # 默认配置
    if augmentation_config is None:
        augmentation_config = {
            'random_crop': True,
            'horizontal_flip': 0.5,
            'vertical_flip': 0.3,
            'rotation': 15,
            'brightness': 0.2,
            'contrast': 0.2,
        }
    
    transforms = []
    
    # Resize
    if augmentation_config.get('random_crop', True):
        # 随机裁剪并resize
        transforms.append(
            A.RandomResizedCrop(
                size=(image_size[0], image_size[1]),
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                p=1.0
            )
        )
    else:
        # 直接resize
        transforms.append(
            A.Resize(
                height=image_size[0],
                width=image_size[1],
                interpolation=cv2.INTER_LINEAR,
                p=1.0
            )
        )
    
    # 翻转
    if augmentation_config.get('horizontal_flip', 0) > 0:
        transforms.append(
            A.HorizontalFlip(p=augmentation_config['horizontal_flip'])
        )
    
    if augmentation_config.get('vertical_flip', 0) > 0:
        transforms.append(
            A.VerticalFlip(p=augmentation_config['vertical_flip'])
        )
    
    # 旋转
    if augmentation_config.get('rotation', 0) > 0:
        transforms.append(
            A.Rotate(
                limit=augmentation_config['rotation'],
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            )
        )
    
    # 颜色增强(仅应用于图像,不影响mask)
    color_transforms = []
    
    if augmentation_config.get('brightness', 0) > 0 or augmentation_config.get('contrast', 0) > 0:
        color_transforms.append(
            A.ColorJitter(
                brightness=augmentation_config.get('brightness', 0),
                contrast=augmentation_config.get('contrast', 0),
                saturation=0.1,
                hue=0.05,
                p=0.5
            )
        )
    
    # 其他颜色增强
    color_transforms.extend([
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.RandomGamma(gamma_limit=(90, 110), p=0.2),
    ])
    
    # 仅对图像应用颜色增强
    if color_transforms:
        transforms.append(
            A.OneOf(color_transforms, p=0.5)
        )
    
    # 其他几何变换
    transforms.extend([
        A.Affine(  # 替代 ShiftScaleRotate (新版推荐)
            scale=(0.95, 1.05),
            translate_percent={'x': (-0.05, 0.05), 'y': (-0.05, 0.05)},
            rotate=(-5, 5),
            shear=(-2, 2),
            mode=cv2.BORDER_CONSTANT,
            p=0.3
        ),
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.1
        ),
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.3,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.1
        ),
    ])
    
    # Normalize (ImageNet统计值)
    transforms.append(
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        )
    )
    
    # 转换为Tensor
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_val_transforms(image_size=(512, 512), augmentation_config=None):
    """获取验证数据增强
    
    Args:
        image_size: 目标图像尺寸 (height, width)
        augmentation_config: 增强配置字典
        
    Returns:
        albumentations.Compose对象
    """
    transforms = []
    
    # Resize
    if augmentation_config and augmentation_config.get('center_crop', False):
        # 中心裁剪
        transforms.append(
            A.CenterCrop(
                height=image_size[0],
                width=image_size[1],
                p=1.0
            )
        )
    else:
        # 直接resize
        transforms.append(
            A.Resize(
                height=image_size[0],
                width=image_size[1],
                interpolation=cv2.INTER_LINEAR,
                p=1.0
            )
        )
    
    # Normalize
    transforms.append(
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        )
    )
    
    # 转换为Tensor
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_test_transforms(image_size=(512, 512)):
    """获取测试数据增强(与验证相同)
    
    Args:
        image_size: 目标图像尺寸 (height, width)
        
    Returns:
        albumentations.Compose对象
    """
    return get_val_transforms(image_size)
