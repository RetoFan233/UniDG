"""模型工厂 - 用于创建不同的分割模型"""

import logging
import torch.nn as nn
from typing import Dict, Any

from .segmentation_model import UNet, DeepLabV3Plus, SegFormerModel

logger = logging.getLogger(__name__)


def create_model(
    model_name: str,
    num_classes: int,
    backbone: str = 'resnet50',
    pretrained: bool = True,
    **kwargs
) -> nn.Module:
    """创建分割模型
    
    Args:
        model_name: 模型名称 ("unet", "deeplabv3", "segformer")
        num_classes: 类别数
        backbone: backbone名称(仅对DeepLabV3有效)
        pretrained: 是否使用预训练权重
        **kwargs: 其他参数
        
    Returns:
        分割模型
    """
    model_name_lower = model_name.lower()
    
    logger.info(f"Creating model: {model_name} with num_classes={num_classes}")
    
    if model_name_lower == 'unet':
        # U-Net
        bilinear = kwargs.get('bilinear', False)
        model = UNet(
            n_channels=3,
            n_classes=num_classes,
            bilinear=bilinear
        )
        logger.info(f"Created U-Net (bilinear={bilinear})")
    
    elif model_name_lower in ['deeplabv3', 'deeplabv3plus', 'deeplab']:
        # DeepLabV3+
        model = DeepLabV3Plus(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained
        )
        logger.info(f"Created DeepLabV3+ (backbone={backbone}, pretrained={pretrained})")
    
    elif model_name_lower == 'segformer':
        # SegFormer
        # 默认使用 mit-b2 (24.7M参数), 可通过 segformer_model_name 参数指定其他版本
        # 可选: mit-b0 (3.7M), mit-b1 (13.7M), mit-b2 (24.7M), 
        #       mit-b3 (44.6M), mit-b4 (61.4M), mit-b5 (81.9M)
        segformer_model_name = kwargs.get('segformer_model_name', 'nvidia/mit-b2')
        model = SegFormerModel(
            num_classes=num_classes,
            model_name=segformer_model_name,
            pretrained=pretrained
        )
        logger.info(f"Created SegFormer (model={segformer_model_name}, pretrained={pretrained})")
    
    else:
        raise ValueError(f"Unknown model name: {model_name}. "
                         f"Supported models: 'unet', 'deeplabv3', 'segformer'")
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Model statistics:")
    logger.info(f"  Total parameters: {total_params / 1e6:.2f}M")
    logger.info(f"  Trainable parameters: {trainable_params / 1e6:.2f}M")
    
    return model


def get_model_config(model_name: str) -> Dict[str, Any]:
    """获取模型的推荐配置
    
    Args:
        model_name: 模型名称
        
    Returns:
        配置字典
    """
    configs = {
        'unet': {
            'input_size': (512, 512),
            'batch_size': 16,
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
        },
        'deeplabv3': {
            'input_size': (512, 512),
            'batch_size': 8,
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
        },
        'segformer': {
            'input_size': (512, 512),
            'batch_size': 8,
            'learning_rate': 6e-5,
            'weight_decay': 1e-2,
        }
    }
    
    model_name_lower = model_name.lower()
    
    if model_name_lower in configs:
        return configs[model_name_lower]
    else:
        # 默认配置
        return {
            'input_size': (512, 512),
            'batch_size': 8,
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
        }


def test_factory():
    """测试模型工厂"""
    import torch
    
    num_classes = 28  # 1 background + 27 defect classes
    batch_size = 2
    input_tensor = torch.randn(batch_size, 3, 512, 512)
    
    # 测试不同模型
    models_to_test = [
        ('unet', {}),
        ('deeplabv3', {'backbone': 'resnet50', 'pretrained': False}),
        ('deeplabv3', {'backbone': 'mobilenet_v3', 'pretrained': False}),
        ('segformer', {'segformer_model_name': 'nvidia/mit-b2', 'pretrained': False}),
    ]
    
    print("\n" + "="*60)
    print("Testing Model Factory")
    print("="*60)
    
    for model_name, kwargs in models_to_test:
        print("\n" + "="*60)
        print(f"Testing {model_name}")
        if 'backbone' in kwargs:
            print(f"  Backbone: {kwargs['backbone']}")
        if 'segformer_model_name' in kwargs:
            print(f"  Model: {kwargs['segformer_model_name']}")
        print("="*60)
        
        try:
            # 创建模型
            model = create_model(
                model_name=model_name,
                num_classes=num_classes,
                **kwargs
            )
            
            # 前向传播
            model.eval()
            with torch.no_grad():
                # SegFormer 使用较小输入测试
                if model_name == 'segformer':
                    test_input = torch.randn(batch_size, 3, 256, 256)
                else:
                    test_input = input_tensor
                output = model(test_input)
            
            print(f"✓ Model created and tested successfully")
            print(f"  Input shape: {test_input.shape}")
            print(f"  Output shape: {output['out'].shape}")
            
            # 获取推荐配置
            config = get_model_config(model_name)
            print(f"  Recommended config:")
            print(f"    - Input size: {config['input_size']}")
            print(f"    - Batch size: {config['batch_size']}")
            print(f"    - Learning rate: {config['learning_rate']}")
        
        except ImportError as e:
            print(f"⚠ Test skipped: {e}")
        except Exception as e:
            print(f"✗ Test failed: {e}")
    
    print("\n" + "="*60)
    print("Model Factory Test Summary")
    print("="*60)
    print("All available models tested!")
    print("="*60 + "\n")


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    test_factory()
