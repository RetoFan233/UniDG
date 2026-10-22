"""损失函数"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """Dice Loss
    
    适用于语义分割的Dice损失
    """
    
    def __init__(self, smooth=1.0, ignore_index=-100):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算Dice Loss
        
        Args:
            pred: 预测logits (B, C, H, W)
            target: 目标标签 (B, H, W)
            
        Returns:
            loss值
        """
        # 获取类别数
        num_classes = pred.size(1)
        
        # Softmax
        pred = F.softmax(pred, dim=1)
        
        # One-hot编码target
        target_one_hot = F.one_hot(target, num_classes=num_classes)  # (B, H, W, C)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)
        
        # 展平
        pred_flat = pred.contiguous().view(-1)
        target_flat = target_one_hot.contiguous().view(-1)
        
        # 计算Dice系数
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Dice Loss = 1 - Dice
        return 1.0 - dice


class FocalLoss(nn.Module):
    """Focal Loss
    
    用于处理类别不平衡问题
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=-100):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算Focal Loss
        
        Args:
            pred: 预测logits (B, C, H, W)
            target: 目标标签 (B, H, W)
            
        Returns:
            loss值
        """
        # 计算交叉熵
        ce_loss = F.cross_entropy(pred, target, reduction='none', ignore_index=self.ignore_index)
        
        # 计算pt
        p = torch.exp(-ce_loss)
        
        # Focal Loss
        focal_loss = self.alpha * (1 - p) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class SegmentationLoss(nn.Module):
    """组合损失函数
    
    结合交叉熵和Dice损失
    """
    
    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        use_focal: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        """初始化组合损失
        
        Args:
            ce_weight: 交叉熵损失权重
            dice_weight: Dice损失权重
            class_weights: 类别权重(用于CE)
            ignore_index: 忽略的标签索引
            use_focal: 是否使用Focal Loss替代CE
            focal_alpha: Focal Loss的alpha参数
            focal_gamma: Focal Loss的gamma参数
        """
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.use_focal = use_focal
        
        # 交叉熵损失
        if use_focal:
            self.ce_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, ignore_index=ignore_index)
        else:
            self.ce_loss = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        
        # Dice损失
        self.dice_loss = DiceLoss(ignore_index=ignore_index)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False
    ):
        """计算组合损失
        
        Args:
            pred: 预测logits (B, C, H, W)
            target: 目标标签 (B, H, W)
            return_components: 是否返回各组件损失
            
        Returns:
            总损失 或 (总损失, 损失组件字典)
        """
        # 确保target是long类型
        target = target.long()
        
        # 计算各损失组件
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        
        # 组合损失
        total_loss = self.ce_weight * ce + self.dice_weight * dice
        
        if return_components:
            components = {
                'ce_loss': ce.item(),
                'dice_loss': dice.item(),
                'total_loss': total_loss.item(),
            }
            return total_loss, components
        else:
            return total_loss


def test_losses():
    """测试损失函数"""
    import torch
    
    # 创建测试数据
    batch_size = 4
    num_classes = 28  # 1 background + 27 defect classes
    height, width = 256, 256
    
    pred = torch.randn(batch_size, num_classes, height, width)
    target = torch.randint(0, num_classes, (batch_size, height, width))
    
    print("Testing loss functions...")
    print(f"Pred shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
    
    # 测试Dice Loss
    print("\n" + "="*60)
    print("Testing Dice Loss")
    print("="*60)
    dice_loss_fn = DiceLoss()
    dice_loss = dice_loss_fn(pred, target)
    print(f"Dice Loss: {dice_loss.item():.4f}")
    
    # 测试Focal Loss
    print("\n" + "="*60)
    print("Testing Focal Loss")
    print("="*60)
    focal_loss_fn = FocalLoss()
    focal_loss = focal_loss_fn(pred, target)
    print(f"Focal Loss: {focal_loss.item():.4f}")
    
    # 测试组合损失(CE + Dice)
    print("\n" + "="*60)
    print("Testing Segmentation Loss (CE + Dice)")
    print("="*60)
    seg_loss_fn = SegmentationLoss(ce_weight=0.5, dice_weight=0.5)
    total_loss, components = seg_loss_fn(pred, target, return_components=True)
    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"Components: {components}")
    
    # 测试组合损失(Focal + Dice)
    print("\n" + "="*60)
    print("Testing Segmentation Loss (Focal + Dice)")
    print("="*60)
    seg_loss_focal_fn = SegmentationLoss(
        ce_weight=0.5,
        dice_weight=0.5,
        use_focal=True,
        focal_alpha=0.25,
        focal_gamma=2.0
    )
    total_loss_focal, components_focal = seg_loss_focal_fn(pred, target, return_components=True)
    print(f"Total Loss: {total_loss_focal.item():.4f}")
    print(f"Components: {components_focal}")
    
    # 测试类别权重
    print("\n" + "="*60)
    print("Testing with class weights")
    print("="*60)
    class_weights = torch.ones(num_classes)
    class_weights[0] = 0.5  # 降低背景类权重
    seg_loss_weighted_fn = SegmentationLoss(
        ce_weight=0.5,
        dice_weight=0.5,
        class_weights=class_weights
    )
    total_loss_weighted, components_weighted = seg_loss_weighted_fn(pred, target, return_components=True)
    print(f"Total Loss: {total_loss_weighted.item():.4f}")
    print(f"Components: {components_weighted}")
    
    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)


if __name__ == "__main__":
    test_losses()
