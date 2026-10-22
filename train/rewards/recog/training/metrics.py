"""评估指标"""

import torch
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import confusion_matrix


def calculate_iou(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = -100) -> np.ndarray:
    """计算每个类别的IoU (Intersection over Union)
    
    Args:
        pred: 预测标签 (B, H, W)
        target: 目标标签 (B, H, W)
        num_classes: 类别总数
        ignore_index: 忽略的标签索引
        
    Returns:
        每个类别的IoU数组 (num_classes,)
    """
    ious = []
    
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    
    # 移除ignore_index
    if ignore_index is not None:
        mask = target != ignore_index
        pred = pred[mask]
        target = target[mask]
    
    for cls in range(num_classes):
        pred_cls = pred == cls
        target_cls = target == cls
        
        intersection = np.logical_and(pred_cls, target_cls).sum()
        union = np.logical_or(pred_cls, target_cls).sum()
        
        if union == 0:
            iou = float('nan')  # 该类别不存在
        else:
            iou = intersection / union
        
        ious.append(iou)
    
    return np.array(ious)


def calculate_dice(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = -100) -> np.ndarray:
    """计算每个类别的Dice系数
    
    Args:
        pred: 预测标签 (B, H, W)
        target: 目标标签 (B, H, W)
        num_classes: 类别总数
        ignore_index: 忽略的标签索引
        
    Returns:
        每个类别的Dice系数数组 (num_classes,)
    """
    dices = []
    
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    
    # 移除ignore_index
    if ignore_index is not None:
        mask = target != ignore_index
        pred = pred[mask]
        target = target[mask]
    
    for cls in range(num_classes):
        pred_cls = pred == cls
        target_cls = target == cls
        
        intersection = np.logical_and(pred_cls, target_cls).sum()
        union = pred_cls.sum() + target_cls.sum()
        
        if union == 0:
            dice = float('nan')  # 该类别不存在
        else:
            dice = 2 * intersection / union
        
        dices.append(dice)
    
    return np.array(dices)


def calculate_pixel_accuracy(pred: torch.Tensor, target: torch.Tensor, ignore_index: int = -100) -> float:
    """计算像素准确率
    
    Args:
        pred: 预测标签 (B, H, W)
        target: 目标标签 (B, H, W)
        ignore_index: 忽略的标签索引
        
    Returns:
        像素准确率
    """
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    
    # 移除ignore_index
    if ignore_index is not None:
        mask = target != ignore_index
        pred = pred[mask]
        target = target[mask]
    
    correct = (pred == target).sum()
    total = len(pred)
    
    if total == 0:
        return 0.0
    
    return correct / total


def calculate_metrics(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = -100,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """计算所有评估指标
    
    Args:
        pred_logits: 预测logits (B, C, H, W)
        target: 目标标签 (B, H, W)
        num_classes: 类别总数
        ignore_index: 忽略的标签索引
        class_names: 类别名称列表
        
    Returns:
        指标字典
    """
    # 获取预测类别
    pred = torch.argmax(pred_logits, dim=1)  # (B, H, W)
    
    # 计算各指标
    ious = calculate_iou(pred, target, num_classes, ignore_index)
    dices = calculate_dice(pred, target, num_classes, ignore_index)
    pixel_acc = calculate_pixel_accuracy(pred, target, ignore_index)
    
    # 计算平均值(忽略nan)
    miou = np.nanmean(ious)
    mdice = np.nanmean(dices)
    
    # 构建结果字典
    metrics = {
        'pixel_accuracy': pixel_acc,
        'miou': miou,
        'mdice': mdice,
    }
    
    # 添加每个类别的指标
    if class_names is None:
        class_names = [f'class_{i}' for i in range(num_classes)]
    
    for i, (iou, dice, name) in enumerate(zip(ious, dices, class_names)):
        if not np.isnan(iou):
            metrics[f'iou_{name}'] = iou
        if not np.isnan(dice):
            metrics[f'dice_{name}'] = dice
    
    return metrics


class MetricsTracker:
    """指标跟踪器
    
    用于累积batch的指标并计算平均值
    """
    
    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f'class_{i}' for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        """重置所有指标"""
        self.total_iou = np.zeros(self.num_classes)
        self.total_dice = np.zeros(self.num_classes)
        self.total_pixel_correct = 0
        self.total_pixels = 0
        self.class_counts = np.zeros(self.num_classes)
        self.num_samples = 0
    
    def update(self, pred_logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100):
        """更新指标
        
        Args:
            pred_logits: 预测logits (B, C, H, W)
            target: 目标标签 (B, H, W)
            ignore_index: 忽略的标签索引
        """
        # 获取预测类别
        pred = torch.argmax(pred_logits, dim=1)  # (B, H, W)
        
        # 计算IoU和Dice
        ious = calculate_iou(pred, target, self.num_classes, ignore_index)
        dices = calculate_dice(pred, target, self.num_classes, ignore_index)
        
        # 累加(忽略nan)
        for i in range(self.num_classes):
            if not np.isnan(ious[i]):
                self.total_iou[i] += ious[i]
                self.total_dice[i] += dices[i]
                self.class_counts[i] += 1
        
        # 计算像素准确率
        pred_np = pred.cpu().numpy().flatten()
        target_np = target.cpu().numpy().flatten()
        
        if ignore_index is not None:
            mask = target_np != ignore_index
            pred_np = pred_np[mask]
            target_np = target_np[mask]
        
        self.total_pixel_correct += (pred_np == target_np).sum()
        self.total_pixels += len(pred_np)
        self.num_samples += 1
    
    def get_metrics(self) -> Dict[str, float]:
        """获取平均指标
        
        Returns:
            指标字典
        """
        # 计算平均IoU和Dice
        avg_ious = np.divide(
            self.total_iou,
            self.class_counts,
            out=np.full_like(self.total_iou, np.nan),
            where=self.class_counts != 0
        )
        avg_dices = np.divide(
            self.total_dice,
            self.class_counts,
            out=np.full_like(self.total_dice, np.nan),
            where=self.class_counts != 0
        )
        
        # 计算mIoU和mDice
        miou = np.nanmean(avg_ious)
        mdice = np.nanmean(avg_dices)
        
        # 计算像素准确率
        pixel_acc = self.total_pixel_correct / self.total_pixels if self.total_pixels > 0 else 0.0
        
        # 构建结果
        metrics = {
            'pixel_accuracy': pixel_acc,
            'miou': miou,
            'mdice': mdice,
        }
        
        # 添加每个类别的指标
        for i, (iou, dice, name) in enumerate(zip(avg_ious, avg_dices, self.class_names)):
            if not np.isnan(iou):
                metrics[f'iou_{name}'] = iou
            if not np.isnan(dice):
                metrics[f'dice_{name}'] = dice
        
        return metrics
    
    def print_metrics(self, prefix: str = ""):
        """打印指标
        
        Args:
            prefix: 打印前缀
        """
        metrics = self.get_metrics()
        
        print("\n" + "="*60)
        print(f"{prefix}Metrics Summary")
        print("="*60)
        print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
        print(f"mIoU:           {metrics['miou']:.4f}")
        print(f"mDice:          {metrics['mdice']:.4f}")
        print("\nPer-class metrics:")
        
        for i, name in enumerate(self.class_names):
            iou_key = f'iou_{name}'
            dice_key = f'dice_{name}'
            
            if iou_key in metrics:
                print(f"  {name:20s}: IoU={metrics[iou_key]:.4f}, Dice={metrics[dice_key]:.4f}")
        
        print("="*60 + "\n")


def test_metrics():
    """测试指标计算"""
    # 创建测试数据
    batch_size = 4
    num_classes = 28  # 1 background + 27 defect classes
    height, width = 128, 128
    
    pred_logits = torch.randn(batch_size, num_classes, height, width)
    target = torch.randint(0, num_classes, (batch_size, height, width))
    
    print("Testing metrics...")
    print(f"Pred logits shape: {pred_logits.shape}")
    print(f"Target shape: {target.shape}")
    
    # 测试单次计算
    print("\n" + "="*60)
    print("Testing single calculation")
    print("="*60)
    metrics = calculate_metrics(pred_logits, target, num_classes)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    # 测试MetricsTracker
    print("\n" + "="*60)
    print("Testing MetricsTracker")
    print("="*60)
    tracker = MetricsTracker(num_classes, class_names=[f'class_{i}' for i in range(num_classes)])
    
    # 模拟多个batch
    for i in range(5):
        pred_logits = torch.randn(batch_size, num_classes, height, width)
        target = torch.randint(0, num_classes, (batch_size, height, width))
        tracker.update(pred_logits, target)
    
    tracker.print_metrics(prefix="Test ")
    
    print("All tests passed!")


if __name__ == "__main__":
    test_metrics()
