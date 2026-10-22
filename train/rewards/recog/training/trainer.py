"""训练器"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from typing import Dict, Optional
import logging
from tqdm import tqdm
import numpy as np

from .losses import SegmentationLoss
from .metrics import MetricsTracker
from utils.logger import Logger
from utils.config import Config

logger = logging.getLogger(__name__)


class Trainer:
    """训练器
    
    封装完整的训练和验证流程
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: Config,
        logger_obj: Logger,
        device: torch.device,
    ):
        """初始化训练器
        
        Args:
            model: 分割模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置对象
            logger_obj: 日志器
            device: 设备
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logger_obj
        self.device = device
        
        # 优化器
        self.optimizer = self._create_optimizer()
        
        # 学习率调度器
        self.scheduler = self._create_scheduler()
        
        # 损失函数
        self.criterion = self._create_criterion()
        
        # 混合精度训练
        self.use_amp = config.training.use_amp
        self.scaler = GradScaler() if self.use_amp else None
        
        # 指标跟踪器
        self.train_metrics = MetricsTracker(
            num_classes=config.model.num_classes,
            class_names=None  # 可从dataset获取
        )
        if val_loader:
            self.val_metrics = MetricsTracker(
                num_classes=config.model.num_classes,
                class_names=None
            )
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_metric = 0.0
        self.epochs_without_improvement = 0
        
        # checkpoint目录
        self.checkpoint_dir = Path(config.logging.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Trainer initialized")
        logger.info(f"  Device: {device}")
        logger.info(f"  Optimizer: {self.optimizer.__class__.__name__}")
        logger.info(f"  Scheduler: {self.scheduler.__class__.__name__}")
        logger.info(f"  Use AMP: {self.use_amp}")
    
    def _create_optimizer(self):
        """创建优化器"""
        opt_config = self.config.training.optimizer
        
        if opt_config.type.lower() == 'adamw':
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=opt_config.learning_rate,
                weight_decay=opt_config.weight_decay,
                betas=tuple(opt_config.betas)
            )
        elif opt_config.type.lower() == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=opt_config.learning_rate,
                weight_decay=opt_config.weight_decay,
                betas=tuple(opt_config.betas)
            )
        elif opt_config.type.lower() == 'sgd':
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=opt_config.learning_rate,
                weight_decay=opt_config.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer type: {opt_config.type}")
        
        return optimizer
    
    def _create_scheduler(self):
        """创建学习率调度器"""
        sch_config = self.config.training.scheduler
        
        if sch_config.type.lower() == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.num_epochs - sch_config.warmup_epochs,
                eta_min=sch_config.min_lr
            )
        elif sch_config.type.lower() == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif sch_config.type.lower() == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                min_lr=sch_config.min_lr
            )
        else:
            raise ValueError(f"Unknown scheduler type: {sch_config.type}")
        
        return scheduler
    
    def _create_criterion(self):
        """创建损失函数"""
        loss_config = self.config.training.loss
        
        # 类别权重
        class_weights = None
        if loss_config.class_weights:
            class_weights = torch.tensor(loss_config.class_weights).to(self.device)
        
        criterion = SegmentationLoss(
            ce_weight=loss_config.ce_weight,
            dice_weight=loss_config.dice_weight,
            class_weights=class_weights,
            use_focal=loss_config.use_focal,
            focal_alpha=loss_config.focal_alpha,
            focal_gamma=loss_config.focal_gamma,
        )
        
        return criterion
    
    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch
        
        Returns:
            训练指标字典
        """
        self.model.train()
        self.train_metrics.reset()
        
        epoch_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}/{self.config.training.num_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    logits = outputs['out']
                    
                    # 计算主分类器的loss
                    loss, loss_components = self.criterion(logits, masks, return_components=True)
                    
                    # 如果存在辅助分类器，也计算其loss（权重较小）
                    if 'aux' in outputs:
                        aux_logits = outputs['aux']
                        aux_loss, _ = self.criterion(aux_logits, masks, return_components=True)
                        loss = loss + 0.4 * aux_loss  # 辅助loss权重通常为0.4
                
                # 反向传播
                self.scaler.scale(loss).backward()
                
                # 梯度裁剪
                if self.config.training.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.grad_clip
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                logits = outputs['out']
                
                # 计算主分类器的loss
                loss, loss_components = self.criterion(logits, masks, return_components=True)
                
                # 如果存在辅助分类器，也计算其loss（权重较小）
                if 'aux' in outputs:
                    aux_logits = outputs['aux']
                    aux_loss, _ = self.criterion(aux_logits, masks, return_components=True)
                    loss = loss + 0.4 * aux_loss  # 辅助loss权重通常为0.4
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪
                if self.config.training.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.grad_clip
                    )
                
                self.optimizer.step()
            
            # 更新指标
            self.train_metrics.update(logits.detach(), masks)
            epoch_loss += loss.item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'ce': f"{loss_components['ce_loss']:.4f}",
                'dice': f"{loss_components['dice_loss']:.4f}",
            })
            
            # 记录到TensorBoard
            if batch_idx % self.config.logging.print_every == 0:
                self.logger.log_scalar('train/batch_loss', loss.item(), self.global_step)
                self.logger.log_scalar('train/ce_loss', loss_components['ce_loss'], self.global_step)
                self.logger.log_scalar('train/dice_loss', loss_components['dice_loss'], self.global_step)
                self.logger.log_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            self.global_step += 1
        
        # 计算epoch平均指标
        avg_loss = epoch_loss / num_batches
        metrics = self.train_metrics.get_metrics()
        metrics['loss'] = avg_loss
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证
        
        Returns:
            验证指标字典
        """
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        self.val_metrics.reset()
        
        val_loss = 0.0
        num_batches = len(self.val_loader)
        
        pbar = tqdm(self.val_loader, desc="Validating")
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 前向传播
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    logits = outputs['out']
                    loss = self.criterion(logits, masks)
            else:
                outputs = self.model(images)
                logits = outputs['out']
                loss = self.criterion(logits, masks)
            
            # 更新指标
            self.val_metrics.update(logits, masks)
            val_loss += loss.item()
            
            # 更新进度条
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        # 计算平均指标
        avg_loss = val_loss / num_batches
        metrics = self.val_metrics.get_metrics()
        metrics['loss'] = avg_loss
        
        return metrics
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """保存checkpoint
        
        Args:
            filename: 文件名
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_metric': self.best_val_metric,
            'config': self.config,
        }
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        save_path = self.checkpoint_dir / filename
        torch.save(checkpoint, save_path)
        logger.info(f"Checkpoint saved to {save_path}")
        
        # 如果是最佳模型,额外保存一份
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载checkpoint
        
        Args:
            checkpoint_path: checkpoint路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_metric = checkpoint['best_val_metric']
        
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
        logger.info(f"  Resumed from epoch {self.current_epoch}")
    
    def train(self):
        """完整训练流程"""
        logger.info("Starting training...")
        
        for epoch in range(self.current_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # 训练
            train_metrics = self.train_epoch()
            
            # 记录训练指标（使用global_step确保step单调递增）
            self.logger.log_scalars({
                'train/loss': train_metrics['loss'],
                'train/miou': train_metrics['miou'],
                'train/mdice': train_metrics['mdice'],
                'train/pixel_acc': train_metrics['pixel_accuracy'],
                'train/epoch': epoch,  # 额外记录epoch用于追踪
            }, self.global_step)
            
            logger.info(f"\nEpoch {epoch+1}/{self.config.training.num_epochs}")
            logger.info(f"  Train Loss: {train_metrics['loss']:.4f}")
            logger.info(f"  Train mIoU: {train_metrics['miou']:.4f}")
            logger.info(f"  Train mDice: {train_metrics['mdice']:.4f}")
            logger.info(f"  Train Pixel Acc: {train_metrics['pixel_accuracy']:.4f}")
            
            # 验证
            if self.val_loader and (epoch + 1) % self.config.training.val_every == 0:
                val_metrics = self.validate()
                
                # 记录验证指标（使用global_step确保step单调递增）
                self.logger.log_scalars({
                    'val/loss': val_metrics['loss'],
                    'val/miou': val_metrics['miou'],
                    'val/mdice': val_metrics['mdice'],
                    'val/pixel_acc': val_metrics['pixel_accuracy'],
                    'val/epoch': epoch,  # 额外记录epoch用于追踪
                }, self.global_step)
                
                logger.info(f"  Val Loss: {val_metrics['loss']:.4f}")
                logger.info(f"  Val mIoU: {val_metrics['miou']:.4f}")
                logger.info(f"  Val mDice: {val_metrics['mdice']:.4f}")
                logger.info(f"  Val Pixel Acc: {val_metrics['pixel_accuracy']:.4f}")
                
                # 检查是否为最佳模型
                current_metric = val_metrics[self.config.training.early_stopping.metric.replace('val_', '')]
                is_best = current_metric > self.best_val_metric
                
                if is_best:
                    self.best_val_metric = current_metric
                    self.epochs_without_improvement = 0
                    logger.info(f"  New best {self.config.training.early_stopping.metric}: {self.best_val_metric:.4f}")
                else:
                    self.epochs_without_improvement += 1
                
                # 早停检查
                if (self.config.training.early_stopping.enabled and
                    self.epochs_without_improvement >= self.config.training.early_stopping.patience):
                    logger.info(f"\nEarly stopping triggered after {epoch+1} epochs")
                    logger.info(f"Best {self.config.training.early_stopping.metric}: {self.best_val_metric:.4f}")
                    break
            else:
                is_best = False
            
            # 保存checkpoint
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth", is_best)
            
            # 更新学习率
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if self.val_loader:
                    self.scheduler.step(val_metrics['miou'])
            else:
                self.scheduler.step()
        
        # 保存最终模型
        self.save_checkpoint("final_model.pth")
        
        logger.info("\nTraining completed!")
        logger.info(f"Best {self.config.training.early_stopping.metric}: {self.best_val_metric:.4f}")
        
        # 关闭logger
        self.logger.close()
