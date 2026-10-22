"""Train the Defect-Recog-Reward SegFormer.

    python train/rewards/recog/train.py --config train/rewards/recog/config/default.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logging
import random

import numpy as np
import torch

from utils.config import load_config
from utils.logger import setup_logger, Logger
from data import (
    CategoryMapper,
    DatasetScanner,
    AnomalySegmentationDataset,
    get_train_transforms,
    get_val_transforms,
    custom_collate_fn
)
from models import create_model
from training import Trainer


def set_seed(seed: int):
    """设置随机种子
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Train Universal Anomaly Detection Segmentation Model')
    parser.add_argument(
        '--config',
        type=str,
        default='config/default.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu), overrides config'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size, overrides config'
    )
    parser.add_argument(
        '--num-epochs',
        type=int,
        default=None,
        help='Number of epochs, overrides config'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Learning rate, overrides config'
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config_path = Path(args.config)
    if not config_path.exists():
        # 尝试相对于脚本目录
        config_path = Path(__file__).parent / args.config
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    
    config = load_config(str(config_path))
    for root in config.data.data_roots:
        if str(root).startswith("/path/to/"):
            raise SystemExit("Set data.data_roots in train/rewards/recog/config/default.yaml")
    
    # 命令行参数覆盖配置
    if args.device:
        config.device = args.device
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.num_epochs:
        config.training.num_epochs = args.num_epochs
    if args.lr:
        config.training.optimizer.learning_rate = args.lr
    
    # 设置随机种子
    set_seed(config.seed)
    
    # 设置日志
    log_file = Path(config.logging.log_dir) / "train.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(name=__name__, log_file=str(log_file))
    
    logger.info("="*60)
    logger.info("Universal Anomaly Detection Segmentation Training")
    logger.info("="*60)
    logger.info(f"Config: {config_path}")
    logger.info(f"Device: {config.device}")
    logger.info(f"Seed: {config.seed}")
    
    # 设置设备
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 创建类别映射器
    logger.info("\n" + "="*60)
    logger.info("Initializing Category Mapper")
    logger.info("="*60)
    
    category_mapper = CategoryMapper()
    
    # 更新num_classes
    num_classes = category_mapper.get_num_classes()
    config.model.num_classes = num_classes
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Loaded {len(category_mapper.dataset_mapping)} datasets")
    logger.info(f"Standard categories: {len(category_mapper.category_to_id)}")
    
    # 创建数据增强
    logger.info("\n" + "="*60)
    logger.info("Creating Data Transforms")
    logger.info("="*60)
    
    train_transform = get_train_transforms(
        image_size=tuple(config.data.image_size),
        augmentation_config=config.data.augmentation.get('train', {})
    )
    
    val_transform = get_val_transforms(
        image_size=tuple(config.data.image_size),
        augmentation_config=config.data.augmentation.get('val', {})
    )
    
    logger.info("Train transforms created")
    logger.info("Val transforms created")
    
    # 创建数据集
    logger.info("\n" + "="*60)
    logger.info("Loading Datasets")
    logger.info("="*60)

    val_mode = getattr(config.data, "val_mode", "dataset")
    val_datasets = list(getattr(config.data, "val_datasets", []) or [])
    train_datasets = list(getattr(config.data, "train_datasets", []) or [])
    exclude_datasets = list(getattr(config.data, "exclude_datasets", []) or [])
    require_sft_gen = bool(getattr(config.data, "require_sft_gen", False))

    if val_mode == "dataset":
        if not train_datasets and config.data.datasets:
            train_datasets = [
                d for d in config.data.datasets
                if d not in val_datasets and d not in exclude_datasets
            ]
        train_exclude = list(set(exclude_datasets) | set(val_datasets) | {"mvtec-ad", "visa", "visa_2"})
        train_dataset = AnomalySegmentationDataset(
            data_roots=config.data.data_roots,
            dataset_names=train_datasets or None,
            exclude_datasets=train_exclude,
            require_sft_gen=require_sft_gen,
            category_mapper=category_mapper,
            transform=train_transform,
            split="train",
        )
        train_dataset.print_class_distribution()
        val_dataset = None
        if val_datasets:
            try:
                val_dataset = AnomalySegmentationDataset(
                    data_roots=config.data.data_roots,
                    dataset_names=val_datasets,
                    exclude_datasets=None,
                    require_sft_gen=False,
                    category_mapper=category_mapper,
                    transform=val_transform,
                    split="val",
                )
            except ValueError:
                logger.warning(f"Validation datasets {val_datasets} not found under {config.data.data_roots}; skipping validation.")
                val_dataset = None
    else:
        train_exclude = list(set(exclude_datasets) | {"mvtec-ad", "visa", "visa_2"})
        full_dataset = AnomalySegmentationDataset(
            data_roots=config.data.data_roots,
            dataset_names=config.data.datasets if config.data.datasets else None,
            exclude_datasets=train_exclude,
            require_sft_gen=require_sft_gen,
            category_mapper=category_mapper,
            transform=train_transform,
            split="train",
        )
        full_dataset.print_class_distribution()
        val_split_ratio = float(getattr(config.data, "val_split", 0.1))
        val_size = int(len(full_dataset) * val_split_ratio)
        train_size = len(full_dataset) - val_size
        generator = torch.Generator().manual_seed(config.seed)
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size], generator=generator
        )

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn  # 使用自定义collate函数
    )
    logger.info(f"Train loader created: {len(train_loader)} batches")

    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=custom_collate_fn,
        )
        logger.info(f"Validation loader created: {len(val_loader)} batches")
    else:
        logger.info("Validation loader: None (using train data only)")
    
    # 创建模型
    logger.info("\n" + "="*60)
    logger.info("Creating Model")
    logger.info("="*60)
    
    # 准备模型创建参数
    model_kwargs = {
        'num_classes': num_classes,
        'backbone': config.model.backbone,
        'pretrained': config.model.pretrained
    }
    
    # 如果是SegFormer模型，添加model_name参数
    if config.model.name.lower() == 'segformer':
        model_kwargs['segformer_model_name'] = config.model.segformer_model_name
    
    model = create_model(
        model_name=config.model.name,
        **model_kwargs
    )
    
    logger.info(f"Model created: {config.model.name}")
    
    # 创建日志器
    logger.info("\n" + "="*60)
    logger.info("Setting up Logger")
    logger.info("="*60)
    
    experiment_name = f"{config.model.name}_{config.data.category_mode}"
    trainer_logger = Logger(
        log_dir=config.logging.log_dir,
        use_tensorboard=config.logging.tensorboard,
        use_wandb=config.logging.wandb.enabled,
        wandb_project=config.logging.wandb.project if config.logging.wandb.enabled else None,
        wandb_entity=config.logging.wandb.entity if config.logging.wandb.enabled else None,
        experiment_name=experiment_name
    )
    
    logger.info(f"Experiment name: {experiment_name}")
    
    # 创建训练器
    logger.info("\n" + "="*60)
    logger.info("Creating Trainer")
    logger.info("="*60)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        logger_obj=trainer_logger,
        device=device
    )
    
    # 加载checkpoint(如果指定)
    if args.resume:
        logger.info(f"\nResuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    logger.info("\n" + "="*60)
    logger.info("Starting Training")
    logger.info("="*60)
    logger.info(f"Total epochs: {config.training.num_epochs}")
    logger.info(f"Batch size: {config.data.batch_size}")
    logger.info(f"Learning rate: {config.training.optimizer.learning_rate}")
    logger.info(f"Optimizer: {config.training.optimizer.type}")
    logger.info(f"Scheduler: {config.training.scheduler.type}")
    logger.info("="*60 + "\n")
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        trainer.save_checkpoint("interrupted.pth")
        logger.info("Checkpoint saved")
    except Exception as e:
        logger.error(f"\nTraining failed with error: {e}", exc_info=True)
        raise
    
    logger.info("\nTraining script completed!")


if __name__ == "__main__":
    main()
