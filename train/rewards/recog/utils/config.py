"""配置管理"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


# 默认值函数（避免lambda导致pickle问题）
def _default_image_size():
    return [512, 512]

def _default_betas():
    return [0.9, 0.999]


@dataclass
class DataConfig:
    """数据配置"""
    data_roots: List[str] = field(default_factory=list)
    category_mode: str = "standard"
    datasets: List[str] = field(default_factory=list)
    image_size: List[int] = field(default_factory=_default_image_size)
    batch_size: int = 16
    num_workers: int = 4
    prefetch_factor: int = 2  # 每个worker预取的batch数量
    augmentation: Dict[str, Any] = field(default_factory=dict)
    val_split: float = 0.1  # 验证集划分比例 (val_mode="split"时使用)
    val_mode: str = "split"  # 验证集模式: "split"(随机划分) 或 "dataset"(指定数据集)
    val_datasets: List[str] = field(default_factory=list)  # 验证集数据集列表
    train_datasets: List[str] = field(default_factory=list)  # 训练集数据集列表
    exclude_datasets: List[str] = field(default_factory=list)  # 排除的数据集列表
    require_sft_gen: bool = False  # 是否只使用包含SFT_Gen子目录的数据集


@dataclass
class ModelConfig:
    """模型配置"""
    name: str = "deeplabv3"
    backbone: str = "resnet50"
    pretrained: bool = True
    num_classes: int = 28  # 1 background + 27 defect classes
    segformer_model_name: str = "nvidia/mit-b2"  # SegFormer模型版本


@dataclass
class OptimizerConfig:
    """优化器配置"""
    type: str = "adamw"
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    betas: List[float] = field(default_factory=_default_betas)


@dataclass
class SchedulerConfig:
    """学习率调度器配置"""
    type: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 0.000001


@dataclass
class LossConfig:
    """损失函数配置"""
    ce_weight: float = 0.5
    dice_weight: float = 0.5
    class_weights: Optional[List[float]] = None
    use_focal: bool = False
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0


@dataclass
class EarlyStoppingConfig:
    """早停配置"""
    enabled: bool = True
    patience: int = 15
    metric: str = "val_miou"


@dataclass
class TrainingConfig:
    """训练配置"""
    num_epochs: int = 100
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    use_amp: bool = True
    grad_clip: float = 1.0
    val_every: int = 1
    save_every: int = 5
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)


@dataclass
class WandbConfig:
    """Wandb配置"""
    enabled: bool = False
    project: str = "universal-ad-seg"
    entity: Optional[str] = None
    experiment_name: Optional[str] = None  # 实验名称，如果为None则自动生成


@dataclass
class LoggingConfig:
    """日志配置"""
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    tensorboard: bool = True
    wandb: WandbConfig = field(default_factory=WandbConfig)
    print_every: int = 10


@dataclass
class Config:
    """完整配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seed: int = 42
    device: str = "cuda"


def load_config(config_path: str) -> Config:
    """从YAML文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Config对象
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    logger.info(f"Loading config from {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    # 解析数据配置
    data_config = DataConfig(**config_dict.get('data', {}))
    
    # 解析模型配置
    model_config = ModelConfig(**config_dict.get('model', {}))
    
    # 解析训练配置
    training_dict = config_dict.get('training', {})
    
    # 优化器配置
    optimizer_config = OptimizerConfig(**training_dict.get('optimizer', {}))
    
    # 调度器配置
    scheduler_config = SchedulerConfig(**training_dict.get('scheduler', {}))
    
    # 损失配置
    loss_config = LossConfig(**training_dict.get('loss', {}))
    
    # 早停配置
    early_stopping_config = EarlyStoppingConfig(**training_dict.get('early_stopping', {}))
    
    # 移除子配置
    training_dict_copy = training_dict.copy()
    for key in ['optimizer', 'scheduler', 'loss', 'early_stopping']:
        training_dict_copy.pop(key, None)
    
    training_config = TrainingConfig(
        optimizer=optimizer_config,
        scheduler=scheduler_config,
        loss=loss_config,
        early_stopping=early_stopping_config,
        **training_dict_copy
    )
    
    # 解析日志配置
    logging_dict = config_dict.get('logging', {})
    wandb_config = WandbConfig(**logging_dict.get('wandb', {}))
    logging_dict_copy = logging_dict.copy()
    logging_dict_copy.pop('wandb', None)
    logging_config = LoggingConfig(wandb=wandb_config, **logging_dict_copy)
    
    # 创建完整配置
    config = Config(
        data=data_config,
        model=model_config,
        training=training_config,
        logging=logging_config,
        seed=config_dict.get('seed', 42),
        device=config_dict.get('device', 'cuda')
    )
    
    logger.info("Config loaded successfully")
    
    return config


def save_config(config: Config, save_path: str):
    """保存配置到YAML文件
    
    Args:
        config: Config对象
        save_path: 保存路径
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 转换为字典
    config_dict = {
        'data': config.data.__dict__,
        'model': config.model.__dict__,
        'training': {
            'num_epochs': config.training.num_epochs,
            'optimizer': config.training.optimizer.__dict__,
            'scheduler': config.training.scheduler.__dict__,
            'loss': config.training.loss.__dict__,
            'use_amp': config.training.use_amp,
            'grad_clip': config.training.grad_clip,
            'val_every': config.training.val_every,
            'save_every': config.training.save_every,
            'early_stopping': config.training.early_stopping.__dict__,
        },
        'logging': {
            'log_dir': config.logging.log_dir,
            'checkpoint_dir': config.logging.checkpoint_dir,
            'tensorboard': config.logging.tensorboard,
            'wandb': config.logging.wandb.__dict__,
            'print_every': config.logging.print_every,
        },
        'seed': config.seed,
        'device': config.device,
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
    
    logger.info(f"Config saved to {save_path}")


def test_config():
    """测试配置加载"""
    import sys
    
    # 配置文件路径
    config_path = Path(__file__).parent.parent / "config" / "default.yaml"
    
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)
    
    # 加载配置
    print("Loading config...")
    config = load_config(str(config_path))
    
    # 打印配置
    print("\n" + "="*60)
    print("Configuration")
    print("="*60)
    print(f"\nData Config:")
    print(f"  Data roots: {config.data.data_roots}")
    print(f"  Category mode: {config.data.category_mode}")
    print(f"  Image size: {config.data.image_size}")
    print(f"  Batch size: {config.data.batch_size}")
    
    print(f"\nModel Config:")
    print(f"  Name: {config.model.name}")
    print(f"  Backbone: {config.model.backbone}")
    print(f"  Pretrained: {config.model.pretrained}")
    print(f"  Num classes: {config.model.num_classes}")
    
    print(f"\nTraining Config:")
    print(f"  Epochs: {config.training.num_epochs}")
    print(f"  Learning rate: {config.training.optimizer.learning_rate}")
    print(f"  Scheduler: {config.training.scheduler.type}")
    print(f"  Use AMP: {config.training.use_amp}")
    
    print(f"\nLoss Config:")
    print(f"  CE weight: {config.training.loss.ce_weight}")
    print(f"  Dice weight: {config.training.loss.dice_weight}")
    
    print(f"\nLogging Config:")
    print(f"  Log dir: {config.logging.log_dir}")
    print(f"  Checkpoint dir: {config.logging.checkpoint_dir}")
    print(f"  TensorBoard: {config.logging.tensorboard}")
    
    print("="*60 + "\n")
    
    # 测试保存
    save_path = Path(__file__).parent.parent / "config" / "test_save.yaml"
    print(f"Saving config to {save_path}...")
    save_config(config, str(save_path))
    print("Config saved successfully!")
    
    # 清理测试文件
    if save_path.exists():
        save_path.unlink()
        print("Test file cleaned up.")


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    test_config()
