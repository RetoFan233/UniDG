"""日志和可视化工具"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional
import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from datetime import datetime


def setup_logger(name: str = __name__, log_file: Optional[str] = None, level=logging.INFO):
    """设置日志器
    
    Args:
        name: 日志器名称
        log_file: 日志文件路径
        level: 日志级别
        
    Returns:
        日志器对象
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    
    # 清除现有处理器
    logger.handlers.clear()
    
    # 格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class Logger:
    """训练日志器
    
    封装TensorBoard和Wandb(可选)
    """
    
    def __init__(
        self,
        log_dir: str,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        experiment_name: Optional[str] = None,
    ):
        """初始化日志器
        
        Args:
            log_dir: 日志目录
            use_tensorboard: 是否使用TensorBoard
            use_wandb: 是否使用Wandb
            wandb_project: Wandb项目名
            wandb_entity: Wandb实体名
            experiment_name: 实验名称
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 实验名称
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name
        
        # TensorBoard
        self.use_tensorboard = use_tensorboard
        self.tb_writer = None
        if use_tensorboard:
            tb_log_dir = self.log_dir / experiment_name
            tb_log_dir.mkdir(parents=True, exist_ok=True)
            self.tb_writer = SummaryWriter(log_dir=str(tb_log_dir))
            logging.info(f"TensorBoard logging to {tb_log_dir}")
        
        # Wandb
        self.use_wandb = use_wandb
        self.wandb_run = None
        if use_wandb:
            try:
                import wandb
                self.wandb = wandb
                self.wandb_run = wandb.init(
                    project=wandb_project,
                    entity=wandb_entity,
                    name=experiment_name,
                    dir=str(self.log_dir)
                )
                logging.info(f"Wandb logging to project: {wandb_project}")
            except ImportError:
                logging.warning("wandb not installed. Skipping wandb logging.")
                self.use_wandb = False
    
    def log_scalar(self, tag: str, value: float, step: int):
        """记录标量值
        
        Args:
            tag: 标签
            value: 值
            step: 步数
        """
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.add_scalar(tag, value, step)
        
        if self.use_wandb and self.wandb_run:
            self.wandb.log({tag: value}, step=step)
    
    def log_scalars(self, tag_dict: Dict[str, float], step: int):
        """记录多个标量值
        
        Args:
            tag_dict: 标签-值字典
            step: 步数
        """
        # TensorBoard: 分别记录每个标量
        if self.use_tensorboard and self.tb_writer:
            for tag, value in tag_dict.items():
                self.tb_writer.add_scalar(tag, value, step)
        
        # Wandb: 一次性记录所有标量（避免step冲突）
        if self.use_wandb and self.wandb_run:
            self.wandb.log(tag_dict, step=step)
    
    def log_image(self, tag: str, image: torch.Tensor, step: int):
        """记录图像
        
        Args:
            tag: 标签
            image: 图像tensor (C, H, W) 或 (B, C, H, W)
            step: 步数
        """
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.add_image(tag, image, step)
        
        if self.use_wandb and self.wandb_run:
            # 转换为numpy
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            
            # 确保格式正确 (H, W, C)
            if image.ndim == 3:
                image = np.transpose(image, (1, 2, 0))
            elif image.ndim == 4:
                image = np.transpose(image[0], (1, 2, 0))
            
            self.wandb.log({tag: self.wandb.Image(image)}, step=step)
    
    def log_images(self, tag: str, images: torch.Tensor, step: int, max_images: int = 8):
        """记录多张图像
        
        Args:
            tag: 标签
            images: 图像tensor (B, C, H, W)
            step: 步数
            max_images: 最多记录的图像数
        """
        if self.use_tensorboard and self.tb_writer:
            # TensorBoard支持grid显示
            from torchvision.utils import make_grid
            grid = make_grid(images[:max_images], normalize=True, nrow=4)
            self.tb_writer.add_image(tag, grid, step)
        
        if self.use_wandb and self.wandb_run:
            # Wandb记录多张图像
            wandb_images = []
            for i, img in enumerate(images[:max_images]):
                img_np = img.cpu().numpy()
                img_np = np.transpose(img_np, (1, 2, 0))
                wandb_images.append(self.wandb.Image(img_np, caption=f"Image {i}"))
            
            self.wandb.log({tag: wandb_images}, step=step)
    
    def log_text(self, tag: str, text: str, step: int):
        """记录文本
        
        Args:
            tag: 标签
            text: 文本内容
            step: 步数
        """
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.add_text(tag, text, step)
        
        if self.use_wandb and self.wandb_run:
            self.wandb.log({tag: text}, step=step)
    
    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """记录直方图
        
        Args:
            tag: 标签
            values: 数值tensor
            step: 步数
        """
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.add_histogram(tag, values, step)
        
        if self.use_wandb and self.wandb_run:
            self.wandb.log({tag: self.wandb.Histogram(values.cpu().numpy())}, step=step)
    
    def log_model_graph(self, model: torch.nn.Module, input_tensor: torch.Tensor):
        """记录模型图
        
        Args:
            model: 模型
            input_tensor: 输入tensor
        """
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.add_graph(model, input_tensor)
    
    def close(self):
        """关闭日志器"""
        if self.tb_writer:
            self.tb_writer.close()
        
        if self.use_wandb and self.wandb_run:
            self.wandb_run.finish()


def visualize_segmentation(
    image: torch.Tensor,
    pred_mask: torch.Tensor,
    gt_mask: Optional[torch.Tensor] = None,
    num_classes: int = 28,  # 1 background + 27 defect classes
    alpha: float = 0.5
) -> torch.Tensor:
    """可视化分割结果
    
    Args:
        image: 原始图像 (3, H, W)
        pred_mask: 预测mask (H, W)
        gt_mask: 真实mask (H, W), 可选
        num_classes: 类别数
        alpha: 透明度
        
    Returns:
        可视化图像 (3, H, W)
    """
    # 反归一化图像(假设使用ImageNet统计值)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    image = image * std + mean
    image = torch.clamp(image, 0, 1)
    
    # 生成颜色映射
    colors = torch.rand(num_classes, 3)  # (num_classes, 3)
    colors[0] = torch.tensor([0, 0, 0])  # 背景为黑色
    
    # 将mask映射到颜色
    pred_colored = colors[pred_mask]  # (H, W, 3)
    pred_colored = pred_colored.permute(2, 0, 1)  # (3, H, W)
    
    # 混合图像和mask
    vis_image = alpha * pred_colored + (1 - alpha) * image
    vis_image = torch.clamp(vis_image, 0, 1)
    
    return vis_image


def test_logger():
    """测试日志器"""
    import torch
    
    # 创建日志器
    log_dir = "./test_logs"
    logger = Logger(
        log_dir=log_dir,
        use_tensorboard=True,
        use_wandb=False,
        experiment_name="test_experiment"
    )
    
    print("Testing logger...")
    
    # 记录标量
    for step in range(10):
        logger.log_scalar("loss/train", 0.5 - step * 0.03, step)
        logger.log_scalar("acc/train", 0.7 + step * 0.02, step)
    
    # 记录图像
    test_image = torch.rand(3, 256, 256)
    logger.log_image("images/test", test_image, step=0)
    
    # 记录多张图像
    test_images = torch.rand(8, 3, 128, 128)
    logger.log_images("images/batch", test_images, step=0)
    
    # 关闭
    logger.close()
    
    print(f"Logs saved to {log_dir}")
    print("Test completed!")


if __name__ == "__main__":
    test_logger()
