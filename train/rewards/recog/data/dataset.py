"""PyTorch Dataset类实现"""

import logging
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset

from .dataset_scanner import DatasetScanner, ImageSample
from .category_mapper import CategoryMapper

logger = logging.getLogger(__name__)


class AnomalySegmentationDataset(Dataset):
    """异常检测语义分割数据集
    
    支持多数据集联合训练,自动处理背景类和缺陷类
    """
    
    def __init__(
        self,
        data_roots: List[str],
        dataset_names: Optional[List[str]] = None,
        exclude_datasets: Optional[List[str]] = None,
        require_sft_gen: bool = False,
        category_mapper: CategoryMapper = None,
        transform=None,
        split: str = "train",
    ):
        """初始化数据集
        
        Args:
            data_roots: 数据集根目录列表
            dataset_names: 要加载的数据集名称列表(None表示全部)
            exclude_datasets: 要排除的数据集名称列表
            require_sft_gen: 是否只加载包含SFT_Gen子目录的数据集
            category_mapper: 类别映射器
            transform: 数据增强transform
            split: 数据集分割 ("train", "val", "test")
        """
        self.data_roots = data_roots
        self.dataset_names = dataset_names
        if split == "train":
            merged_exclude = list(exclude_datasets or []) + ["mvtec-ad", "visa", "visa_2"]
        else:
            merged_exclude = list(exclude_datasets or [])
        self.exclude_datasets = merged_exclude
        self.require_sft_gen = require_sft_gen
        self.category_mapper = category_mapper
        self.transform = transform
        self.split = split

        # 扫描数据集
        logger.info(f"Initializing {split} dataset...")
        self.scanner = DatasetScanner(data_roots, dataset_names, self.exclude_datasets, require_sft_gen)
        self.samples = self.scanner.scan()
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {data_roots}")
        
        logger.info(f"Loaded {len(self.samples)} samples for {split}")
        self.scanner.print_statistics()
        
        # 统计类别分布
        self.class_distribution = self._compute_class_distribution()
    
    def _compute_class_distribution(self) -> Dict[int, int]:
        """计算类别分布
        
        Returns:
            {category_id: count}
        """
        distribution = {}
        
        for sample in self.samples:
            if self.category_mapper:
                cat_id, _ = self.category_mapper.get_category_id(
                    sample.image_path,
                    sample.dataset_name
                )
                distribution[cat_id] = distribution.get(cat_id, 0) + 1
        
        return distribution
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.samples)
    
    def _load_image(self, image_path: Path) -> np.ndarray:
        """加载图像
        
        Args:
            image_path: 图像路径
            
        Returns:
            RGB图像数组 (H, W, 3)
        """
        try:
            image = Image.open(image_path).convert('RGB')
            return np.array(image)
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            # 返回黑色图像作为fallback
            return np.zeros((512, 512, 3), dtype=np.uint8)
    
    def _load_mask(self, mask_path: Optional[Path], image_shape: Tuple[int, int]) -> np.ndarray:
        """加载mask
        
        Args:
            mask_path: mask路径(可能为None)
            image_shape: 图像形状 (H, W)
            
        Returns:
            mask数组 (H, W), 值为0或1
        """
        if mask_path is None:
            # 背景类,返回全0 mask
            return np.zeros(image_shape, dtype=np.uint8)
        
        try:
            # 加载mask并转换为灰度
            mask = Image.open(mask_path).convert('L')
            mask_array = np.array(mask)
            
            # ⭐ 检查mask和image尺寸是否一致，不一致则resize
            if mask_array.shape != image_shape:
                logger.debug(f"Resizing mask from {mask_array.shape} to {image_shape}")
                mask = Image.fromarray(mask_array)
                # 使用NEAREST插值保持二值性质
                mask = mask.resize((image_shape[1], image_shape[0]), Image.NEAREST)
                mask_array = np.array(mask)
            
            # 二值化: 0表示背景, 1表示缺陷
            # 假设mask中非0值表示缺陷区域
            mask_binary = (mask_array > 127).astype(np.uint8)
            
            return mask_binary
        except Exception as e:
            logger.error(f"Failed to load mask {mask_path}: {e}")
            # 返回全0 mask作为fallback
            return np.zeros(image_shape, dtype=np.uint8)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单个样本
        
        Args:
            idx: 样本索引
            
        Returns:
            {
                'image': Tensor (C, H, W),
                'mask': Tensor (H, W),
                'label': int (类别ID),
                'sample_info': dict (元数据)
            }
        """
        try:
            sample = self.samples[idx]
            
            # 加载图像
            image = self._load_image(sample.image_path)
            if image is None:
                logger.error(f"Failed to load image: {sample.image_path}")
                raise ValueError(f"Image is None: {sample.image_path}")
            
            # 加载mask
            mask = self._load_mask(sample.mask_path, image.shape[:2])
            if mask is None:
                logger.error(f"Failed to load mask for: {sample.image_path}")
                raise ValueError(f"Mask is None for: {sample.image_path}")
            
            # 获取类别ID
            if self.category_mapper:
                result = self.category_mapper.get_category_id(
                    sample.image_path,
                    sample.dataset_name
                )
                if result is None or len(result) != 2:
                    logger.error(f"Invalid category_id result for {sample.image_path}: {result}")
                    raise ValueError(f"Invalid category_id result: {result}")
                category_id, category_name = result
            else:
                # 没有mapper时,使用简单规则
                category_id = 0 if not sample.is_defect else 1
                category_name = "background" if not sample.is_defect else "defect"
            
            # 如果有缺陷mask,将mask区域的像素值设为category_id
            if sample.is_defect and mask.sum() > 0:
                # mask中1的位置设为category_id, 0的位置设为背景(0)
                semantic_mask = np.where(mask > 0, category_id, 0).astype(np.int64)
            else:
                # 背景类,整个mask都是0
                semantic_mask = np.zeros_like(mask, dtype=np.int64)
            
            # 应用数据增强
            if self.transform:
                # albumentations expects uint8 image and mask
                transformed = self.transform(
                    image=image,
                    mask=semantic_mask
                )
                if transformed is None:
                    logger.error(f"Transform returned None for {sample.image_path}")
                    raise ValueError(f"Transform returned None")
                
                image = transformed.get('image')
                semantic_mask = transformed.get('mask')
                
                if image is None or semantic_mask is None:
                    logger.error(f"Transform output missing image or mask: {sample.image_path}")
                    raise ValueError(f"Transform output invalid")
            else:
                # 手动转换为tensor
                image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
                semantic_mask = torch.from_numpy(semantic_mask).long()
            
            # 构建返回字典
            result = {
                'image': image,
                'mask': semantic_mask,
                'label': category_id,
                'sample_info': {
                    'image_path': str(sample.image_path),
                    'mask_path': str(sample.mask_path) if sample.mask_path else None,
                    'dataset_name': sample.dataset_name,
                    'category_name': category_name,
                    'is_defect': sample.is_defect,
                }
            }
            
            # 验证返回值
            if result is None or result.get('image') is None or result.get('mask') is None:
                logger.error(f"Final result is invalid for idx {idx}")
                raise ValueError(f"Final result is invalid")
            
            return result
            
        except Exception as e:
            logger.error(f"Error loading sample {idx}: {e}")
            logger.error(f"Sample info: {self.samples[idx] if idx < len(self.samples) else 'idx out of range'}")
            raise
    
    def get_class_weights(self, num_classes: int) -> torch.Tensor:
        """计算类别权重(用于平衡损失函数)
        
        Args:
            num_classes: 类别总数
            
        Returns:
            类别权重tensor
        """
        # 统计每个类别的样本数
        class_counts = np.zeros(num_classes, dtype=np.float32)
        
        for cat_id, count in self.class_distribution.items():
            if cat_id < num_classes:
                class_counts[cat_id] = count
        
        # 避免除零
        class_counts = np.maximum(class_counts, 1)
        
        # 计算权重: 总数 / (类别数 * 类别样本数)
        total = class_counts.sum()
        weights = total / (num_classes * class_counts)
        
        # 归一化
        weights = weights / weights.sum() * num_classes
        
        return torch.from_numpy(weights).float()
    
    def print_class_distribution(self):
        """打印类别分布"""
        print("\n" + "="*60)
        print(f"Class Distribution ({self.split} split)")
        print("="*60)
        
        total = sum(self.class_distribution.values())
        
        for cat_id, count in sorted(self.class_distribution.items()):
            if self.category_mapper:
                cat_names = self.category_mapper.get_category_names()
                if cat_id < len(cat_names):
                    cat_name = cat_names[cat_id]
                else:
                    cat_name = f"unknown_{cat_id}"
            else:
                cat_name = "background" if cat_id == 0 else f"class_{cat_id}"
            
            percentage = (count / total) * 100 if total > 0 else 0
            print(f"  {cat_id:3d} {cat_name:30s}: {count:6d} ({percentage:5.2f}%)")
        
        print(f"\nTotal: {total}")
        print("="*60 + "\n")


def test_dataset():
    """测试数据集加载"""
    import sys
    from .transforms import get_train_transforms, get_val_transforms
    
    # 配置路径
    config_dir = Path(__file__).parent.parent / "config"
    mapping_config = config_dir / "dataset_mapping.yaml"
    
    if not mapping_config.exists():
        print(f"Config file not found: {mapping_config}")
        sys.exit(1)
    
    # 创建类别映射器
    category_mapper = CategoryMapper(str(mapping_config), mode="standard")
    category_mapper.print_statistics()
    
    # 数据集路径
    data_roots = [
        "/path/to/Generation",
        "/path/to/research_data_2_processed",
    ]
    
    # 创建训练数据集
    print("\nCreating training dataset...")
    train_transform = get_train_transforms(image_size=(512, 512))
    
    train_dataset = AnomalySegmentationDataset(
        data_roots=data_roots,
        dataset_names=["mvtec-ad"],  # 仅测试mvtec-ad
        category_mapper=category_mapper,
        transform=train_transform,
        split="train"
    )
    
    # 打印类别分布
    train_dataset.print_class_distribution()
    
    # 测试加载样本
    print("\nTesting sample loading...")
    for i in range(min(3, len(train_dataset))):
        sample = train_dataset[i]
        print(f"\nSample {i}:")
        print(f"  Image shape: {sample['image'].shape}")
        print(f"  Mask shape: {sample['mask'].shape}")
        print(f"  Label: {sample['label']}")
        print(f"  Category: {sample['sample_info']['category_name']}")
        print(f"  Dataset: {sample['sample_info']['dataset_name']}")
        print(f"  Is defect: {sample['sample_info']['is_defect']}")
        print(f"  Image path: {sample['sample_info']['image_path']}")
        print(f"  Unique mask values: {torch.unique(sample['mask'])}")
    
    # 计算类别权重
    print("\nClass weights:")
    num_classes = category_mapper.get_num_classes()
    weights = train_dataset.get_class_weights(num_classes)
    print(f"  Shape: {weights.shape}")
    print(f"  Values: {weights[:10]}")  # 打印前10个


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    test_dataset()
