"""数据集扫描器 - 递归扫描多数据集目录,构建图像-mask配对索引"""

import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

logger = logging.getLogger(__name__)


def _default_dataset_stats():
    """创建默认的数据集统计字典（用于defaultdict，避免lambda导致pickle问题）"""
    return {'defect': 0, 'normal': 0}


@dataclass
class ImageSample:
    """图像样本数据结构"""
    image_path: Path  # 图像路径
    mask_path: Optional[Path]  # mask路径(可能为None,背景类无mask)
    dataset_name: str  # 数据集名称
    is_defect: bool  # 是否为缺陷图像(False表示背景类)
    
    def __repr__(self):
        return f"ImageSample(dataset={self.dataset_name}, is_defect={self.is_defect}, image={self.image_path.name})"


class DatasetScanner:
    """数据集扫描器
    
    扫描多个数据集目录,构建图像和mask的配对索引
    支持多种图像格式和目录结构
    """
    
    # 支持的图像格式
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP'}
    
    # 缺陷图像目录名
    DEFECT_DIRS = {'NG', 'defect', 'anomaly', 'abnormal'}
    
    # 正常图像目录名(背景类)
    NORMAL_DIRS = {'inpainting_result', 'OK', 'good', 'normal', 'background'}
    
    # Mask目录名
    MASK_DIRS = {'refined_mask', 'mask', 'ground_truth', 'gt'}
    
    # 忽略的目录
    IGNORE_DIRS = {'__pycache__', '.git', 'checkpoints', 'logs', '.ipynb_checkpoints'}
    
    def __init__(self, data_roots: List[str], dataset_names: List[str] = None, exclude_datasets: List[str] = None, require_sft_gen: bool = False):
        """初始化数据集扫描器
        
        Args:
            data_roots: 数据集根目录列表
            dataset_names: 要扫描的数据集名称列表(None表示扫描所有)
            exclude_datasets: 要排除的数据集名称列表
            require_sft_gen: 是否只扫描包含SFT_Gen子目录的数据集
        """
        self.data_roots = [Path(root) for root in data_roots]
        self.dataset_names = dataset_names
        self.exclude_datasets = {
            name.lower().replace("_", "-") for name in (exclude_datasets or [])
        }
        self.require_sft_gen = require_sft_gen
        
        # 样本列表
        self.samples: List[ImageSample] = []
        
        # 统计信息
        self.stats = {
            'total_images': 0,
            'defect_images': 0,
            'normal_images': 0,
            'paired_masks': 0,
            'missing_masks': 0,
            'datasets': defaultdict(_default_dataset_stats),
        }
        
        if self.require_sft_gen:
            logger.info(f"DatasetScanner initialized with {len(self.data_roots)} root directories (requiring SFT_Gen subdirectory)")
        elif self.exclude_datasets:
            logger.info(f"DatasetScanner initialized with {len(self.data_roots)} root directories, excluding: {self.exclude_datasets}")
        else:
            logger.info(f"DatasetScanner initialized with {len(self.data_roots)} root directories")
    
    def _is_image_file(self, file_path: Path) -> bool:
        """判断是否为图像文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            是否为图像文件
        """
        return file_path.suffix in self.IMAGE_EXTENSIONS
    
    def _is_mask_file(self, file_path: Path) -> bool:
        """判断是否为mask文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            是否为mask文件
        """
        # mask文件通常包含"mask"关键词
        name_lower = file_path.stem.lower()
        return '_mask' in name_lower or 'mask_' in name_lower or name_lower.endswith('mask')
    
    def _find_mask_for_image(self, image_path: Path, mask_dirs: List[Path]) -> Optional[Path]:
        """为图像查找对应的mask
        
        Args:
            image_path: 图像路径
            mask_dirs: mask目录列表
            
        Returns:
            mask路径或None
        """
        # 获取图像文件名(不含扩展名)
        image_stem = image_path.stem
        
        # 可能的mask文件名模式
        mask_patterns = [
            f"{image_stem}_mask",
            f"{image_stem}_gt",
            f"mask_{image_stem}",
            f"{image_stem}",  # 同名但在mask目录下
        ]
        
        # 在所有mask目录中搜索
        for mask_dir in mask_dirs:
            if not mask_dir.exists():
                continue
            
            for pattern in mask_patterns:
                for ext in self.IMAGE_EXTENSIONS:
                    mask_path = mask_dir / f"{pattern}{ext}"
                    if mask_path.exists():
                        return mask_path
        
        return None
    
    def _scan_dataset_directory(self, dataset_path: Path, dataset_name: str) -> List[ImageSample]:
        """扫描单个数据集目录
        
        Args:
            dataset_path: 数据集路径
            dataset_name: 数据集名称
            
        Returns:
            样本列表
        """
        samples = []
        
        # 查找train目录
        train_dir = dataset_path / "train"
        if not train_dir.exists():
            logger.warning(f"Train directory not found: {train_dir}")
            return samples
        
        # 查找所有可能的mask目录
        mask_dirs = []
        for mask_dir_name in self.MASK_DIRS:
            mask_dir = train_dir / mask_dir_name
            if mask_dir.exists():
                mask_dirs.append(mask_dir)
        
        logger.info(f"Found {len(mask_dirs)} mask directories for {dataset_name}")
        
        # 扫描缺陷图像
        for defect_dir_name in self.DEFECT_DIRS:
            defect_dir = train_dir / defect_dir_name
            if not defect_dir.exists():
                continue
            
            logger.info(f"Scanning defect directory: {defect_dir}")
            
            # ⭐ 优化：使用glob限制扫描深度，避免深度递归
            # 支持的图像格式
            image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
            
            for pattern in image_patterns:
                # 使用rglob递归查找，但限制深度
                for image_path in defect_dir.rglob(pattern):
                    if not image_path.is_file():
                        continue
                    
                    # 跳过mask文件本身
                    if self._is_mask_file(image_path):
                        continue
                    
                    # 查找对应的mask
                    mask_path = self._find_mask_for_image(image_path, mask_dirs)
                    
                    # 创建样本
                    sample = ImageSample(
                        image_path=image_path,
                        mask_path=mask_path,
                        dataset_name=dataset_name,
                        is_defect=True
                    )
                    samples.append(sample)
                    
                    # 更新统计
                    self.stats['defect_images'] += 1
                    self.stats['datasets'][dataset_name]['defect'] += 1
                    
                    if mask_path:
                        self.stats['paired_masks'] += 1
                    else:
                        self.stats['missing_masks'] += 1
                        logger.debug(f"No mask found for: {image_path.name}")
        
        # 扫描正常图像(背景类)
        for normal_dir_name in self.NORMAL_DIRS:
            normal_dir = train_dir / normal_dir_name
            if not normal_dir.exists():
                continue
            
            logger.info(f"Scanning normal directory: {normal_dir}")
            
            # ⭐ 优化：使用glob限制扫描深度，避免深度递归
            image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
            
            for pattern in image_patterns:
                for image_path in normal_dir.rglob(pattern):
                    if not image_path.is_file():
                        continue
                    
                    # 正常图像没有mask
                    sample = ImageSample(
                        image_path=image_path,
                        mask_path=None,
                        dataset_name=dataset_name,
                        is_defect=False
                    )
                    samples.append(sample)
                    
                    # 更新统计
                    self.stats['normal_images'] += 1
                    self.stats['datasets'][dataset_name]['normal'] += 1
        
        return samples
    
    def scan(self) -> List[ImageSample]:
        """扫描所有数据集
        
        Returns:
            所有样本列表
        """
        import time
        self.samples = []
        
        for data_root in self.data_roots:
            if not data_root.exists():
                logger.warning(f"Data root not found: {data_root}")
                continue
            
            logger.info(f"Scanning data root: {data_root}")
            
            # 查找所有数据集目录
            for dataset_dir in data_root.iterdir():
                if not dataset_dir.is_dir():
                    continue
                
                if dataset_dir.name in self.IGNORE_DIRS:
                    continue
                
                dataset_name = dataset_dir.name
                
                # 如果要求必须有SFT_Gen子目录，检查是否存在
                if self.require_sft_gen:
                    sft_gen_dir = dataset_dir / "SFT_Gen"
                    if not sft_gen_dir.exists() or not sft_gen_dir.is_dir():
                        logger.info(f"Skipping dataset without SFT_Gen: {dataset_name}")
                        continue
                
                # 检查是否在排除列表中
                if dataset_name.lower().replace("_", "-") in self.exclude_datasets:
                    logger.info(f"Skipping excluded dataset: {dataset_name}")
                    continue
                
                # 如果指定了数据集名称列表,则只扫描指定的数据集
                if self.dataset_names and dataset_name not in self.dataset_names:
                    continue
                
                logger.info(f"Processing dataset: {dataset_name}")
                start_time = time.time()
                
                # 扫描数据集
                dataset_samples = self._scan_dataset_directory(dataset_dir, dataset_name)
                self.samples.extend(dataset_samples)
                
                elapsed = time.time() - start_time
                logger.info(f"  Found {len(dataset_samples)} samples in {dataset_name} (took {elapsed:.2f}s)")
        
        # 更新总计
        self.stats['total_images'] = len(self.samples)
        
        logger.info(f"Scan completed: {self.stats['total_images']} total images")
        
        return self.samples
    
    def get_samples(self) -> List[ImageSample]:
        """获取所有样本
        
        Returns:
            样本列表
        """
        if not self.samples:
            logger.warning("No samples found. Did you call scan()?")
        return self.samples
    
    def filter_by_dataset(self, dataset_name: str) -> List[ImageSample]:
        """按数据集名称筛选样本
        
        Args:
            dataset_name: 数据集名称
            
        Returns:
            筛选后的样本列表
        """
        return [s for s in self.samples if s.dataset_name == dataset_name]
    
    def filter_by_type(self, is_defect: bool) -> List[ImageSample]:
        """按类型筛选样本
        
        Args:
            is_defect: True筛选缺陷图像,False筛选正常图像
            
        Returns:
            筛选后的样本列表
        """
        return [s for s in self.samples if s.is_defect == is_defect]
    
    def print_statistics(self):
        """打印统计信息"""
        print("\n" + "="*60)
        print("Dataset Scanner Statistics")
        print("="*60)
        print(f"Total images:   {self.stats['total_images']}")
        print(f"  Defect:       {self.stats['defect_images']}")
        print(f"  Normal:       {self.stats['normal_images']}")
        print(f"Paired masks:   {self.stats['paired_masks']}")
        print(f"Missing masks:  {self.stats['missing_masks']}")
        
        print("\nPer-dataset statistics:")
        for dataset_name, counts in sorted(self.stats['datasets'].items()):
            total = counts['defect'] + counts['normal']
            print(f"  {dataset_name:30s}: {total:5d} images (Defect: {counts['defect']:4d}, Normal: {counts['normal']:4d})")
        
        print("="*60 + "\n")


def test_dataset_scanner():
    """测试数据集扫描器"""
    import sys
    
    # 测试路径
    data_roots = [
        "/path/to/Generation",
        "/path/to/research_data_2_processed",
    ]
    
    # 创建扫描器
    scanner = DatasetScanner(
        data_roots=data_roots,
        dataset_names=["mvtec-ad"]  # 仅测试mvtec-ad
    )
    
    # 扫描
    print("Starting scan...")
    samples = scanner.scan()
    
    # 打印统计
    scanner.print_statistics()
    
    # 打印样本示例
    print("Sample examples:")
    for i, sample in enumerate(samples[:10]):
        print(f"{i+1}. {sample}")
    
    if len(samples) > 10:
        print(f"... and {len(samples) - 10} more samples")


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    test_dataset_scanner()
