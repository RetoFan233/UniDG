"""
类别映射器 - 与 insert-anything/scripts/analyze_defect_mapping.py 完全一致
将数据集特定的缺陷名映射到28个标准类别
"""
import os
import sys
import logging
from typing import Optional, Tuple

# 处理相对导入
try:
    from .dataset_mapping_dict import DATASET_MAPPING, CATEGORY_TO_ID, get_num_classes, get_category_name
except ImportError:
    from dataset_mapping_dict import DATASET_MAPPING, CATEGORY_TO_ID, get_num_classes, get_category_name

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CategoryMapper:
    """类别映射器 - 实现与原始脚本一致的映射逻辑"""
    
    def __init__(self):
        self.dataset_mapping = DATASET_MAPPING
        self.category_to_id = CATEGORY_TO_ID
        self.num_classes = get_num_classes()
        
        logger.info(f"CategoryMapper initialized with {self.num_classes} classes (including background)")
        logger.info(f"Loaded {len(self.dataset_mapping)} datasets")
    
    def extract_defect_name(self, filename: str, dataset_name: str) -> Optional[str]:
        """
        从文件名中提取原始缺陷名 - 与analyze_defect_mapping.py一致
        
        文件名格式: dataset-defect-number.ext (横线分隔)
        
        Args:
            filename: 图像文件名
            dataset_name: 数据集名称
            
        Returns:
            原始缺陷名,如果无法提取则返回None
        """
        # 移除_mask.png后缀
        if filename.endswith('_mask.png'):
            filename = filename[:-9]
        elif '.' in filename:
            # 移除扩展名
            filename = filename.rsplit('.', 1)[0]
        
        # 按横线分割
        parts = filename.split('-')
        
        # 特殊处理: Texture-AD的第一位是标签
        if dataset_name == "Texture-AD":
            if len(parts) >= 1:
                return parts[0]
            return None
        
        # 特殊处理: ContinualAD中的Glasses-case-hole类型
        if dataset_name == "ContinualAD" and len(parts) >= 3:
            # 检查是否是特殊格式(如Glasses-case-hole-0001)
            if parts[0] == "Glasses" and parts[1] == "case":
                # 第三项是缺陷名
                return parts[2]
        
        # 标准处理: 第二项是缺陷名
        if len(parts) >= 2:
            return parts[1]
        
        return None
    
    def map_to_standard_category(
        self, 
        filename: str, 
        dataset_name: str,
        is_background: bool = False
    ) -> int:
        """
        将文件名映射到标准类别ID
        
        Args:
            filename: 文件名
            dataset_name: 数据集名称
            is_background: 是否为背景图像
            
        Returns:
            标准类别ID (0表示背景, 1-28表示各种缺陷)
        """
        # 背景类直接返回0
        if is_background:
            return 0
        
        # 检查数据集是否在映射表中
        if dataset_name not in self.dataset_mapping:
            logger.warning(f"Dataset {dataset_name} not in mapping table, treating as background")
            return 0
        
        mapping = self.dataset_mapping[dataset_name]
        
        # 检查是否是"any"类型的映射(所有文件都映射到同一类别)
        is_any_mapping = len(mapping) == 1 and "any" in mapping
        
        if is_any_mapping:
            # 对于"any"类型,所有文件都映射到同一类别
            mapped_defect = mapping["any"]
        else:
            # 提取原始缺陷名
            original_defect = self.extract_defect_name(filename, dataset_name)
            
            if original_defect is None:
                logger.warning(f"Cannot extract defect name from {filename} in {dataset_name}")
                return 0
            
            # 查找映射后的缺陷名
            if original_defect not in mapping:
                logger.warning(f"Defect {original_defect} not found in {dataset_name} mapping")
                return 0
            
            mapped_defect = mapping[original_defect]
        
        # 将映射后的缺陷名转换为ID
        if mapped_defect == "good":
            # "good"类别视为背景
            return 0
        
        category_id = self.category_to_id.get(mapped_defect, -1)
        
        if category_id == -1:
            logger.warning(f"Mapped defect {mapped_defect} not in standard categories")
            return 0
        
        return category_id
    
    def is_background_dir(self, dir_name: str) -> bool:
        """判断目录是否为背景图像目录"""
        background_dirs = ["inpainting_result", "OK", "good", "normal"]
        return dir_name in background_dirs
    
    def get_category_id(
        self, 
        image_path, 
        dataset_name: str,
        is_background: bool = False
    ) -> Tuple[int, str]:
        """
        获取类别ID和名称
        
        Args:
            image_path: 图像路径（可以是str、Path对象或文件名）
            dataset_name: 数据集名称
            is_background: 是否为背景图像
            
        Returns:
            (category_id, category_name) 元组
        """
        # 转换为字符串（支持Path对象）
        image_path_str = str(image_path)
        
        # 提取文件名
        if os.path.sep in image_path_str:
            filename = os.path.basename(image_path_str)
        else:
            filename = image_path_str
        
        # 获取类别ID
        category_id = self.map_to_standard_category(filename, dataset_name, is_background)
        
        # 获取类别名称
        category_name = get_category_name(category_id)
        
        return category_id, category_name
    
    def get_category_names(self) -> list:
        """
        获取所有标准类别名称列表
        
        Returns:
            类别名称列表，索引对应类别ID
        """
        return [get_category_name(i) for i in range(self.num_classes)]
    
    def get_num_classes(self) -> int:
        """返回类别总数（包括背景）"""
        return self.num_classes


# 用于测试的主函数
if __name__ == "__main__":
    mapper = CategoryMapper()
    
    # 测试用例
    test_cases = [
        # MVTec-AD
        ("bottle-broken_large-000.png", "mvtec-ad", False),
        ("carpet-color-001.jpg", "mvtec-ad", False),
        ("leather-color-005.png", "mvtec-ad", False),
        
        # RealIAD (横线格式)
        ("dataset-AK-0001.jpg", "RealIAD", False),
        ("dataset-CH-0002.png", "RealIAD", False),
        
        # Texture-AD (第一位是标签)
        ("1-something-0001.png", "Texture-AD", False),
        ("4-something-0002.jpg", "Texture-AD", False),
        
        # ContinualAD 特殊格式
        ("Glasses-case-hole-0001.jpg", "ContinualAD", False),
        
        # 背景图像
        ("anything-123.png", "mvtec-ad", True),
    ]
    
    print("\n" + "="*80)
    print("Category Mapping Test Results")
    print("="*80)
    
    for filename, dataset, is_bg in test_cases:
        defect_name = mapper.extract_defect_name(filename, dataset)
        category_id = mapper.map_to_standard_category(filename, dataset, is_bg)
        category_name = get_category_name(category_id)
        
        print(f"\nFile: {filename}")
        print(f"  Dataset: {dataset}")
        print(f"  Extracted defect: {defect_name}")
        print(f"  Category ID: {category_id}")
        print(f"  Category name: {category_name}")
    
    print("\n" + "="*80)
    print(f"Total classes: {mapper.num_classes}")
    print("="*80)
