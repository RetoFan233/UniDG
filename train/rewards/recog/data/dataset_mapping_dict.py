"""
数据集类别映射 - 直接从insert-anything/scripts/dataset_mapping.py导入
文件名格式: dataset-defect-number.ext (横线分隔)
映射后共28个标准类别
"""
from .dataset_mapping import dataset_mapping

# 28个标准类别(按字母排序)
# 注意: "good" 在原始映射中存在,但在训练时会被映射为背景类(ID=0)
STANDARD_CATEGORIES = [
    "background",      # 0 - 背景类 (包含正常图像和映射为"good"的样本)
    "abrasion",        # 1
    "black spot",      # 2
    "breakage",        # 3
    "bright line",     # 4
    "bruise",          # 5
    "bubble",          # 6
    "combined",        # 7
    "deformation",     # 8
    "dehiscence",      # 9
    "dirt",            # 10
    "discoloration",   # 11
    "fold",            # 12
    "foreign matter",  # 13
    "glue",            # 14
    "graze",           # 15  # 原ID=16,因为移除了good
    "hole",            # 16  # 原ID=17
    "indentation",     # 17  # 原ID=18
    "knife grain",     # 18  # 原ID=19
    "misprint",        # 19  # 原ID=20
    "missing",         # 20  # 原ID=21
    "raised",          # 21  # 原ID=22
    "rust",            # 22  # 原ID=23
    "scraped",         # 23  # 原ID=24
    "scratch",         # 24  # 原ID=25
    "unclear",         # 25  # 原ID=26
    "watermark",       # 26  # 原ID=27
    "wrinkle",         # 27  # 原ID=28
]

# 创建类别名到ID的映射
CATEGORY_TO_ID = {cat: i for i, cat in enumerate(STANDARD_CATEGORIES)}

# 导出数据集映射字典
DATASET_MAPPING = dataset_mapping

def get_num_classes():
    """返回类别总数(包括背景)
    
    Returns:
        28: 1个背景类 + 27个有效缺陷类 (good已合并到background)
    """
    return len(STANDARD_CATEGORIES)

def get_category_name(category_id):
    """根据ID获取类别名"""
    if 0 <= category_id < len(STANDARD_CATEGORIES):
        return STANDARD_CATEGORIES[category_id]
    return "unknown"

def get_category_id(category_name):
    """根据类别名获取ID"""
    return CATEGORY_TO_ID.get(category_name, -1)
