"""自定义collate函数，处理数据加载中的特殊情况"""

import torch
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


def custom_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    自定义collate函数，过滤掉None样本并提供详细错误信息
    
    Args:
        batch: 样本列表
        
    Returns:
        批次数据字典
    """
    # 过滤掉None样本
    valid_batch = []
    for i, item in enumerate(batch):
        if item is None:
            logger.warning(f"Batch item {i} is None, skipping")
            continue
        
        # 检查必需字段
        if 'image' not in item or item['image'] is None:
            logger.warning(f"Batch item {i} missing 'image', skipping")
            continue
        
        if 'mask' not in item or item['mask'] is None:
            logger.warning(f"Batch item {i} missing 'mask', skipping")
            continue
        
        if 'label' not in item or item['label'] is None:
            logger.warning(f"Batch item {i} missing 'label', skipping")
            continue
        
        valid_batch.append(item)
    
    # 如果所有样本都无效，抛出错误
    if len(valid_batch) == 0:
        raise ValueError(f"All {len(batch)} samples in batch are invalid!")
    
    # 如果有部分样本无效，记录警告
    if len(valid_batch) < len(batch):
        logger.warning(f"Batch size reduced from {len(batch)} to {len(valid_batch)} due to invalid samples")
    
    # 分离各个字段
    images = torch.stack([item['image'] for item in valid_batch])
    masks = torch.stack([item['mask'] for item in valid_batch])
    labels = torch.tensor([item['label'] for item in valid_batch], dtype=torch.long)
    sample_infos = [item['sample_info'] for item in valid_batch]
    
    return {
        'image': images,
        'mask': masks,
        'label': labels,
        'sample_info': sample_infos
    }
