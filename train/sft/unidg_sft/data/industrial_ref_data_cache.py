import json
import cv2
import random
import logging
from pathlib import Path
from collections import defaultdict
import sys
import os
import pickle
import hashlib
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from tqdm import tqdm
import multiprocessing as mp
import time
#加入当前目录的上一级到sys.path
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from .data_utils import * 
from .base import BaseDataset
import torch
from torch.utils.data import Dataset
import glob
from PIL import Image, ImageEnhance
from PIL.ImageOps import exif_transpose
import numpy as np
from torchvision import transforms
from torchvision.transforms import functional as TF

# from data_utils import generate_random_masks
# from src.data.data_utils import generate_random_masks


logger = logging.getLogger(__name__)

def compute_mask_quality_worker(args):
    """
    并行计算mask质量的工作函数
    """
    mask_path, image_path = args
    try:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return {'area_ratio': 0.0, 'connectivity_score': 0.0}
        
        height, width = mask.shape
        total_pixels = height * width
        
        # 二值化mask
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # 1. 计算mask面积比例
        mask_pixels = np.sum(binary_mask > 0)
        area_ratio = mask_pixels / total_pixels
        
        # 2. 计算连通性评分
        num_labels, _ = cv2.connectedComponents(binary_mask)
        num_components = num_labels - 1  # 减去背景
        
        if num_components == 0:
            connectivity_score = 0.0
        elif num_components == 1:
            connectivity_score = 1.0
        elif num_components <= 3:
            connectivity_score = 0.5
        elif num_components <= 5:
            connectivity_score = 0.0
        elif num_components <= 10:
            connectivity_score = 0.0
        else:
            connectivity_score = 0.0
        
        return {
            'area_ratio': area_ratio,
            'connectivity_score': connectivity_score,
            'mask_path': str(mask_path)
        }
        
    except Exception as e:
        return {
            'area_ratio': 0.0, 
            'connectivity_score': 0.0,
            'mask_path': str(mask_path),
            'error': str(e)
        }

def compute_mask_color_statistics_worker(args):
    """
    并行计算mask区域颜色统计的工作函数
    """
    mask_path, image_path = args
    try:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        
        if mask is None or image is None:
            return {
                'area_ratio': 0.0, 
                'connectivity_score': 0.0,
                'mask_mean_color': [0, 0, 0],
                'mask_std_color': [0, 0, 0]
            }
        
        height, width = mask.shape
        total_pixels = height * width
        
        # 二值化mask
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # 1. 计算mask面积比例
        mask_pixels = np.sum(binary_mask > 0)
        area_ratio = mask_pixels / total_pixels
        
        # 2. 计算连通性评分
        num_labels, _ = cv2.connectedComponents(binary_mask)
        num_components = num_labels - 1  # 减去背景
        
        if num_components == 0:
            connectivity_score = 0.0
        elif num_components == 1:
            connectivity_score = 1.0
        elif num_components <= 3:
            connectivity_score = 0.5
        elif num_components <= 5:
            connectivity_score = 0.0
        elif num_components <= 10:
            connectivity_score = 0.0
        else:
            connectivity_score = 0.0
        
        # 3. 计算mask区域的颜色统计信息
        mask_bool = binary_mask > 0
        if np.any(mask_bool):
            # 提取mask区域的像素值 (BGR格式)
            mask_pixels_bgr = image[mask_bool]
            # 转换为RGB格式
            mask_pixels_rgb = mask_pixels_bgr[:, [2, 1, 0]]  # BGR to RGB
            
            # 计算RGB各通道的均值和标准差
            mask_mean_color = np.mean(mask_pixels_rgb, axis=0).tolist()
            mask_std_color = np.std(mask_pixels_rgb, axis=0).tolist()
        else:
            mask_mean_color = [0, 0, 0]
            mask_std_color = [0, 0, 0]
        
        return {
            'area_ratio': area_ratio,
            'connectivity_score': connectivity_score,
            'mask_path': str(mask_path),
            'mask_mean_color': mask_mean_color,
            'mask_std_color': mask_std_color
        }
        
    except Exception as e:
        return {
            'area_ratio': 0.0, 
            'connectivity_score': 0.0,
            'mask_path': str(mask_path),
            'mask_mean_color': [0, 0, 0],
            'mask_std_color': [0, 0, 0],
            'error': str(e)
        }


class IndustrialRefDataset(BaseDataset):
    """
    优化版本的工业学术数据集，支持交叉采样关系缓存
    """
    
    def __init__(self, 
                 dataset_root=None, 
                 resolution=768, 
                 is_train=True,
                 is_cross_reference=True,
                 is_reference_enhance=True,
                 reference_augmentation_prob=0.3,
                 center_crop=True,
                 random_flip=True,
                 max_samples=None,
                 num_workers=4,
                 quality_sample_ratio=0.3,# 新增参数：质量评估采样比例
                 mask_dir_name="refined_mask",
                 use_cache=True,  # 新增：是否使用缓存
                 force_rebuild_cache=False,# 新增：是否强制重建缓存
                 use_regularization_ok=False):  #表示是否用inpainting的图像作为原始图像对目标图像重建进行正则化惩罚，避免过于目标图像相似的生成结果。
        """
        Args:
            quality_sample_ratio: 质量评估时的采样比例（0.1-1.0），越小越快
            use_cache: 是否使用交叉采样关系缓存
            force_rebuild_cache: 是否强制重建所有缓存
        """
        if not dataset_root:
            raise ValueError("dataset_root is required")
        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.resolution = resolution
        self.size = (self.resolution, self.resolution)
        self.is_train = is_train
        self.is_cross_reference = is_cross_reference
        self.is_reference_enhance = is_reference_enhance
        self.reference_augmentation_prob = reference_augmentation_prob
        self.center_crop = center_crop
        self.random_flip = random_flip
        self.max_samples = max_samples
        self.num_workers = min(num_workers, mp.cpu_count())
        self.quality_sample_ratio = max(0.1, min(1.0, quality_sample_ratio))
        self.mask_dir_name = mask_dir_name
        self.use_cache = use_cache
        self.force_rebuild_cache = force_rebuild_cache
        self.use_regularization_ok = use_regularization_ok
        
        # 缓存质量分数
        self.quality_cache = {}
        
        # 收集样本元数据
        logger.info("Collecting sample metadata...")
        start_time = time.time()
        
        if self.is_cross_reference:
            # 使用缓存机制的交叉采样
            if self.use_cache:
                # self.samples = self._collect_samples_cross_reference_with_cache()
                # self.samples = self._collect_samples()
                self.samples = self._collect_samples() + self._collect_samples_cross_reference_with_cache()
                # self.samples = self._collect_samples() + self._collect_samples_cross_reference_with_cache()
            else:
                self.samples = self._collect_samples() + self._collect_samples_cross_reference_optimized_v2()
        else:
            self.samples = self._collect_samples()
        
        # 应用样本数量限制
        if self.max_samples is not None:
            self.samples = self.samples[:self.max_samples]
        
        end_time = time.time()
        logger.info(f"IndustrialRefDataset initialized with {len(self.samples)} samples in {end_time - start_time:.2f}s")

    def _load_cached_pairs(self, sub_dataset_dir):
        """
        从缓存文件加载交叉采样关系
        
        Args:
            sub_dataset_dir: 子数据集目录路径
            
        Returns:
            dict or None: 缓存的配对关系，如果不存在或无效则返回None
        """
        cache_dir = sub_dataset_dir / "train" / "cross_inference_pairs"
        cache_file = cache_dir / "ci_training_ia.py"
        
        if not cache_file.exists():
            return None
        
        try:
            # 动态导入缓存文件
            import importlib.util
            spec = importlib.util.spec_from_file_location("cached_pairs", cache_file)
            cached_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cached_module)
            
            if hasattr(cached_module, 'file_pairs'):
                logger.info(f"Loaded cached pairs for {sub_dataset_dir.name}: {len(cached_module.file_pairs)} pairs")
                return cached_module.file_pairs
            else:
                logger.warning(f"Cache file {cache_file} does not contain 'file_pairs' variable")
                return None
                
        except Exception as e:
            logger.warning(f"Failed to load cached pairs from {cache_file}: {e}")
            return None

    def _save_cached_pairs(self, sub_dataset_dir, file_pairs):
        """
        保存交叉采样关系到缓存文件
        
        Args:
            sub_dataset_dir: 子数据集目录路径
            file_pairs: 文件配对关系字典 {target_image_name: reference_image_name}
        """
        cache_dir = sub_dataset_dir / "train" / "cross_inference_pairs"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / "ci_training_ia.py"
        
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                f.write("# 交叉参考文件配对关系字典\n")
                f.write("# 格式: {目标文件名: 参考文件名}\n")
                f.write("# 由训练脚本生成，供后续训练/推理直接复用，避免重复计算\n\n")
                f.write("file_pairs = {\n")
                for target_name, ref_name in sorted(file_pairs.items()):
                    f.write(f"    '{target_name}': '{ref_name}',\n")
                f.write("}\n")
            
            logger.info(f"Saved cached pairs for {sub_dataset_dir.name} to {cache_file}: {len(file_pairs)} pairs")
            
        except Exception as e:
            logger.error(f"Failed to save cached pairs to {cache_file}: {e}")

    def _collect_samples_cross_reference_with_cache(self):
        """
        使用缓存机制的交叉采样样本收集
        """
        from collections import defaultdict
        import time
        
        print("🔍 使用缓存机制进行交叉采样收集...")
        final_samples = []
        
        filter_sub_datasets = ["mvtec-ad", "visa", "GoodsAD", "VisionDatasets", "LFSIM", "RobustAD", "AFID", "BTAD", 
                                "Cotton-Fabric", "Crack500", "GAPs", "IPAS", "ISP-AD",
                                "KolektorSDD2", "MTD", "Magnetic-defect", "HWZK", "ShengYi",
                                "TianZhun", "YiJia", "YZ_BOTTLECAP1", "YZ_BOTTLECAP2", "AITEX", "Insulator-Defect-Detection",
                                "Apple2023_Cylinder", "Apple2023_Hemisphere", "BC_Panel", "Bearing", "CangHan", "CNCPAD518",
                                "FCRCAM", "FSKD8X", "GuangTu", "GuangZi", "JPD7X", "JPD8X", "KaiYi", "LGPBZ",
                                "LKMAC", "LZ_LCDGlass", "NaiShi", "NMJ", "PengDing", "RongQi", "ST_iPhone_Camera", "TDRCAM",
                                "TDSIM", "WATCHANO", "XinHe_LiXun", "ZJCJ", "AutoVI", "coffee_leaves", "ContinualAD", "CSDD",
                                "DS-VISION", "MANTA", "MulSen_AD", "NanoTwice", "PD-REAL", "rsdds", "Texture-AD", "RealIAD2"]

        # 按数据集处理
        for sub_dataset_dir in self.dataset_root.iterdir():
            if not sub_dataset_dir.is_dir():
                continue
                
            # 数据集过滤逻辑（与原方法保持一致）
            # if sub_dataset_dir.name in ["visa", "GoodsAD", "LFSIM", "RobustAD", "AFID"]:
            #     continue
            
            if sub_dataset_dir.name in filter_sub_datasets:
                continue
            
            # if sub_dataset_dir.name not in ["mvtec-ad"]:
            #     continue
            
            
            train_path = sub_dataset_dir / "train"
            if not train_path.exists():
                continue
                
            ng_dir = train_path / "NG"
            mask_dir = train_path / self.mask_dir_name
            if not mask_dir.exists():
                mask_dir = train_path / "pesudo_mask"
            if not mask_dir.exists():
                mask_dir = train_path / "refined_mask"
            
            if not all([ng_dir.exists(), mask_dir.exists()]):
                continue
            
            print(f"📂 处理数据集: {sub_dataset_dir.name}")
            
            # 1. 尝试加载缓存
            cached_pairs = None
            if not self.force_rebuild_cache:
                cached_pairs = self._load_cached_pairs(sub_dataset_dir)
            
            # 2. 收集当前数据集的所有有效样本
            valid_samples_dict = {}  # {base_name: sample_info}
            target_patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG", "*.JPEG", "*.BMP"]
            ng_files = []
            for pattern in target_patterns:
                ng_files.extend(ng_dir.glob(pattern))
            
            for ng_path in ng_files:
                base_name = ng_path.stem
                
                # 提取缺陷类别
                if self.mask_dir_name == "refined_mask":
                    defect_category = self._extract_defect_category_enhanced(base_name, dataset_type="acedamic", ng_dir=ng_dir)
                elif self.mask_dir_name == "pesudo_mask":
                    defect_category = self._extract_defect_category_enhanced(base_name, dataset_type="industrial", ng_dir=ng_dir)
                else:
                    continue
                
                if defect_category is None:
                    continue
                
                # 查找mask文件
                mask_path = None
                mask_candidates = [
                    mask_dir / f"{base_name}_mask.png",
                    mask_dir / f"{base_name}.png",
                    mask_dir / f"{base_name}_mask.jpg",
                ]
                
                for candidate in mask_candidates:
                    if candidate.exists():
                        mask_path = candidate
                        break
                
                if mask_path is None:
                    continue
                
                # 存储样本信息
                image_filename = ng_path.name  # 包含扩展名的文件名
                valid_samples_dict[image_filename] = {
                    'ng_image_path': str(ng_path),
                    'mask_path': str(mask_path),
                    'base_name': base_name,
                    'sub_dataset': sub_dataset_dir.name,
                    'defect_category': defect_category,
                    'image_filename': image_filename
                }
            
            if not valid_samples_dict:
                print(f"  ⚠️ 没有找到有效样本，跳过")
                continue
            
            print(f"  📊 找到 {len(valid_samples_dict)} 个有效样本")
            
            # 3. 如果有缓存且有效，直接使用
            if cached_pairs is not None:
                print(f"  ✅ 使用缓存的配对关系: {len(cached_pairs)} 对")
                
                # 验证缓存的有效性
                valid_cached_pairs = {}
                for target_name, ref_name in cached_pairs.items():
                    if target_name in valid_samples_dict and ref_name in valid_samples_dict:
                        valid_cached_pairs[target_name] = ref_name
                    else:
                        print(f"    ⚠️ 缓存中的配对无效: {target_name} -> {ref_name}")
                
                if len(valid_cached_pairs) >= len(valid_samples_dict) * 0.8:  # 80%的缓存有效
                    # 使用缓存构建最终样本
                    for target_name, ref_name in valid_cached_pairs.items():
                        target_sample = valid_samples_dict[target_name]
                        ref_sample = valid_samples_dict[ref_name]
                        
                        final_sample = {
                            'ref_image_path': ref_sample['ng_image_path'],
                            'tar_image_path': target_sample['ng_image_path'],
                            'ref_mask_path': ref_sample['mask_path'],
                            'tar_mask_path': target_sample['mask_path'],
                            'base_name': target_sample['base_name'],
                            'sub_dataset': target_sample['sub_dataset'],
                            'defect_category': target_sample['defect_category'],
                            'reference_base_name': ref_sample['base_name'],
                            'reference_defect_category': ref_sample['defect_category'],
                            'is_self_reference': (target_name == ref_name),
                        }
                        final_samples.append(final_sample)
                    
                    print(f"  ✅ 使用缓存成功，生成 {len(valid_cached_pairs)} 个样本")
                    continue
                else:
                    print(f"  ⚠️ 缓存有效性不足，重新计算配对关系")
            
            # 4. 没有缓存或缓存无效，重新计算配对关系
            print(f"  🔄 重新计算交叉采样关系...")
            
            # 转换为list格式，与optimized_v2保持一致
            valid_samples = list(valid_samples_dict.values())
            
            # 将样本按缺陷类别分组
            category_samples = defaultdict(list)
            for sample_info in valid_samples:
                category_samples[sample_info['defect_category']].append(sample_info)
            
            # 第一步：智能采样和并行计算质量分数
            print(f"    ⚡ 计算质量分数...")
            
            # 按类别进行分层采样
            sampled_for_quality = []
            total_sample_count = max(1, int(len(valid_samples) * self.quality_sample_ratio))
            total_sample_count = min(total_sample_count, len(valid_samples))
            
            # 按类别大小分配采样数量
            category_sizes = {cat: len(samples) for cat, samples in category_samples.items()}
            total_size = sum(category_sizes.values())
            
            for category, samples in category_samples.items():
                category_ratio = len(samples) / total_size
                category_sample_count = max(1, int(total_sample_count * category_ratio))
                category_sample_count = min(category_sample_count, len(samples))
                
                category_sampled = random.sample(samples, category_sample_count)
                sampled_for_quality.extend(category_sampled)
            
            # 并行计算质量分数
            quality_results = {}
            if sampled_for_quality:
                quality_tasks = [(s['mask_path'], s['ng_image_path']) for s in sampled_for_quality]
                
                start_time = time.time()
                # if len(quality_tasks) > 10 and self.num_workers > 1:
                # 使用并行处理
                with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                    future_to_path = {
                        executor.submit(compute_mask_color_statistics_worker, task): task[0] 
                        for task in quality_tasks
                    }
                    
                    for future in tqdm(as_completed(future_to_path), 
                                    total=len(future_to_path), 
                                    desc="    并行计算质量和颜色"):
                        mask_path = future_to_path[future]
                        try:
                            result = future.result()
                            quality_results[result['mask_path']] = result
                        except Exception as e:
                            logger.warning(f"Quality computation failed for {mask_path}: {e}")
                            print(f"Quality computation failed for {mask_path}: {e}")
                            quality_results[mask_path] = {
                                'area_ratio': 0.01, 
                                'connectivity_score': 0.5,
                                'mask_path': mask_path,
                                'mask_mean_color': [128, 128, 128],
                                'mask_std_color': [30, 30, 30]
                            }
                # else:
                #     # 单线程处理
                #     for task in tqdm(quality_tasks, desc="    计算质量和颜色"):
                #         result = compute_mask_color_statistics_worker(task)
                #         quality_results[result['mask_path']] = result
            
            # 第二步：分配质量分数到所有样本
            print(f"    🎯 分配质量分数...")
            
            # 构建分类别的质量统计
            category_stats = defaultdict(lambda: {'area': [], 'connectivity': []})
            
            for sample in sampled_for_quality:
                mask_path = sample['mask_path']
                if mask_path in quality_results:
                    category = sample['defect_category']
                    quality = quality_results[mask_path]
                    category_stats[category]['area'].append(quality['area_ratio'])
                    category_stats[category]['connectivity'].append(quality['connectivity_score'])
            
            # 预计算类别平均值
            category_averages = {}
            for category, stats in category_stats.items():
                if stats['area']:
                    category_averages[category] = {
                        'avg_area': np.mean(stats['area']),
                        'avg_connectivity': np.mean(stats['connectivity'])
                    }
            
            # 全局默认值
            global_avg_area = 0.01
            global_avg_connectivity = 0.5
            
            if category_averages:
                all_areas = [avg['avg_area'] for avg in category_averages.values()]
                all_connectivities = [avg['avg_connectivity'] for avg in category_averages.values()]
                global_avg_area = np.mean(all_areas)
                global_avg_connectivity = np.mean(all_connectivities)
            
            # 为所有样本分配质量分数
            for sample in valid_samples:
                mask_path = sample['mask_path']
                
                if mask_path in quality_results:
                    # 直接使用已计算的质量
                    quality = quality_results[mask_path]
                    sample['mask_area_ratio'] = quality['area_ratio']
                    sample['connectivity_score'] = quality['connectivity_score']
                    sample['mask_mean_color'] = quality.get('mask_mean_color', [128, 128, 128])
                    sample['mask_std_color'] = quality.get('mask_std_color', [30, 30, 30])
                else:
                    # 使用类别平均值或全局平均值
                    category = sample['defect_category']
                    
                    if category in category_averages:
                        avg_data = category_averages[category]
                        sample['mask_area_ratio'] = max(0.001, avg_data['avg_area'] * random.uniform(0.8, 1.2))
                        sample['connectivity_score'] = max(0.1, avg_data['avg_connectivity'] * random.uniform(0.9, 1.1))
                    else:
                        sample['mask_area_ratio'] = max(0.001, global_avg_area * random.uniform(0.8, 1.2))
                        sample['connectivity_score'] = max(0.1, global_avg_connectivity * random.uniform(0.9, 1.1))
                    
                    sample['mask_mean_color'] = [128, 128, 128]
                    sample['mask_std_color'] = [30, 30, 30]
                
                # 计算质量分数
                sample['mask_quality_score'] = self._calculate_simple_quality_score(
                    sample['mask_area_ratio'], sample['connectivity_score']
                )
            
            # 第三步：智能配对逻辑
            print(f"    🔄 智能配对...")
            dataset_pairs = {}  # {target_filename: ref_filename}
            
            for category, category_sample_list in category_samples.items():
                print(f"      处理类别 {category}: {len(category_sample_list)} 样本")
                
                # 过滤高质量候选参考样本
                quality_threshold = 0.2
                high_quality_candidates = [
                    s for s in category_sample_list 
                    if s['mask_quality_score'] >= quality_threshold
                ]
                
                if len(high_quality_candidates) < len(category_sample_list) * 0.3:
                    quality_threshold = 0.1
                    high_quality_candidates = [
                        s for s in category_sample_list 
                        if s['mask_quality_score'] >= quality_threshold
                    ]
                
                if len(high_quality_candidates) < 3:
                    high_quality_candidates = category_sample_list
                
                # 按质量排序
                quality_sorted_candidates = sorted(
                    high_quality_candidates, 
                    key=lambda x: x['mask_quality_score'], 
                    reverse=True
                )
                
                # 为每个样本智能分配参考图像
                for target_sample in category_sample_list:
                    target_filename = target_sample['image_filename']
                    
                    # 选择不同的参考图像
                    reference_candidates = [
                        s for s in quality_sorted_candidates 
                        if s['image_filename'] != target_filename
                    ]
                    
                    if not reference_candidates:
                        # 使用自己作为参考
                        dataset_pairs[target_filename] = target_filename
                    else:
                        # 智能选择最佳参考
                        top_n = min(8, len(reference_candidates))
                        top_candidates = reference_candidates[:top_n]
                        
                        if len(top_candidates) >= 3:
                            selected_reference = self._select_best_reference_with_detailed_analysis(
                                target_sample, top_candidates
                            )
                        else:
                            selected_reference = self._select_best_reference_with_color_similarity(
                                target_sample, top_candidates
                            )
                        
                        dataset_pairs[target_filename] = selected_reference['image_filename']
            
            # 5. 保存新的配对关系到缓存
            if dataset_pairs:
                self._save_cached_pairs(sub_dataset_dir, dataset_pairs)
            
            # 6. 构建最终样本
            for target_filename, ref_filename in dataset_pairs.items():
                target_sample = valid_samples_dict[target_filename]
                ref_sample = valid_samples_dict[ref_filename]
                
                final_sample = {
                    'ref_image_path': ref_sample['ng_image_path'],
                    'tar_image_path': target_sample['ng_image_path'],
                    'ref_mask_path': ref_sample['mask_path'],
                    'tar_mask_path': target_sample['mask_path'],
                    'base_name': target_sample['base_name'],
                    'sub_dataset': target_sample['sub_dataset'],
                    'defect_category': target_sample['defect_category'],
                    'reference_base_name': ref_sample['base_name'],
                    'reference_defect_category': ref_sample['defect_category'],
                    'is_self_reference': (target_filename == ref_filename),
                }
                final_samples.append(final_sample)
            
            print(f"  ✅ 重新计算完成，生成 {len(dataset_pairs)} 个样本")
        
        print(f"🎯 缓存机制交叉采样完成，总计 {len(final_samples)} 个样本")
        return final_samples

    def _extract_defect_category(self, base_name):
        """
        从文件名中提取缺陷类别
        例如：carpet-hole-008 -> carpet-hole
            leather-fold-013 -> leather-fold
            tile-crack-003 -> tile-crack
        
        但是RealIAD数据集的名称如下：
        audiojack-BX-audiojack__0001_NG_BX_C1_20231023111538，其中audiojack为object，BX为defect.所以要特殊处理
        """
        # 处理MVTec-AD风格的命名：object-defect-number
        parts = base_name.split('-')
        
        
        if len(parts) >= 3:
            # 假设格式为：object-defect-number
            # 返回：object-defect
            # if len(parts[1]) == 2: #defect为两位数,是RealIAD数据集的格式, 刚好兼容先前的策略
            object_name = parts[0]
            defect_type = parts[1]
            return f"{object_name}-{defect_type}"
        elif len(parts) == 2:
            # 如果只有两部分，可能是：object-number 或 defect-number
            # 保守处理，返回第一部分
            return parts[0]
        else:
            # 如果格式不符合预期，返回整个base_name
            return base_name
    
    def _extract_defect_category_from_json(self, image_name, ng_dir):
        """
        从JSON标注文件中提取缺陷类别信息
        
        Args:
            image_path: 图像文件路径
            ng_dir: NG图像目录路径
            
        Returns:
            tuple: (product_name, defect_name) 或 None（如果无法提取或缺陷数量>1）
        """
        import json
        
        # 构建对应的JSON标注文件路径
        json_path = ng_dir / f"{image_name}.json"
        
        if not json_path.exists():
            return None
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                annotation_data = json.load(f)
            
            # 检查shapes字段
            shapes = annotation_data.get('shapes', [])
            
            # 如果缺陷数量多于1个，不选择该样本
            if len(shapes) > 1:
                return None
            
            # 如果只有一个缺陷，提取label
            if len(shapes) == 1:
                defect_label = shapes[0].get('label', '')
                if defect_label != "":
                    # 子数据集名就是产品名
                    product_name = ng_dir.parent.parent.name  # train/NG的上级目录名
                    return product_name, defect_label
            
            return None
            
        except (json.JSONDecodeError, KeyError, IOError) as e:
            logger.warning(f"Failed to parse JSON annotation file {json_path}: {e}")
            return None

    def _extract_defect_category_enhanced(self, base_name, dataset_type="acedamic", ng_dir=None):
        """
        增强的缺陷类别提取方法，支持多种数据格式
        
        Args:
            base_name: 图像文件名（不含扩展名）
            image_path: 图像文件路径（可选，用于JSON标注）
            ng_dir: NG图像目录路径（可选，用于JSON标注）
            
        Returns:
            str: 缺陷类别字符串
        """
        # 首先尝试从文件名提取（原有方法）
        if dataset_type == "acedamic":
            defect_category = self._extract_defect_category(base_name)
            return defect_category
        elif dataset_type == "industrial":
            json_result = self._extract_defect_category_from_json(base_name, ng_dir)
            if json_result is not None:
                product_name, defect_name = json_result
                # 返回格式：product_name-defect_name
                return f"{product_name}-{defect_name}"
            else:
                return None
        else:
            raise ValueError(f"Invalid dataset type: {dataset_type}")
        
        # return None

    def _collect_samples_cross_reference_optimized_v2(self):
        """
        高度优化的交叉采样样本收集
        """
        from collections import defaultdict
        import time
        
        # 改为按类别组织样本，而不是按数据集
        category_samples = defaultdict(list)
        
        # 第一步：快速收集所有样本路径并提取类别信息
        print("🔍 第一步：快速扫描所有样本并提取类别信息...")
        all_samples = []
        
        total_files_found = 0
        
        for sub_dataset_dir in self.dataset_root.iterdir():
            if not sub_dataset_dir.is_dir():
                continue
                
            # if sub_dataset_dir.name in ["visa", 'BSData', 'mvtec-ad', 'visa_2']:
            #     continue

            # if sub_dataset_dir.name in ["visa", "mvtec-ad", "GoodsAD", "LFSIM"]:
            #     continue
            if sub_dataset_dir.name in ["visa", "GoodsAD", "LFSIM"]:
                continue
            
            # if sub_dataset_dir.name not in ["RealIAD", "CNCPAD518"]:
            #     continue
            
            train_path = sub_dataset_dir / "train"
            if not train_path.exists():
                continue
                
            ng_dir = train_path / "NG"
            mask_dir = train_path / self.mask_dir_name
            # mask_dir = train_path / "refined_mask"
            if not mask_dir.exists():
                mask_dir = train_path / "pesudo_mask"
            
            if not mask_dir.exists():
                mask_dir = train_path / "refined_mask"
            
            if not all([ng_dir.exists(), mask_dir.exists()]):
                continue
                
            # 批量收集文件
            target_patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG", "*.JPEG", "*.BMP"]
            ng_files = []
            for pattern in target_patterns:
                ng_files.extend(ng_dir.glob(pattern))
            
            total_files_found += len(ng_files)
            
            # 批量处理，减少循环开销
            valid_samples = []
            for ng_path in ng_files:
                base_name = ng_path.stem
                if self.mask_dir_name == "refined_mask":
                    defect_category = self._extract_defect_category_enhanced(base_name, dataset_type="acedamic", ng_dir=ng_dir)
                elif self.mask_dir_name == "pesudo_mask":
                    defect_category = self._extract_defect_category_enhanced(base_name, dataset_type="industrial", ng_dir=ng_dir)
                else:
                    continue
                
                if defect_category is None:
                    continue
                
                # 快速查找mask文件
                mask_path = None
                mask_candidates = [
                    mask_dir / f"{base_name}_mask.png",
                    mask_dir / f"{base_name}.png",
                    mask_dir / f"{base_name}_mask.jpg",
                ]
                
                for candidate in mask_candidates:
                    if candidate.exists():
                        mask_path = candidate
                        break
                
                if mask_path is None:
                    continue
                
                sample_metadata = {
                    'ng_image_path': str(ng_path),
                    'mask_path': str(mask_path),
                    'base_name': base_name,
                    'sub_dataset': sub_dataset_dir.name,
                    'defect_category': defect_category,
                }
                
                valid_samples.append(sample_metadata)
            
            # 批量添加到总列表
            all_samples.extend(valid_samples)
            
            # 批量按类别分组
            for sample in valid_samples:
                category_samples[sample['defect_category']].append(sample)
        
        print(f"📊 扫描完成: 发现 {total_files_found} 个文件, 有效样本 {len(all_samples)} 个")
        print(f"📋 缺陷类别统计:")
        for category, samples in sorted(category_samples.items()):
            print(f"  - {category}: {len(samples)} 样本")
        
        if len(all_samples) == 0:
            print("⚠️ 警告：没有找到有效样本！")
            return []
        
        # 第二步：智能采样和并行计算质量分数
        print(f"⚡ 第二步：智能采样和并行计算质量分数...")
        
        # 按类别进行分层采样，确保每个类别都有代表性
        sampled_for_quality = []
        total_sample_count = max(1, int(len(all_samples) * self.quality_sample_ratio))
        total_sample_count = min(total_sample_count, len(all_samples))
        
        # 按类别大小分配采样数量
        category_sizes = {cat: len(samples) for cat, samples in category_samples.items()}
        total_size = sum(category_sizes.values())
        
        for category, samples in category_samples.items():
            # 每个类别至少采样1个，按比例分配剩余的
            category_ratio = len(samples) / total_size
            category_sample_count = max(1, int(total_sample_count * category_ratio))
            category_sample_count = min(category_sample_count, len(samples))
            
            category_sampled = random.sample(samples, category_sample_count)
            sampled_for_quality.extend(category_sampled)
        
        print(f"📈 分层采样完成: {len(sampled_for_quality)} 个样本")
        
        # 并行计算质量分数
        quality_results = {}
        if sampled_for_quality:
            quality_tasks = [(s['mask_path'], s['ng_image_path']) for s in sampled_for_quality]
            
            start_time = time.time()
            if len(quality_tasks) > 10 and self.num_workers > 1:
                # 使用并行处理
                with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                    future_to_path = {
                        executor.submit(compute_mask_color_statistics_worker, task): task[0] 
                        for task in quality_tasks
                    }
                    
                    for future in tqdm(as_completed(future_to_path), 
                                    total=len(future_to_path), 
                                    desc="并行计算质量和颜色"):
                        mask_path = future_to_path[future]
                        try:
                            result = future.result()
                            quality_results[result['mask_path']] = result
                        except Exception as e:
                            logger.warning(f"Quality computation failed for {mask_path}: {e}")
                            quality_results[mask_path] = {
                                'area_ratio': 0.01, 
                                'connectivity_score': 0.5,
                                'mask_path': mask_path,
                                'mask_mean_color': [128, 128, 128],
                                'mask_std_color': [30, 30, 30]
                            }
            else:
                # 单线程处理（样本数量少时）
                for task in tqdm(quality_tasks, desc="计算质量和颜色"):
                    result = compute_mask_color_statistics_worker(task)
                    quality_results[result['mask_path']] = result
            
            computation_time = time.time() - start_time
            print(f"⏱️ 质量计算完成，耗时: {computation_time:.2f}s")
        
        # 第三步：超高速分配质量分数
        print("🎯 第三步：超高速分配质量分数...")
        start_time = time.time()
        
        # 构建分类别的质量统计
        category_stats = defaultdict(lambda: {'area': [], 'connectivity': []})
        
        # 预处理：按类别收集质量数据
        for sample in sampled_for_quality:
            mask_path = sample['mask_path']
            if mask_path in quality_results:
                category = sample['defect_category']
                quality = quality_results[mask_path]
                category_stats[category]['area'].append(quality['area_ratio'])
                category_stats[category]['connectivity'].append(quality['connectivity_score'])
        
        # 预计算类别平均值
        category_averages = {}
        for category, stats in category_stats.items():
            if stats['area']:
                category_averages[category] = {
                    'avg_area': np.mean(stats['area']),
                    'avg_connectivity': np.mean(stats['connectivity'])
                }
        
        # 全局默认值（用于没有质量数据的类别）
        global_avg_area = 0.01
        global_avg_connectivity = 0.5
        
        if category_averages:
            all_areas = [avg['avg_area'] for avg in category_averages.values()]
            all_connectivities = [avg['avg_connectivity'] for avg in category_averages.values()]
            global_avg_area = np.mean(all_areas)
            global_avg_connectivity = np.mean(all_connectivities)
        
        # 超快速分配
        quality_lookup = quality_results  # 直接引用，避免复制
        
        for sample in all_samples:
            mask_path = sample['mask_path']
            
            if mask_path in quality_lookup:
                # 直接使用已计算的质量
                quality = quality_lookup[mask_path]
                sample['mask_area_ratio'] = quality['area_ratio']
                sample['connectivity_score'] = quality['connectivity_score']
                sample['mask_mean_color'] = quality.get('mask_mean_color', [128, 128, 128])
                sample['mask_std_color'] = quality.get('mask_std_color', [30, 30, 30])
            else:
                # 使用类别平均值或全局平均值
                category = sample['defect_category']
                
                if category in category_averages:
                    avg_data = category_averages[category]
                    sample['mask_area_ratio'] = max(0.001, avg_data['avg_area'] * random.uniform(0.8, 1.2))
                    sample['connectivity_score'] = max(0.1, avg_data['avg_connectivity'] * random.uniform(0.9, 1.1))
                else:
                    sample['mask_area_ratio'] = max(0.001, global_avg_area * random.uniform(0.8, 1.2))
                    sample['connectivity_score'] = max(0.1, global_avg_connectivity * random.uniform(0.9, 1.1))
                
                # 为没有颜色数据的样本设置默认颜色信息
                sample['mask_mean_color'] = [128, 128, 128]  # 中性灰色
                sample['mask_std_color'] = [30, 30, 30]      # 中等标准差
            
            # 快速计算质量分数
            sample['mask_quality_score'] = self._calculate_simple_quality_score(
                sample['mask_area_ratio'], sample['connectivity_score']
            )
        
        assignment_time = time.time() - start_time
        print(f"⚡ 质量分数分配完成，耗时: {assignment_time:.2f}s")
        
        # 第四步：按类别内进行交叉采样分配
        print("🔄 第四步：类别内交叉采样分配...")
        final_samples = []
        
        for category, category_sample_list in category_samples.items():
            print(f"处理类别 {category}: {len(category_sample_list)} 样本")
            
            # 过滤掉质量太低的样本作为候选参考
            quality_threshold = 0.2
            high_quality_candidates = [
                s for s in category_sample_list 
                if s['mask_quality_score'] >= quality_threshold
            ]
            
            # 如果高质量候选太少，降低标准
            if len(high_quality_candidates) < len(category_sample_list) * 0.3:
                quality_threshold = 0.1
                high_quality_candidates = [
                    s for s in category_sample_list 
                    if s['mask_quality_score'] >= quality_threshold
                ]
            
            # 如果还是太少，使用所有样本
            if len(high_quality_candidates) < 3:
                high_quality_candidates = category_sample_list
            
            # 按质量排序候选参考样本
            quality_sorted_candidates = sorted(
                high_quality_candidates, 
                key=lambda x: x['mask_quality_score'], 
                reverse=True
            )
            
            # 修改类内交叉采样分配部分
            # 为该类别的每个样本分配参考图像
            for target_sample in category_sample_list:
                # 在同类别内选择不同的参考图像
                reference_candidates = [
                    s for s in quality_sorted_candidates 
                    if s['base_name'] != target_sample['base_name']
                ]
                
                if not reference_candidates:
                    # 如果没有其他同类别样本，使用自己作为参考
                    selected_reference = target_sample
                    is_self_reference = True
                else:
                    # 使用增强的参考选择方法（包含面积相似性）
                    top_n = min(8, len(reference_candidates))  # 增加到前8个候选者
                    top_candidates = reference_candidates[:top_n]
                    
                    # 选择参考选择策略
                    if len(top_candidates) >= 3:
                        # 如果候选者足够多，使用详细分析
                        selected_reference = self._select_best_reference_with_detailed_analysis(
                            target_sample, top_candidates
                        )
                    else:
                        # 候选者较少，使用快速方法
                        selected_reference = self._select_best_reference_with_color_similarity(
                            target_sample, top_candidates
                        )
                    
                    is_self_reference = False
                
                # 构建最终样本（添加面积相似性信息）
                area_similarity_score = 1.0 if is_self_reference else self._calculate_area_similarity_score(
                    target_sample.get('mask_area_ratio', 0.01),
                    selected_reference.get('mask_area_ratio', 0.01)
                )
                
                final_sample = {
                    'ref_image_path': selected_reference['ng_image_path'],
                    'tar_image_path': target_sample['ng_image_path'],
                    'ref_mask_path': selected_reference['mask_path'],
                    'tar_mask_path': target_sample['mask_path'],
                    'base_name': target_sample['base_name'],
                    'sub_dataset': target_sample['sub_dataset'],
                    'defect_category': target_sample['defect_category'],
                    'reference_base_name': selected_reference['base_name'],
                    'reference_defect_category': selected_reference['defect_category'],
                    'is_self_reference': is_self_reference,
                    'area_similarity_score': area_similarity_score,  # 新增
                    'target_area_ratio': target_sample.get('mask_area_ratio', 0.01),  # 新增
                    'reference_area_ratio': selected_reference.get('mask_area_ratio', 0.01),  # 新增
                }
                final_samples.append(final_sample)
        
        # 统计交叉采样效果
        cross_ref_count = sum(1 for s in final_samples if not s['is_self_reference'])
        same_category_count = sum(1 for s in final_samples 
                                if s['defect_category'] == s['reference_defect_category'])
        
        print(f"✅ 完成！生成 {len(final_samples)} 个样本")
        print(f"📊 交叉采样统计:")
        print(f"  - 交叉引用样本: {cross_ref_count} ({cross_ref_count/len(final_samples)*100:.1f}%)")
        print(f"  - 同类别匹配: {same_category_count} ({same_category_count/len(final_samples)*100:.1f}%)")
        
        return final_samples
    
    
    def _calculate_simple_quality_score(self, area_ratio, connectivity_score):
        """简化的质量分数计算"""
        # 面积分数
        if 0.005 <= area_ratio <= 0.01:
            area_score = 1.0
        elif 0.01 < area_ratio <= 0.05:
            area_score = 0.7
        elif 0.001 <= area_ratio < 0.005:
            area_score = 0.5
        else:
            area_score = 0.1
        
        # 综合评分 (简化权重)
        return area_score * 0.4 + connectivity_score * 0.6

    def _select_best_reference_fast(self, target_sample, candidates):
        """
        快速参考图像选择（避免复杂的大小一致性计算）
        """
        # 过滤低质量候选者
        high_quality_candidates = [
            c for c in candidates 
            if c['mask_quality_score'] >= 0.3 and c['mask_area_ratio'] >= 0.005
        ]
        
        if not high_quality_candidates:
            high_quality_candidates = candidates[:min(3, len(candidates))]
        
        # 简化的评分策略
        def calculate_fast_score(candidate):
            score = 0.0
            score += candidate['mask_quality_score'] * 0.7  # 质量分数
            score += random.random() * 0.3  # 随机因子
            return score
        
        best_candidate = max(high_quality_candidates, key=calculate_fast_score)
        return best_candidate

    def _select_best_reference_with_area_similarity(self, target_sample, candidates):
        """
        基于质量和面积相似性选择最佳参考图像
        
        Args:
            target_sample: 目标样本信息
            candidates: 候选参考样本列表
        
        Returns:
            dict: 最佳参考样本
        """
        # 过滤低质量候选者
        high_quality_candidates = [
            c for c in candidates 
            if c['mask_quality_score'] >= 0.3 and c['mask_area_ratio'] >= 0.005
        ]
        
        if not high_quality_candidates:
            high_quality_candidates = candidates[:min(3, len(candidates))]
        
        target_area_ratio = target_sample.get('mask_area_ratio', 0.01)
        
        # 增强的评分策略：质量 + 面积相似性 + 少量随机性
        def calculate_enhanced_score(candidate):
            score = 0.0
            
            # 1. 基础质量分数 (40%)
            quality_score = candidate['mask_quality_score']
            score += quality_score * 0.4
            
            # 2. 面积相似性分数 (50%)
            ref_area_ratio = candidate.get('mask_area_ratio', 0.01)
            area_similarity = self._calculate_area_similarity_score(target_area_ratio, ref_area_ratio)
            score += area_similarity * 0.5
            
            # 3. 随机因子 (10%) - 保持一定的多样性
            score += random.random() * 0.1
            
            return score
        
        # 选择得分最高的候选者
        best_candidate = max(high_quality_candidates, key=calculate_enhanced_score)
        
        return best_candidate
    
    
    def _select_best_reference_with_color_similarity(self, target_sample, candidates):
        """
        基于质量、面积相似性和颜色相似性选择最佳参考图像
        
        Args:
            target_sample: 目标样本信息
            candidates: 候选参考样本列表
        
        Returns:
            dict: 最佳参考样本
        """
        # 过滤低质量候选者
        high_quality_candidates = [
            c for c in candidates 
            if c['mask_quality_score'] >= 0.3 and c['mask_area_ratio'] >= 0.005
        ]
        
        if not high_quality_candidates:
            high_quality_candidates = candidates[:min(3, len(candidates))]
        
        target_area_ratio = target_sample.get('mask_area_ratio', 0.01)
        target_color = target_sample.get('mask_mean_color', [128, 128, 128])
        target_color_std = target_sample.get('mask_std_color', [30, 30, 30])
        
        # 增强的评分策略：质量 + 面积相似性 + 颜色相似性 + 少量随机性
        def calculate_enhanced_score_with_color(candidate):
            score = 0.0
            
            # 1. 基础质量分数 (30%)
            quality_score = candidate['mask_quality_score']
            score += quality_score * 0.3
            
            # 2. 面积相似性分数 (30%)
            ref_area_ratio = candidate.get('mask_area_ratio', 0.01)
            area_similarity = self._calculate_area_similarity_score(target_area_ratio, ref_area_ratio)
            score += area_similarity * 0.3
            
            # 3. 颜色相似性分数 (35%) - 新增且权重最高
            ref_color = candidate.get('mask_mean_color', [128, 128, 128])
            ref_color_std = candidate.get('mask_std_color', [30, 30, 30])
            color_similarity = self._calculate_color_similarity_score(
                target_color, ref_color, target_color_std, ref_color_std
            )
            score += color_similarity * 0.35
            
            # 4. 随机因子 (5%) - 保持一定的多样性
            score += random.random() * 0.05
            
            return score
        
        # 选择得分最高的候选者
        best_candidate = max(high_quality_candidates, key=calculate_enhanced_score_with_color)
        
        return best_candidate

    def _select_best_reference_with_detailed_analysis(self, target_sample, candidates):
        """
        详细的参考图像选择，提供更多分析信息，包含颜色相似性评估
        """
        if not candidates:
            return target_sample
        
        target_area_ratio = target_sample.get('mask_area_ratio', 0.01)
        target_color = target_sample.get('mask_mean_color', [128, 128, 128])
        target_color_std = target_sample.get('mask_std_color', [30, 30, 30])
        
        # 为每个候选者计算详细分数
        candidate_scores = []
        
        for candidate in candidates:
            ref_area_ratio = candidate.get('mask_area_ratio', 0.01)
            ref_color = candidate.get('mask_mean_color', [128, 128, 128])
            ref_color_std = candidate.get('mask_std_color', [30, 30, 30])
            
            # 各项评分
            quality_score = candidate['mask_quality_score']
            area_similarity = self._calculate_area_similarity_score(target_area_ratio, ref_area_ratio)
            connectivity_score = candidate.get('connectivity_score', 0.5)
            
            # 新增：颜色相似性评分
            color_similarity = self._calculate_color_similarity_score(
                target_color, ref_color, target_color_std, ref_color_std
            )
            
            # 综合评分 - 调整权重以包含颜色相似性
            total_score = (
                quality_score * 0.25 +           # 质量权重25%
                area_similarity * 0.25 +         # 面积相似性权重25%
                connectivity_score * 0.15 +      # 连通性权重15%
                color_similarity * 0.35          # 颜色相似性权重35% (最高权重)
            )
            
            candidate_info = {
                'candidate': candidate,
                'quality_score': quality_score,
                'area_similarity': area_similarity,
                'connectivity_score': connectivity_score,
                'color_similarity': color_similarity,  # 新增
                'total_score': total_score,
                'target_area': target_area_ratio,
                'ref_area': ref_area_ratio,
                'area_ratio': min(target_area_ratio, ref_area_ratio) / max(target_area_ratio, ref_area_ratio),
                'target_color': target_color,      # 新增
                'ref_color': ref_color,           # 新增
            }
            
            candidate_scores.append(candidate_info)
        
        # 按总分排序
        candidate_scores.sort(key=lambda x: x['total_score'], reverse=True)
        
        # 返回最佳候选者和详细信息
        best_info = candidate_scores[0]
        
        # 可选：打印详细分析（调试用）
        # if len(candidate_scores) > 1 and random.random() < 0.01:  # 1%概率打印详细信息
        #     print(f"\n📊 参考选择分析 - 目标: {target_sample['base_name']} (面积: {target_area_ratio:.4f}, 颜色: {target_color})")
        #     for i, info in enumerate(candidate_scores[:3]):  # 显示前3个
        #         print(f"  {i+1}. {info['candidate']['base_name']}: "
        #             f"总分={info['total_score']:.3f} "
        #             f"(质量={info['quality_score']:.3f}, "
        #             f"面积相似={info['area_similarity']:.3f}, "
        #             f"颜色相似={info['color_similarity']:.3f}, "
        #             f"面积比={info['area_ratio']:.3f})")
        
        return best_info['candidate']
    
    def _calculate_area_similarity_score(self, target_area_ratio, reference_area_ratio):
        """
        计算目标mask和参考mask的面积相似性分数
        
        Args:
            target_area_ratio: 目标mask的面积比例
            reference_area_ratio: 参考mask的面积比例
        
        Returns:
            float: 面积相似性分数 [0, 1]，1表示完全相似
        """
        if target_area_ratio == 0 or reference_area_ratio == 0:
            return 0.0
        
        # 计算面积比例的相似度
        area_ratio = min(target_area_ratio, reference_area_ratio) / max(target_area_ratio, reference_area_ratio)
        
        # 非线性评分：越相似分数越高
        if area_ratio >= 0.9:
            similarity_score = 1.0        # 非常相似
        elif area_ratio >= 0.8:
            similarity_score = 0.9        # 很相似
        elif area_ratio >= 0.7:
            similarity_score = 0.8        # 比较相似
        elif area_ratio >= 0.5:
            similarity_score = 0.6        # 中等相似
        elif area_ratio >= 0.3:
            similarity_score = 0.4        # 略有相似
        else:
            similarity_score = 0.1        # 差异很大
        
        return similarity_score
    
    
    # 添加颜色相似性计算函数
    def _calculate_color_similarity_score(self, target_color, reference_color, target_std=None, reference_std=None):
        """
        计算两个mask区域的颜色相似性分数
        
        Args:
            target_color: 目标mask区域的平均颜色 [R, G, B]
            reference_color: 参考mask区域的平均颜色 [R, G, B]
            target_std: 目标mask区域的颜色标准差 [R, G, B] (可选)
            reference_std: 参考mask区域的颜色标准差 [R, G, B] (可选)
        
        Returns:
            float: 颜色相似性分数 [0, 1]，1表示颜色非常相似，0表示颜色差异很大
        """
        if not isinstance(target_color, (list, np.ndarray)) or not isinstance(reference_color, (list, np.ndarray)):
            return 0.5  # 默认中等相似性
        
        target_color = np.array(target_color)
        reference_color = np.array(reference_color)
        
        # 计算欧氏距离
        color_distance = np.linalg.norm(target_color - reference_color)
        
        # 将距离转换为相似性分数
        # RGB空间中最大距离约为441 (sqrt(255^2 * 3))
        max_distance = 441.0
        normalized_distance = min(color_distance / max_distance, 1.0)
        
        # 转换为相似性分数（距离越小，相似性越高）
        similarity_score = 1.0 - normalized_distance
        
        # 如果提供了标准差信息，考虑颜色的稳定性
        if target_std is not None and reference_std is not None:
            target_std = np.array(target_std)
            reference_std = np.array(reference_std)
            
            # 计算标准差的相似性（较小的标准差表示颜色更一致）
            std_distance = np.linalg.norm(target_std - reference_std)
            max_std_distance = 255.0  # 最大标准差距离
            std_similarity = 1.0 - min(std_distance / max_std_distance, 1.0)
            
            # 综合考虑均值相似性和标准差相似性
            similarity_score = similarity_score * 0.8 + std_similarity * 0.2
        
        # 应用非线性映射，使相似的颜色得分更高
        if similarity_score >= 0.9:
            final_score = 1.0        # 非常相似
        elif similarity_score >= 0.8:
            final_score = 0.9        # 很相似
        elif similarity_score >= 0.7:
            final_score = 0.7        # 比较相似
        elif similarity_score >= 0.5:
            final_score = 0.5        # 中等相似
        elif similarity_score >= 0.3:
            final_score = 0.3        # 略有相似
        else:
            final_score = 0.1        # 差异很大
        
        return final_score
    
    
    # 保持其他方法不变...
    def _collect_samples(self):
        """收集所有有效的数据样本（仅路径信息）- 简化版"""
        samples = []
        
        for sub_dataset_dir in self.dataset_root.iterdir():
            if not sub_dataset_dir.is_dir():
                continue
                
            logger.info(f"Processing sub-dataset: {sub_dataset_dir.name}")
            print(f"Processing sub-dataset: {sub_dataset_dir.name}")
            
            # if sub_dataset_dir.name in ["visa", "mvtec-ad", "GoodsAD", "LFSIM"]:
            #     continue

            #Cross-Training Cannot utilize the above dataset.
            if sub_dataset_dir.name in ["mvtec-ad", "visa", "GoodsAD", "LFSIM", "RobustAD", "AFID", "BTAD", 
                                        "Cotton-Fabric", "Crack500", "GAPs", "IPAS", "ISP-AD",
                                        "KolektorSDD2", "MTD", "Magnetic-defect", "HWZK", "AITEX",
                                        "BC_Panel", "LZ_LCDGlass", "TianZhun", "YZ_BOTTLECAP1", "ContinualAD", "RealIAD2"]:
                continue
            
            # if sub_dataset_dir.name not in ["RealIAD", "CNCPAD518"]:
            #     continue
            # if sub_dataset_dir.name not in ["mvtec-ad"]:
            #     continue
            
            train_path = sub_dataset_dir / "train"
            if not train_path.exists():
                continue
                
            ng_dir = train_path / "NG"
            mask_dir = train_path / self.mask_dir_name
            # mask_dir = train_path / "refined_mask"
            if not mask_dir.exists():
                mask_dir = train_path / "pesudo_mask"
            
            if not mask_dir.exists():
                mask_dir = train_path / "refined_mask"
                
            # train_path = sub_dataset_dir / "train"
            # if not train_path.exists():
            #     logger.warning(f"Train directory not found in {sub_dataset_dir}, skipping...")
            #     continue
                
            ng_dir = train_path / "NG"
            
            # 尝试不同的mask目录名
            # mask_dir = train_path / "refined_mask"
            # if not mask_dir.exists():
            #     mask_dir = train_path / "pesudo_mask"
            
            if not all([ng_dir.exists(), mask_dir.exists()]):
                logger.warning(f"Skipping incomplete dataset: {sub_dataset_dir}")
                continue
                
            # 获取所有NG图像文件
            target_patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG", "*.JPEG", "*.BMP"]
            ng_files = []
            for pattern in target_patterns:
                ng_files.extend(ng_dir.glob(pattern))
            
            for ng_path in ng_files:
                base_name = ng_path.stem
                
                # 查找对应的mask
                mask_path = mask_dir / f"{base_name}_mask.png"
                if not mask_path.exists():
                    mask_candidates = [
                        mask_dir / f"{base_name}.png",
                        mask_dir / f"{base_name}_mask.jpg",
                        mask_dir / f"{base_name}.jpg",
                    ]
                    mask_path = None
                    for candidate in mask_candidates:
                        if candidate.exists():
                            mask_path = candidate
                            break
                    
                    if mask_path is None:
                        logger.warning(f"Mask not found for {ng_path}")
                        continue
                
                # 非交叉采样：ref_image = tar_image
                sample = {
                    'ref_image_path': str(ng_path),
                    'tar_image_path': str(ng_path),
                    'ref_mask_path': str(mask_path),
                    'tar_mask_path': str(mask_path),
                    'base_name': base_name,
                    'sub_dataset': sub_dataset_dir.name
                }
                samples.append(sample)
        
        logger.info(f"Found {len(samples)} valid samples")
        return samples

    def _apply_reference_augmentations(self, reference_image):
        """
        对参考图像应用数据增强
        从LazyAcademicIndustrialDataset提取的核心方法
        """
        try:
            if random.random() > self.reference_augmentation_prob:
                return reference_image
            
            # 基础增强（亮度、对比度、饱和度）
            augmented_image = reference_image
            # augmented_image = self._apply_basic_color_augmentations(reference_image)
            
            # 几何增强（小概率应用）
            if random.random() < 0.2:
                # augmented_image = self._apply_geometric_augmentations(reference_image)
                augmented_image = self._apply_geometric_augmentations(augmented_image)
            
            return augmented_image
            
        except Exception as e:
            logger.warning(f"Error applying reference augmentations: {e}")
            return reference_image

    def _apply_basic_color_augmentations(self, image):
        """应用基础颜色增强"""
        try:
            available_augmentations = ['brightness', 'contrast', 'saturation', 'sharpness']
            num_augmentations = random.randint(1, 2)
            selected_augmentations = random.sample(available_augmentations, num_augmentations)
            
            augmented_image = image.copy()
            
            for aug_type in selected_augmentations:
                if aug_type == 'brightness':
                    factor = random.uniform(0.8, 1.2)
                    enhancer = ImageEnhance.Brightness(augmented_image)
                    augmented_image = enhancer.enhance(factor)
                elif aug_type == 'contrast':
                    factor = random.uniform(0.9, 1.1)
                    enhancer = ImageEnhance.Contrast(augmented_image)
                    augmented_image = enhancer.enhance(factor)
                elif aug_type == 'saturation':
                    factor = random.uniform(0.9, 1.1)
                    enhancer = ImageEnhance.Color(augmented_image)
                    augmented_image = enhancer.enhance(factor)
                elif aug_type == 'sharpness':
                    factor = random.uniform(0.95, 1.05)
                    enhancer = ImageEnhance.Sharpness(augmented_image)
                    augmented_image = enhancer.enhance(factor)
            
            return augmented_image
            
        except Exception as e:
            logger.warning(f"Error in basic color augmentations: {e}")
            return image

    def _apply_geometric_augmentations(self, image):
        """应用轻微的几何增强"""
        try:
            augmented_image = image.copy()
            
            geometric_ops = ['rotation', 'horizontal_flip']
            selected_op = random.choice(geometric_ops)
            
            if selected_op == 'rotation':
                angle = random.uniform(-3, 3)
                # choose fillcolor by mode
                if augmented_image.mode in ("L", "1"):
                    fill = 0
                else:
                    fill = (0, 0, 0)
                augmented_image = augmented_image.rotate(angle, expand=False, fillcolor=fill)
            elif selected_op == 'horizontal_flip':
                if random.random() < 0.5:
                    augmented_image = augmented_image.transpose(Image.FLIP_LEFT_RIGHT)
            
            return augmented_image
            
        except Exception as e:
            logger.warning(f"Error in geometric augmentations: {e}")
            return image

    def _paired_transform(self, ref_image, tar_image, ref_mask, tar_mask, size=None):
        """对所有图像应用相同的变换"""
        if size is None:
            size = (self.resolution, self.resolution)
            
        resize = transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR)
        ref_image = resize(ref_image)
        tar_image = resize(tar_image)
        ref_mask = resize(ref_mask)
        tar_mask = resize(tar_mask)
        
        if self.center_crop:
            crop = transforms.CenterCrop(size)
            ref_image = crop(ref_image)
            tar_image = crop(tar_image)
            ref_mask = crop(ref_mask)
            tar_mask = crop(tar_mask)
        else:
            i, j, h, w = transforms.RandomCrop.get_params(ref_image, output_size=size)
            ref_image = TF.crop(ref_image, i, j, h, w)
            tar_image = TF.crop(tar_image, i, j, h, w)
            ref_mask = TF.crop(ref_mask, i, j, h, w)
            tar_mask = TF.crop(tar_mask, i, j, h, w)
        
        if self.random_flip and random.random() < 0.5:
            ref_image = TF.hflip(ref_image)
            tar_image = TF.hflip(tar_image)
            ref_mask = TF.hflip(ref_mask)
            tar_mask = TF.hflip(tar_mask)
        
        return ref_image, tar_image, ref_mask, tar_mask

    
    def _paired_transform_with_original(self, ref_image, tar_image, original_image, ref_mask, tar_mask, size=None):
        """
        对参考图像、目标图像、原始图像和mask应用相同的变换
        """
        if size is None:
            size = (self.resolution, self.resolution)
        
        resize = transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR)
        ref_image = resize(ref_image)
        tar_image = resize(tar_image)
        original_image = resize(original_image)
        ref_mask = resize(ref_mask)
        tar_mask = resize(tar_mask)
        
        if self.center_crop:
            crop = transforms.CenterCrop(size)
            ref_image = crop(ref_image)
            tar_image = crop(tar_image)
            original_image = crop(original_image)
            ref_mask = crop(ref_mask)
            tar_mask = crop(tar_mask)
        else:
            i, j, h, w = transforms.RandomCrop.get_params(ref_image, output_size=size)
            ref_image = TF.crop(ref_image, i, j, h, w)
            tar_image = TF.crop(tar_image, i, j, h, w)
            original_image = TF.crop(original_image, i, j, h, w)
            ref_mask = TF.crop(ref_mask, i, j, h, w)
            tar_mask = TF.crop(tar_mask, i, j, h, w)
        
        if self.random_flip and random.random() < 0.5:
            ref_image = TF.hflip(ref_image)
            tar_image = TF.hflip(tar_image)
            original_image = TF.hflip(original_image)
            ref_mask = TF.hflip(ref_mask)
            tar_mask = TF.hflip(tar_mask)

        
        return ref_image, tar_image, original_image, ref_mask, tar_mask
    
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """实时加载和处理单个样本 - 简化版"""
        sample = self.samples[idx]
        
        try:
            # 加载目标图像和mask（固定不变）
            tar_image = Image.open(sample['tar_image_path'])
            tar_mask = Image.open(sample['tar_mask_path'])
            
            # 加载参考图像和mask
            ref_image = Image.open(sample['ref_image_path'])
            ref_mask = Image.open(sample['ref_mask_path'])
            
            original_image = None
            if self.use_regularization_ok:
                tar_image_path = sample['tar_image_path']
                # 路径转换：NG -> inpainting_result，添加_inpainted后缀
                if '/NG/' in tar_image_path:
                    # 提取文件名和扩展名
                    path_obj = Path(tar_image_path)
                    filename_stem = path_obj.stem  # 不含扩展名
                    filename_ext = path_obj.suffix  # 扩展名
                    
                    # 构建原始图像路径
                    original_image_path = tar_image_path.replace('/NG/', '/inpainting_result/')
                    # original_image_path = original_image_path.replace(
                    #     filename_stem + filename_ext,
                    #     filename_stem + '_inpainted' + filename_ext
                    # )

                    original_image_path = original_image_path.replace(
                        filename_stem + filename_ext,
                        filename_stem + '_inpainted' + '.png'
                    )
                    
                    # 尝试加载原始图像
                    if os.path.exists(original_image_path):
                        try:
                            original_image = Image.open(original_image_path)
                            original_image = exif_transpose(original_image)
                            if original_image.mode != "RGB":
                                original_image = original_image.convert("RGB")
                        except Exception as e:
                            logger.warning(f"Failed to load original image {original_image_path}: {e}")
                            original_image = None
        
            
            # 对参考图像应用数据增强（如果启用）
            if self.is_reference_enhance:
                ref_image = self._apply_reference_augmentations(ref_image)
            
            # 转换为RGB/L格式
            ref_image = exif_transpose(ref_image)
            if ref_image.mode != "RGB":
                ref_image = ref_image.convert("RGB")
                
            tar_image = exif_transpose(tar_image)
            if tar_image.mode != "RGB":
                tar_image = tar_image.convert("RGB")
                
            ref_mask = exif_transpose(ref_mask)
            if ref_mask.mode != "L":
                ref_mask = ref_mask.convert("L")
                
            tar_mask = exif_transpose(tar_mask)
            if tar_mask.mode != "L":
                tar_mask = tar_mask.convert("L")
            
            # 应用变换（所有图像使用相同的变换参数）
            # ref_image, tar_image, ref_mask, tar_mask = self._paired_transform(
            #     ref_image, tar_image, ref_mask, tar_mask
            # )
            # 应用变换（所有图像使用相同的变换参数）
            if original_image is not None:
                ref_image, tar_image, original_image, ref_mask, tar_mask = self._paired_transform_with_original(
                    ref_image, tar_image, original_image, ref_mask, tar_mask
                )
            else:
                ref_image, tar_image, ref_mask, tar_mask = self._paired_transform(
                    ref_image, tar_image, ref_mask, tar_mask
                )
            
            # 转换为numpy数组
            ref_image = np.array(ref_image)
            tar_image = np.array(tar_image)
            ref_mask = (np.array(ref_mask) > 128).astype(np.uint8)
            tar_mask = (np.array(tar_mask) > 128).astype(np.uint8)
            
            # 调用基类的process_pairs方法，只返回四个属性
            # item = self.process_pairs(ref_image, ref_mask, tar_image, tar_mask)
            if original_image is not None:
                original_image = np.array(original_image)
                # 调用增强版的process_pairs方法
                item = self.process_pairs_with_original(ref_image, ref_mask, tar_image, tar_mask, original_image)
            else:
                # 调用基类的process_pairs方法
                item = self.process_pairs(ref_image, ref_mask, tar_image, tar_mask)
            
            # 添加文本条件所需的缺陷类别信息
            # 目标图像的缺陷类别
            tar_defect_category = sample.get('defect_category', None)
            # 参考图像的缺陷类别（交叉采样时可能不同）
            ref_defect_category = sample.get('reference_defect_category', tar_defect_category)
            
            # 如果没有reference_defect_category，尝试从其他字段获取
            if ref_defect_category is None:
                ref_defect_category = tar_defect_category
            
            item['tar_defect_category'] = tar_defect_category if tar_defect_category else ""
            item['ref_defect_category'] = ref_defect_category if ref_defect_category else ""
                        
            return item
            
        except Exception as e:
            print(f"Error processing sample {idx}: {e}")
            logger.error(f"Error processing sample {idx}: {e}")
            # 返回默认样本
            default_image = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
            default_mask = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
            item = self.process_pairs(default_image, default_mask, default_image, default_mask)
            # 添加默认的空文本类别字段
            item['tar_defect_category'] = ""
            item['ref_defect_category'] = ""
            return item

    def get_sample(self, idx):
        """兼容原接口"""
        return self.__getitem__(idx)


