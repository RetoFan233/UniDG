from collections import defaultdict
import contextlib
import os
import datetime
from concurrent import futures
import time
import json
import hashlib
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers import FluxFillPipeline, FluxPriorReduxPipeline
from diffusers.utils.torch_utils import is_compiled_module
from transformers.integrations.deepspeed import (
    is_deepspeed_zero3_enabled,
    set_hf_deepspeed_config,
    unset_hf_deepspeed_config,
)
import numpy as np
import cv2
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flow_grpo.rewards
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.flux_fill_redux_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob
import torch
import torch.nn as nn
import torch.nn.functional as TF
import wandb
from functools import partial
import tqdm
import tempfile
from PIL import Image
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, PeftModel
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper

from image_ops import get_bbox_from_mask, expand_bbox, pad_to_square, box2squre, crop_back, expand_image_mask

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)

class LearnableSobelLayer(nn.Module):
    """可学习的 Sobel 边缘检测层"""
    
    def __init__(self):
        super(LearnableSobelLayer, self).__init__()
        kernel_v = [[0, -1, 0],
                    [0, 0, 0],
                    [0, 1, 0]]
        kernel_h = [[0, 0, 0],
                    [-1, 0, 1],
                    [0, 0, 0]]
        kernel_h = torch.FloatTensor(kernel_h).unsqueeze(0).unsqueeze(0)
        kernel_v = torch.FloatTensor(kernel_v).unsqueeze(0).unsqueeze(0)
        self.weight_h = nn.Parameter(data=kernel_h, requires_grad=False)
        self.weight_v = nn.Parameter(data=kernel_v, requires_grad=False)

    def get_gray(self, x):
        """将图像转换为灰度图"""
        gray_coeffs = [65.738, 129.057, 25.064]
        convert = x.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256
        x_gray = x.mul(convert).sum(dim=1)
        return x_gray.unsqueeze(1)

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] 输入图像张量
        Returns:
            edge: [B, 1, H, W] 边缘检测结果
        """
        if x.shape[1] == 3:
            x = self.get_gray(x)
        
        weight_v = self.weight_v.to(x.dtype)
        weight_h = self.weight_h.to(x.dtype)
        
        x_v = TF.conv2d(x, weight_v, padding=1)
        x_h = TF.conv2d(x, weight_h, padding=1)
        x = torch.sqrt(torch.pow(x_v, 2) + torch.pow(x_h, 2) + 1e-6)
        
        return x


def apply_sobel_edge_to_target(
    tar_image: np.ndarray, 
    ref_image: np.ndarray,
    tar_mask: np.ndarray,
    sobel_layer: LearnableSobelLayer,
    device: torch.device,
    dtype: torch.dtype,
    edge_strength: float = 0.3
) -> np.ndarray:
    """从参考图像提取边缘，并叠加到目标图像的 mask 区域"""
    ref_tensor = torch.from_numpy(ref_image).permute(2, 0, 1).unsqueeze(0)
    ref_tensor = ref_tensor.to(device).to(dtype) / 255.0
    edge_ref = sobel_layer(ref_tensor)
    
    if tar_mask.sum() > 0:
        y1, y2, x1, x2 = get_bbox_from_mask(tar_mask)
        target_h = y2 - y1
        target_w = x2 - x1
        
        scaled_edge_ref = TF.interpolate(
            edge_ref,
            size=(target_h, target_w),
            mode='bilinear',
            align_corners=False
        )
        
        edge_for_tar = torch.zeros(
            1, 1, tar_image.shape[0], tar_image.shape[1],
            device=edge_ref.device, dtype=edge_ref.dtype
        )
        
        edge_for_tar[0, 0, y1:y2, x1:x2] = scaled_edge_ref.squeeze(0).squeeze(0)
        
        edge_np = edge_for_tar.squeeze(0).squeeze(0).float().cpu().numpy()
        edge_np = (edge_np * 255).astype(np.uint8)
        edge_3ch = np.stack([edge_np, edge_np, edge_np], axis=-1)
        
        tar_mask_3ch = np.stack([tar_mask, tar_mask, tar_mask], axis=-1)
        
        result = tar_image.astype(np.float32) + edge_3ch.astype(np.float32) * tar_mask_3ch * edge_strength
        result = np.clip(result, 0, 255)
        
        return result.astype(np.uint8)
    else:
        return tar_image


def extract_ref_mask_from_image(ref_image: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    """从参考图像中提取mask（基于白色背景）"""
    ref_normalized = ref_image.astype(np.float32) / 255.0
    brightness = ref_normalized.mean(axis=2)
    foreground_mask = (brightness < threshold).astype(np.float32)
    return foreground_mask


def compute_mask_region_indices(
    tar_mask: np.ndarray,
    ref_image: np.ndarray,
    image_size: tuple = (768, 768),
    device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    """计算 mask 区域的索引，用于加权注意力"""
    if tar_mask.ndim == 3:
        tar_mask = tar_mask[:, :, 0] if tar_mask.shape[2] == 3 else tar_mask.squeeze(-1)
    
    vae_scale = 8
    pack_scale = 2
    total_scale = vae_scale * pack_scale
    
    latent_h = image_size[0] // total_scale
    latent_w = image_size[1] // total_scale
    
    ref_mask = extract_ref_mask_from_image(ref_image, threshold=0.95)
    
    ref_mask_latent = cv2.resize(
        ref_mask,
        (latent_w, latent_h),
        interpolation=cv2.INTER_AREA
    )
    left_region = (ref_mask_latent > 0.5)
    
    tar_mask_latent = cv2.resize(
        tar_mask.astype(np.float32),
        (latent_w, latent_h),
        interpolation=cv2.INTER_AREA
    )
    right_region = (tar_mask_latent > 0.5)
    
    full_mask_grid = np.concatenate([left_region, right_region], axis=1)
    mask_flat = full_mask_grid.flatten()
    mask_indices = torch.from_numpy(mask_flat).to(device)
    
    return mask_indices


class FluxFillReduxDataset(Dataset):
    """
    数据集类，用于 FluxFill + Redux 模式
    只使用 ref_image, ref_mask, tar_mask，不使用 tar_image
    支持相对于 data_root 的路径或绝对路径
    """
    EXCLUDED_DATASETS = {"mvtec-ad", "visa", "visa-2"}

    def __init__(self, metadata_file, data_root: str = "", exclude_benchmarks: bool = True):
        self.metadata_file = metadata_file
        self.data_root = data_root or ""
        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        if exclude_benchmarks:
            records = [
                item for item in records
                if str(item.get("dataset", "")).lower().replace("_", "-") not in self.EXCLUDED_DATASETS
            ]
        self.metadatas = records
        self.prompts = [item.get('prompt', '') for item in self.metadatas]
        if self.metadatas and not self.data_root:
            sample_path = self.metadatas[0].get("ref_image", "")
            if not os.path.isabs(sample_path) and not os.path.exists(sample_path):
                raise SystemExit("Set data_root in train/rft/config.yaml to the parent directory of Generation/ and research_data_2_processed/.")

    def _resolve(self, path: str) -> str:
        if os.path.isabs(path) or not self.data_root:
            return path
        return os.path.join(self.data_root, path)

    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        item = {
            "prompt": self.prompts[idx],
            "metadata": self.metadatas[idx]
        }
        
        ref_image_path = self._resolve(self.metadatas[idx]['ref_image'])
        ref_mask_path = self._resolve(self.metadatas[idx]['ref_mask'])
        tar_mask_path = self._resolve(self.metadatas[idx]['tar_mask'])
        
        item["prompt_with_image_path"] = f"{self.prompts[idx]}_{self.metadatas[idx]['filename']}"
        item["dataset_name"] = self.metadatas[idx].get('dataset', 'unknown')
        item["original_defect_name"] = self.metadatas[idx].get('original_defect', 'unknown')
        
        ref_image = cv2.imread(ref_image_path)
        ref_image = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)
        
        ref_mask = (cv2.imread(ref_mask_path) > 128).astype(np.uint8)[:, :, 0]
        tar_mask = (cv2.imread(tar_mask_path) > 128).astype(np.uint8)[:, :, 0]
        
        item["ref_image"] = ref_image
        item["ref_mask"] = ref_mask
        item["tar_mask"] = tar_mask
        item["sample_slot"] = 0
        
        return item

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        ref_images = [example["ref_image"] for example in examples]
        ref_masks = [example["ref_mask"] for example in examples]
        tar_masks = [example["tar_mask"] for example in examples]
        prompt_with_image_paths = [example["prompt_with_image_path"] for example in examples]
        dataset_names = [example["dataset_name"] for example in examples]
        original_defect_names = [example["original_defect_name"] for example in examples]
        sample_slots = [example.get("sample_slot", 0) for example in examples]
        return prompts, metadatas, ref_images, ref_masks, tar_masks, prompt_with_image_paths, dataset_names, original_defect_names, sample_slots


class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.k = k
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not divide n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k
        self.epoch = 0

    def __iter__(self):
        while True:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            
            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()
            repeated_indices = [idx * self.k + slot for idx in indices for slot in range(self.k)]
            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]
            
            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])
            
            yield per_card_samples[self.rank]
    
    def set_epoch(self, epoch):
        self.epoch = epoch


class SlottedDataset(Dataset):
    """Decode the sampler's index*k+slot key without changing test-set indexing."""

    def __init__(self, base, slots):
        self.base = base
        self.slots = slots

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        index, slot = divmod(int(key), self.slots)
        item = self.base[index]
        item["sample_slot"] = slot
        return item


def sampling_condition(slot, config):
    slot = int(slot) % len(config.sample.group_num_steps)
    return (
        int(config.sample.group_num_steps[slot]),
        float(config.sample.group_guidance_scales[slot]),
        float(config.sample.group_noise_levels[slot]),
        bool(config.sample.group_negative_reference[slot]),
    )


def _pad_time(tensor, length):
    if tensor.shape[1] >= length:
        return tensor[:, :length]
    extra = tensor.new_zeros((tensor.shape[0], length - tensor.shape[1], *tensor.shape[2:]))
    return torch.cat([tensor, extra], dim=1)


def process_diptych_inputs(ref_images, ref_masks, tar_masks, size, sobel_layer=None, 
                          use_sobel_edge=False, sobel_edge_strength=0.3,
                          device=None, dtype=None):
    """
    处理输入数据，生成 diptych（双联画）图像和mask
    
    Returns:
        diptych_images: list of PIL.Image, diptych图像（左侧参考图+右侧目标图）
        diptych_masks: list of PIL.Image, diptych mask（左侧全黑+右侧目标mask）
        processed_ref_images: list of np.ndarray, 处理后的参考图像（用于提取特征）
    """
    diptych_images = []
    diptych_masks = []
    processed_ref_images = []
    
    for ref_image, ref_mask, tar_mask in zip(ref_images, ref_masks, tar_masks):
        # 处理参考图像：去除背景，只保留mask区域的物体
        ref_box_yyxx = get_bbox_from_mask(ref_mask)
        ref_mask_3 = np.stack([ref_mask, ref_mask, ref_mask], -1)
        masked_ref_image = ref_image * ref_mask_3 + np.ones_like(ref_image) * 255 * (1 - ref_mask_3)
        
        y1, y2, x1, x2 = ref_box_yyxx
        masked_ref_image = masked_ref_image[y1:y2, x1:x2, :]
        ref_mask_crop = ref_mask[y1:y2, x1:x2]
        
        ratio = 1.3
        masked_ref_image, ref_mask_crop = expand_image_mask(masked_ref_image, ref_mask_crop, ratio=ratio)
        masked_ref_image = pad_to_square(masked_ref_image, pad_value=255, random=False)
        masked_ref_image = cv2.resize(masked_ref_image.astype(np.uint8), size).astype(np.uint8)
        
        # 生成目标图像（白色背景）
        tar_image = np.ones((*size, 3), dtype=np.uint8) * 255
        
        # 调整tar_mask尺寸
        tar_mask = cv2.resize(tar_mask, (ref_image.shape[1], ref_image.shape[0]))
        kernel = np.ones((7, 7), np.uint8)
        tar_mask = cv2.dilate(tar_mask, kernel, iterations=2)
        tar_mask = cv2.resize(tar_mask, size)
        
        # 应用 Sobel 边缘增强
        if use_sobel_edge and sobel_layer is not None:
            tar_image = apply_sobel_edge_to_target(
                tar_image=tar_image,
                ref_image=masked_ref_image,
                tar_mask=tar_mask,
                sobel_layer=sobel_layer,
                device=device,
                dtype=dtype,
                edge_strength=sobel_edge_strength
            )
        
        # 创建 diptych
        diptych_ref_tar = np.concatenate([masked_ref_image, tar_image], axis=1)
        
        # 创建 diptych mask
        tar_mask_3ch = np.stack([tar_mask, tar_mask, tar_mask], -1)
        mask_black = np.zeros_like(tar_image)
        mask_diptych = np.concatenate([mask_black, tar_mask_3ch], axis=1)
        
        # 转换为PIL图像
        diptych_ref_tar = Image.fromarray(diptych_ref_tar)
        mask_diptych[mask_diptych == 1] = 255
        mask_diptych = Image.fromarray(mask_diptych.astype(np.uint8))
        
        diptych_images.append(diptych_ref_tar)
        diptych_masks.append(mask_diptych)
        processed_ref_images.append(masked_ref_image)
    
    return diptych_images, diptych_masks, processed_ref_images


def calculate_zero_std_ratio(prompts, gathered_rewards):
    """计算奖励标准差为零的prompt比例"""
    prompt_array = np.array(prompts)
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array, 
        return_inverse=True,
        return_counts=True
    )
    
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    
    return zero_std_ratio, prompt_std_devs.mean()


def create_generator(prompts, base_seed):
    generators = []
    for prompt in prompts:
        hash_digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash_int = int.from_bytes(hash_digest[:4], 'big')
        seed = (base_seed + prompt_hash_int) % (2**31)
        gen = torch.Generator().manual_seed(seed)
        generators.append(gen)
    return generators


def compute_log_prob(transformer, pipeline, sample, j, config):
    """计算log probability"""
    latents = sample["latents"][:, j]
    device = latents.device
    steps = int(sample["num_steps"][0].item()) if "num_steps" in sample else int(config.sample.num_steps)
    if "sigmas" in sample:
        sigma_len = int(sample["sigma_len"][0].item())
        used_steps = int(sample["timestep_mask"][0].sum().item())
        pipeline.scheduler.sigmas = sample["sigmas"][0, :sigma_len].to(device=device)
        pipeline.scheduler.timesteps = sample["timesteps"][0, :used_steps].to(device=device)
    else:
        pipeline.scheduler.set_timesteps(steps, device=device)

    if "guidance_scale" in sample:
        guidance_value = sample["guidance_scale"].to(device=device)
    else:
        guidance_value = torch.full((latents.shape[0],), float(config.sample.guidance_scale), device=device)
    if transformer.module.config.guidance_embeds:
        guidance = guidance_value
    else:
        guidance = None

    latent_model_input = torch.cat([sample["latents"][:, j], sample["masked_image_latents"]], dim=2)
    
    model_pred = transformer(
        hidden_states=latent_model_input,
        timestep=sample["timesteps"][:, j] / 1000,
        guidance=guidance,
        pooled_projections=sample["pooled_prompt_embeds"],
        encoder_hidden_states=sample["prompt_embeds"],
        txt_ids=sample["text_ids"][0],
        img_ids=sample["latent_ids"][0],
        return_dict=False,
    )[0]
    
    prev_sample, log_prob, prev_sample_mean, std_dev_t = sde_step_with_logprob(
        pipeline.scheduler,
        model_pred.float(),
        sample["timesteps"][:, j],
        sample["latents"][:, j].float(),
        prev_sample=sample["next_latents"][:, j].float(),
        noise_level=sample["noise_level"].to(device=device, dtype=torch.float32).view(-1, *([1] * (latents.ndim - 1)))
        if "noise_level" in sample else config.sample.noise_level,
    )

    return prev_sample, log_prob, prev_sample_mean, std_dev_t


def eval(pipeline, redux, test_dataloader, config, accelerator, global_step, reward_fn, 
         executor, autocast, num_train_timesteps, ema, transformer_trainable_parameters,
         sobel_layer=None):
    """评估函数"""
    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

    pipeline.transformer.eval()
    all_rewards = defaultdict(list)
    
    for test_batch in tqdm(
        test_dataloader,
        desc="Eval: ",
        disable=not accelerator.is_local_main_process,
        position=0,
    ):
        prompts, prompt_metadata, ref_images, ref_masks, tar_masks, _, dataset_names, original_defect_names, _ = test_batch
        
        # 处理输入数据，生成 diptych
        diptych_images, diptych_masks, processed_ref_images = process_diptych_inputs(
            ref_images, ref_masks, tar_masks, 
            size=(config.resolution, config.resolution),
            sobel_layer=sobel_layer,
            use_sobel_edge=config.get('use_sobel_edge', False),
            sobel_edge_strength=config.get('sobel_edge_strength', 0.3),
            device=accelerator.device,
            dtype=torch.bfloat16
        )
        
        # 使用Redux提取参考图像特征
        prompt_embeds_list = []
        pooled_prompt_embeds_list = []
        
        for masked_ref_image in processed_ref_images:
            pipe_prior_output = redux(Image.fromarray(masked_ref_image))
            prompt_embeds_list.append(pipe_prior_output['prompt_embeds'])
            pooled_prompt_embeds_list.append(pipe_prior_output['pooled_prompt_embeds'])
        
        prompt_embeds = torch.cat(prompt_embeds_list, dim=0)
        pooled_prompt_embeds = torch.cat(pooled_prompt_embeds_list, dim=0)
        
        with autocast():
            with torch.no_grad():
                images, _, _, _, _, _ = pipeline_with_logprob(
                    pipeline,
                    image=diptych_images,
                    mask_image=diptych_masks,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution * 2,
                    noise_level=0,
                    strength=1.0,
                )
        
        rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, ref_images, ref_masks, tar_masks, dataset_names, original_defect_names, only_strict=False)
        time.sleep(0)
        rewards, reward_metadata = rewards.result()

        for key, value in rewards.items():
            rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
            all_rewards[key].append(rewards_gather)
    
    # Log evaluation results
    all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
    if accelerator.is_main_process:
        wandb.log(
            {
                **{f"eval_reward_{key}": np.mean(value[value != -10]) for key, value in all_rewards.items()},
            },
            step=global_step,
        )
    
    if config.train.ema:
        ema.copy_temp_to(transformer_trainable_parameters)


def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model


def save_ckpt(save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        if config.train.ema:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora)
        if config.train.ema:
            ema.copy_temp_to(transformer_trainable_parameters)


def main(_):
    config = FLAGS.config
    os.environ["UNIDG_REWARD_MODEL"] = config.reward_model
    os.environ["UNIDG_RECOG_MODEL"] = config.recog_model
    if not os.environ.get("WANDB_API_KEY"):
        os.environ.setdefault("WANDB_MODE", "offline")

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * num_train_timesteps,
    )
    
    if accelerator.is_main_process:
        wandb.init(project="flow_grpo_redux")
    
    logger.info(f"\n{config}")

    set_seed(config.seed, device_specific=True)

    # 加载 FluxFill pipeline
    pipeline = FluxFillPipeline.from_pretrained(
        config.pretrained.model,
        low_cpu_mem_usage=False
    )
    
    # 加载 Redux pipeline
    redux = FluxPriorReduxPipeline.from_pretrained(
        config.pretrained.redux_model,
        torch_dtype=torch.bfloat16
    )
    
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    pipeline.safety_checker = None
    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    pipeline.vae.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipeline.transformer.to(accelerator.device)
    
    redux.to(accelerator.device, dtype=torch.bfloat16)
    redux.image_encoder.requires_grad_(False)

    # 初始化 Sobel Layer
    sobel_layer = None
    if config.get('use_sobel_edge', False):
        sobel_layer = LearnableSobelLayer().to(accelerator.device).to(inference_dtype)

    if config.use_lora:
        target_modules = [
            "attn.to_k", "attn.to_q", "attn.to_v", "attn.to_out.0",
            "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
            "ff.net.0.proj", "ff.net.2",
            "ff_context.net.0.proj", "ff_context.net.2",
            "proj_mlp",
        ]
        transformer_lora_config = LoraConfig(
            r=64,
            lora_alpha=128,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, config.train.lora_path)
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)
    
    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)
    
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError("Please install bitsandbytes to use 8-bit Adam.")
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    # config.train_metadata 和 config.test_metadata 应该指向生成的 jsonl 文件
    data_root = config.get("data_root", "")
    train_dataset = FluxFillReduxDataset(config.train_metadata, data_root=data_root, exclude_benchmarks=True)
    test_dataset = FluxFillReduxDataset(config.test_metadata, data_root=data_root, exclude_benchmarks=True)

    train_sampler = DistributedKRepeatSampler( 
        dataset=train_dataset,
        batch_size=config.sample.train_batch_size,
        k=config.sample.num_image_per_prompt,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=42
    )

    train_dataloader = DataLoader(
        SlottedDataset(train_dataset, config.sample.num_image_per_prompt),
        batch_sampler=train_sampler,
        num_workers=0,
        collate_fn=FluxFillReduxDataset.collate_fn,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.sample.test_batch_size,
        collate_fn=FluxFillReduxDataset.collate_fn,
        shuffle=False,
        num_workers=8,
    )

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast

    if accelerator.state.deepspeed_plugin:
        accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = config.sample.train_batch_size
    
    if is_deepspeed_zero3_enabled():
        unset_hf_deepspeed_config()
        reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        set_hf_deepspeed_config(accelerator.state.deepspeed_plugin.dschf)
    else:
        reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
    
    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(
        transformer, optimizer, train_dataloader, test_dataloader
    )
    executor = futures.ThreadPoolExecutor(max_workers=8)

    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(f"  Total train batch size = {total_train_batch_size}")

    epoch = 0
    global_step = 0
    train_iter = iter(train_dataloader)

    while True:
        #################### EVAL ####################
        pipeline.transformer.eval()
        if epoch % config.eval_freq == 0:
            eval(pipeline, redux, test_dataloader, config, accelerator, global_step, 
                 eval_reward_fn, executor, autocast, num_train_timesteps, ema, 
                 transformer_trainable_parameters, sobel_layer)
        
        if epoch % config.save_freq == 0 and accelerator.is_main_process:
            save_ckpt(config.save_dir, transformer, global_step, accelerator, ema, 
                     transformer_trainable_parameters, config)
        
        #################### SAMPLING ####################
        pipeline.transformer.eval()
        samples = []
        prompts_all = []
        
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata, ref_images, ref_masks, tar_masks, prompt_with_image_paths, dataset_names, original_defect_names, sample_slots = next(train_iter)
            
            # 处理输入数据
            diptych_images, diptych_masks, processed_ref_images = process_diptych_inputs(
                ref_images, ref_masks, tar_masks,
                size=(config.resolution, config.resolution),
                sobel_layer=sobel_layer,
                use_sobel_edge=config.get('use_sobel_edge', False),
                sobel_edge_strength=config.get('sobel_edge_strength', 0.3),
                device=accelerator.device,
                dtype=inference_dtype
            )

            # Within one group the eight copies use different steps, guidance, noise, and negative references.
            # Every rank pads to the same length so the later all-gather stays aligned.
            max_steps = int(max(config.sample.group_num_steps))
            image_parts, latent_parts, log_prob_parts, masked_parts = [], [], [], []
            embed_parts, pooled_parts, timestep_parts, valid_parts = [], [], [], []
            step_parts, guidance_parts, noise_parts, sigma_parts, sigma_len_parts = [], [], [], [], []
            latent_ids = text_ids = None
            for b in range(len(prompts)):
                steps, guidance, noise, negative = sampling_condition(sample_slots[b], config)
                ref_np = processed_ref_images[b]
                diptych = diptych_images[b]
                if negative:
                    ref_np = np.full_like(ref_np, 255)
                    diptych_arr = np.array(diptych)
                    diptych_arr[:, : diptych_arr.shape[1] // 2] = 255
                    diptych = Image.fromarray(diptych_arr)
                prior = redux(Image.fromarray(ref_np))
                embed_parts.append(prior["prompt_embeds"])
                pooled_parts.append(prior["pooled_prompt_embeds"])
                with autocast():
                    with torch.no_grad():
                        images_b, latents_b, latent_ids, text_ids, log_probs_b, masked_b = pipeline_with_logprob(
                            pipeline,
                            image=[diptych],
                            mask_image=[diptych_masks[b]],
                            prompt_embeds=prior["prompt_embeds"],
                            pooled_prompt_embeds=prior["pooled_prompt_embeds"],
                            num_inference_steps=steps,
                            guidance_scale=guidance,
                            output_type="pt",
                            height=config.resolution,
                            width=config.resolution * 2,
                            noise_level=noise,
                            strength=1.0,
                            generator=None,
                        )
                latents_b = torch.stack(latents_b, dim=1)
                log_probs_b = torch.stack(log_probs_b, dim=1)
                timesteps_b = pipeline.scheduler.timesteps.view(1, -1)
                image_parts.append(images_b)
                latent_parts.append(_pad_time(latents_b, max_steps + 1))
                log_prob_parts.append(_pad_time(log_probs_b, max_steps))
                masked_parts.append(masked_b)
                timestep_parts.append(_pad_time(timesteps_b, max_steps))
                valid_parts.append(_pad_time(torch.ones_like(timesteps_b), max_steps))
                step_parts.append(torch.tensor([steps], device=timesteps_b.device))
                guidance_parts.append(torch.tensor([guidance], device=timesteps_b.device))
                noise_parts.append(torch.tensor([noise], device=timesteps_b.device))
                sigma_row = pipeline.scheduler.sigmas.detach().float().view(1, -1)
                sigma_len_parts.append(torch.tensor([sigma_row.shape[1]], device=sigma_row.device))
                sigma_parts.append(_pad_time(sigma_row, max_steps + 2))

            images = torch.cat(image_parts, dim=0)
            latents = torch.cat(latent_parts, dim=0)
            log_probs = torch.cat(log_prob_parts, dim=0)
            masked_image_latents = torch.cat(masked_parts, dim=0)
            prompt_embeds = torch.cat(embed_parts, dim=0)
            pooled_prompt_embeds = torch.cat(pooled_parts, dim=0)
            timesteps = torch.cat(timestep_parts, dim=0)
            timestep_mask = torch.cat(valid_parts, dim=0)
            sigmas = torch.cat(sigma_parts, dim=0)
            sigma_lengths = torch.cat(sigma_len_parts, dim=0)

            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, ref_images, ref_masks, tar_masks, dataset_names, original_defect_names, only_strict=True)
            time.sleep(0)
            
            # 使用 tokenizer（来自 text_encoder）
            prompt_ids = pipeline.tokenizer(
                prompt_with_image_paths,
                padding="max_length",
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(accelerator.device)
            
            samples.append({
                "prompt_ids": prompt_ids,
                "prompt_embeds": prompt_embeds,
                "pooled_prompt_embeds": pooled_prompt_embeds,
                "latent_ids": latent_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1),
                "masked_image_latents": masked_image_latents,
                "text_ids": text_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1),
                "timesteps": timesteps,
                "sigmas": sigmas,
                "sigma_len": sigma_lengths,
                "timestep_mask": timestep_mask,
                "num_steps": torch.cat(step_parts, dim=0),
                "guidance_scale": torch.cat(guidance_parts, dim=0),
                "noise_level": torch.cat(noise_parts, dim=0),
                "latents": latents[:, :-1],
                "next_latents": latents[:, 1:],
                "log_probs": log_probs,
                "rewards": rewards,
            })
            prompts_all.extend(prompts)

        # 等待奖励计算完成
        for sample in tqdm(
            samples,
            desc="Waiting for rewards",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            rewards, reward_metadata = sample["rewards"].result()
            sample["rewards"] = {
                key: torch.as_tensor(value, device=accelerator.device).float()
                for key, value in rewards.items()
            }

        samples = {
            k: torch.cat([s[k] for s in samples], dim=0)
            if not isinstance(samples[0][k], dict)
            else {
                sub_key: torch.cat([s[k][sub_key] for s in samples], dim=0)
                for sub_key in samples[0][k]
            }
            for k in samples[0].keys()
        }

        samples["rewards"]["ori_avg"] = samples["rewards"]["avg"]
        samples["rewards"]["avg"] = samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        
        gathered_rewards = {key: accelerator.gather(value) for key, value in samples["rewards"].items()}
        gathered_rewards = {key: value.float().cpu().numpy() for key, value in gathered_rewards.items()}
        
        if accelerator.is_main_process:
            wandb.log(
                {
                    "epoch": epoch,
                    **{f"reward_{key}": value.mean() for key, value in gathered_rewards.items() 
                       if '_strict_accuracy' not in key and '_accuracy' not in key},
                },
                step=global_step,
            )

        if config.per_prompt_stat_tracking:
            prompt_ids = accelerator.gather(samples["prompt_ids"]).float().cpu().numpy()
            prompts = pipeline.tokenizer.batch_decode(prompt_ids, skip_special_tokens=True)
            advantages = stat_tracker.update(prompts, gathered_rewards['avg'])
            group_size, trained_prompt_num = stat_tracker.get_stats()
            zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(prompts, gathered_rewards)
            
            if accelerator.is_main_process:
                wandb.log({
                    "group_size": group_size,
                    "trained_prompt_num": trained_prompt_num,
                    "zero_std_ratio": zero_std_ratio,
                    "reward_std_mean": reward_std_mean,
                }, step=global_step)
            stat_tracker.clear()
        else:
            advantages = (gathered_rewards['avg'] - gathered_rewards['avg'].mean()) / (gathered_rewards['avg'].std() + 1e-5)

        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[accelerator.process_index]
            .to(accelerator.device)
        )

        del samples["rewards"]
        del samples["prompt_ids"]

        mask = (samples["advantages"].abs().sum(dim=1) != 0)
        true_count = mask.sum()
        num_batches = config.sample.num_batches_per_epoch
        
        if true_count % num_batches != 0:
            false_indices = torch.where(~mask)[0]
            num_to_change = num_batches - (true_count % num_batches)
            if len(false_indices) >= num_to_change:
                random_indices = torch.randperm(len(false_indices))[:num_to_change]
                mask[false_indices[random_indices]] = True
        
        if accelerator.is_main_process:
            wandb.log({"actual_batch_size": mask.sum().item()//num_batches}, step=global_step)
        
        samples = {k: v[mask] for k, v in samples.items()}
        total_batch_size, num_timesteps = samples["timesteps"].shape

        #################### TRAINING ####################
        for inner_epoch in range(config.train.num_inner_epochs):
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}

            samples_batched = {
                k: v.reshape(-1, total_batch_size//num_batches, *v.shape[1:])
                for k, v in samples.items()
            }

            samples_batched = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            pipeline.transformer.train()
            info = defaultdict(list)
            
            for i, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not accelerator.is_local_main_process,
            ):
                train_timesteps = [step_index for step_index in range(num_train_timesteps)]
                for j in tqdm(
                    train_timesteps,
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    with accelerator.accumulate(transformer):
                        # Padded steps still run the same forward so every rank hits the same collectives.
                        step_mask = sample["timestep_mask"][:, j].float()
                        active = float(step_mask.sum()) > 0
                        eval_j = j if active else 0
                        with autocast():
                            prev_sample, log_prob, prev_sample_mean, std_dev_t = compute_log_prob(
                                transformer, pipeline, sample, eval_j, config
                            )
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    with transformer.module.disable_adapter():
                                        prev_sample_ref, log_prob_ref, prev_sample_mean_ref, std_dev_t_ref = compute_log_prob(
                                            transformer, pipeline, sample, eval_j, config
                                        )

                        advantages = torch.clamp(
                            sample["advantages"][:, eval_j],
                            -config.train.adv_clip_max,
                            config.train.adv_clip_max,
                        )
                        ratio = torch.exp(log_prob - sample["log_probs"][:, eval_j])
                        unclipped_loss = -advantages * ratio
                        clipped_loss = -advantages * torch.clamp(
                            ratio,
                            1.0 - config.train.clip_range,
                            1.0 + config.train.clip_range,
                        )
                        per_sample = torch.maximum(unclipped_loss, clipped_loss)
                        if per_sample.ndim > 1:
                            per_sample = per_sample.mean(dim=tuple(range(1, per_sample.ndim)))
                        if active:
                            policy_loss = (per_sample * step_mask).sum() / step_mask.sum()
                        else:
                            policy_loss = per_sample.sum() * 0

                        if config.train.beta > 0:
                            kl_per = ((prev_sample_mean - prev_sample_mean_ref) ** 2).mean(dim=(1, 2), keepdim=True) / (2 * std_dev_t ** 2)
                            kl_per = kl_per.view(step_mask.shape[0], -1).mean(dim=1)
                            if active:
                                kl_loss = (kl_per * step_mask).sum() / step_mask.sum()
                            else:
                                kl_loss = kl_per.sum() * 0
                            loss = policy_loss + config.train.beta * kl_loss
                        else:
                            loss = policy_loss

                        info["approx_kl"].append(0.5 * torch.mean((log_prob - sample["log_probs"][:, eval_j]) ** 2) * (1.0 if active else 0.0))
                        info["clipfrac"].append(torch.mean((torch.abs(ratio - 1.0) > config.train.clip_range).float()) * (1.0 if active else 0.0))
                        info["policy_loss"].append(policy_loss)
                        if config.train.beta > 0:
                            info["kl_loss"].append(kl_loss)
                        info["loss"].append(loss)

                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(transformer.parameters(), config.train.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()

                    if accelerator.sync_gradients:
                        info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                        if accelerator.is_main_process:
                            wandb.log(info, step=global_step)
                        global_step += 1
                        info = defaultdict(list)
                        if global_step >= int(config.max_train_steps):
                            return
                
                if config.train.ema:
                    ema.step(transformer_trainable_parameters, global_step)
        
        epoch += 1


if __name__ == "__main__":
    app.run(main)
