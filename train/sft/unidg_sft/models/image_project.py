from typing import List, Optional, Union
import torch
from PIL import Image


def image_output(pipeline, image, device):

    if image is not None and isinstance(image, Image.Image):
        batch_size = 1
    elif image is not None and isinstance(image, list):
        batch_size = len(image)
    else:
        batch_size = image.shape[0]

    device = device

    # 3. Prepare image embeddings
    image_latents = pipeline.encode_image(image, device, 1)

    image_embeds = pipeline.image_embedder(image_latents).image_embeds

    image_embeds = image_embeds.to(device=device)

    # max_sequence_length is 512, t5 encoder hidden size is 4096
    prompt_embeds = torch.zeros((batch_size, 512, 4096), device=device, dtype=image_embeds.dtype)
    # pooled_prompt_embeds is 768, clip text encoder hidden size
    pooled_prompt_embeds = torch.zeros((batch_size, 768), device=device, dtype=image_embeds.dtype)

    # scale & concatenate image and text embeddings
    prompt_embeds = torch.cat([prompt_embeds, image_embeds], dim=1)

    prompt_embeds_scale = 1.0
    pooled_prompt_embeds_scale = 1.0

    prompt_embeds_scale = batch_size * [prompt_embeds_scale]
    pooled_prompt_embeds_scale = batch_size * [pooled_prompt_embeds_scale]

    prompt_embeds *= torch.tensor(prompt_embeds_scale, device=device, dtype=image_embeds.dtype)[:, None, None]
    pooled_prompt_embeds *= torch.tensor(pooled_prompt_embeds_scale, device=device, dtype=image_embeds.dtype)[
        :, None
    ]

    # weighted sum
    prompt_embeds = torch.sum(prompt_embeds, dim=0, keepdim=True)
    pooled_prompt_embeds = torch.sum(pooled_prompt_embeds, dim=0, keepdim=True)

    # Offload all models
    # pipeline.maybe_free_model_hooks()

    return (prompt_embeds, pooled_prompt_embeds)


def image_output_with_text(
    pipeline, 
    image, 
    device, 
    text_prompt_embeds: torch.Tensor,
    text_pooled_prompt_embeds: torch.Tensor
):
    """
    带文本条件的图像特征输出
    
    Args:
        pipeline: FluxPriorReduxPipeline实例
        image: PIL图像
        device: 设备
        text_prompt_embeds: (batch, 512, 4096) 来自T5-XXL的文本编码
        text_pooled_prompt_embeds: (batch, 768) 来自CLIP的pooled文本编码
    
    Returns:
        Tuple[Tensor, Tensor]: (prompt_embeds, pooled_prompt_embeds)
    """
    if image is not None and isinstance(image, Image.Image):
        batch_size = 1
    elif image is not None and isinstance(image, list):
        batch_size = len(image)
    else:
        batch_size = image.shape[0]

    device = device

    # 3. Prepare image embeddings
    image_latents = pipeline.encode_image(image, device, 1)
    image_embeds = pipeline.image_embedder(image_latents).image_embeds
    image_embeds = image_embeds.to(device=device)

    # 使用传入的文本编码替代零初始化
    # text_prompt_embeds: (batch, 512, 4096) 来自T5-XXL
    # text_pooled_prompt_embeds: (batch, 768) 来自CLIP
    
    # 确保文本编码维度匹配
    if text_prompt_embeds.dim() == 2:
        # 如果是 (seq_len, hidden_dim)，添加batch维度
        text_prompt_embeds = text_prompt_embeds.unsqueeze(0)
    
    # 调整到正确的dtype
    text_prompt_embeds = text_prompt_embeds.to(device=device, dtype=image_embeds.dtype)
    text_pooled_prompt_embeds = text_pooled_prompt_embeds.to(device=device, dtype=image_embeds.dtype)
    
    # 取当前batch对应的文本编码（如果文本编码batch_size > 1，取第一个）
    if text_prompt_embeds.shape[0] > 1:
        # 多batch情况，取对应的
        prompt_embeds = text_prompt_embeds[0:1]  # (1, 512, 4096)
        pooled_prompt_embeds = text_pooled_prompt_embeds[0:1]  # (1, 768)
    else:
        prompt_embeds = text_prompt_embeds  # (1, 512, 4096)
        pooled_prompt_embeds = text_pooled_prompt_embeds  # (1, 768)
    
    # scale & concatenate image and text embeddings
    # 将文本嵌入和图像嵌入在序列维度上拼接
    prompt_embeds = torch.cat([prompt_embeds, image_embeds], dim=1)

    prompt_embeds_scale = 1.0
    pooled_prompt_embeds_scale = 1.0

    prompt_embeds_scale = batch_size * [prompt_embeds_scale]
    pooled_prompt_embeds_scale = batch_size * [pooled_prompt_embeds_scale]

    prompt_embeds *= torch.tensor(prompt_embeds_scale, device=device, dtype=image_embeds.dtype)[:, None, None]
    pooled_prompt_embeds *= torch.tensor(pooled_prompt_embeds_scale, device=device, dtype=image_embeds.dtype)[
        :, None
    ]

    # weighted sum
    prompt_embeds = torch.sum(prompt_embeds, dim=0, keepdim=True)
    pooled_prompt_embeds = torch.sum(pooled_prompt_embeds, dim=0, keepdim=True)

    return (prompt_embeds, pooled_prompt_embeds)

def image_output_with_dinov3(pipeline, image, device, dinov3_cls_token, dinov3_patch_features):

    if image is not None and isinstance(image, Image.Image):
        batch_size = 1
    elif image is not None and isinstance(image, list):
        batch_size = len(image)
    else:
        batch_size = image.shape[0]

    device = device

    # 3. Prepare image embeddings
    image_latents = pipeline.encode_image(image, device, 1)

    image_embeds = pipeline.image_embedder(image_latents).image_embeds #1, 729, 4096

    image_embeds = image_embeds.to(device=device)

    # max_sequence_length is 512, t5 encoder hidden size is 4096
    prompt_embeds = torch.zeros((batch_size, 512, 4096), device=device, dtype=image_embeds.dtype)
    # pooled_prompt_embeds is 768, clip text encoder hidden size
    pooled_prompt_embeds = torch.zeros((batch_size, 768), device=device, dtype=image_embeds.dtype) # 1, 768
    #将dinov3_cls_token(1, 768)加在pooled_prompt_embeds里
    pooled_prompt_embeds = torch.cat([pooled_prompt_embeds, dinov3_cls_token], dim=0) #1, 512 + 729 + 196 = 1437, 4096

    # scale & concatenate image and text embeddings
    #打印prompt_embeds, image_embeds, dinov3_patch_features的shape
    # print(f"prompt_embeds shape: {prompt_embeds.shape}")
    # print(f"image_embeds shape: {image_embeds.shape}")
    # print(f"dinov3_patch_features shape: {dinov3_patch_features.shape}")
    # print(f"pooled_prompt_embeds shape: {pooled_prompt_embeds.shape}")
    # print(f"dinov3_cls_token shape: {dinov3_cls_token.shape}")
    prompt_embeds = torch.cat([prompt_embeds, image_embeds, dinov3_patch_features.unsqueeze(0)], dim=1)

    prompt_embeds_scale = 1.0
    pooled_prompt_embeds_scale = 1.0

    prompt_embeds_scale = batch_size * [prompt_embeds_scale]
    pooled_prompt_embeds_scale = batch_size * [pooled_prompt_embeds_scale]

    prompt_embeds *= torch.tensor(prompt_embeds_scale, device=device, dtype=image_embeds.dtype)[:, None, None]
    pooled_prompt_embeds *= torch.tensor(pooled_prompt_embeds_scale, device=device, dtype=image_embeds.dtype)[
        :, None
    ]

    # weighted sum
    prompt_embeds = torch.sum(prompt_embeds, dim=0, keepdim=True)
    pooled_prompt_embeds = torch.sum(pooled_prompt_embeds, dim=0, keepdim=True) # 1, 768

    # Offload all models
    # pipeline.maybe_free_model_hooks()

    return (prompt_embeds, pooled_prompt_embeds)