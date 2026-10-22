# Copied from flux_fill_pipeline_with_logprob.py
# 适配说明：
# - 基于 flux_fill_pipeline_with_logprob.py，整合 FLUX.Redux 的 SigLIP 模型提取图像特征
# - Redux image features replace the text branch, matching the UniDG inference pipeline.
# - 使用 FluxPriorReduxPipeline 提取参考图像特征，替代文本分支条件作为条件输入
# - 实现往目标区域添加特定视觉物体的效果（通过参考图像而非文本描述）
# - 核心改动：prompt 参数变为可选，优先使用传入的 prompt_embeds 和 pooled_prompt_embeds（来自 Redux）
# - 【新增】Weighted Attention 机制：patch transformer attention 以支持 mask 区域加权

from typing import Any, Dict, List, Optional, Union
import torch
import torch.nn.functional as F
import numpy as np
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from diffusers.utils import logging
from diffusers.models.attention import Attention
from .sd3_sde_with_logprob import sde_step_with_logprob

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# ============================================================================
# 自定义注意力机制（支持 Mask 区域加权）
# 来自 flask_app_gen_weighted_attn_hf.py
# ============================================================================

def custom_attn_forward(
    attn: Attention,
    hidden_states: torch.FloatTensor,
    encoder_hidden_states: torch.FloatTensor = None,
    attention_mask: Optional[torch.FloatTensor] = None,
    image_rotary_emb: Optional[torch.Tensor] = None,
    mask_region_indices: Optional[torch.Tensor] = None,
    mask_attention_weight: float = 2.0,
) -> torch.FloatTensor:
    """
    自定义的注意力前向传播，支持 Mask 区域加权
    
    Args:
        attn: Attention 模块
        hidden_states: 隐藏状态
        encoder_hidden_states: 编码器隐藏状态
        attention_mask: 注意力掩码
        image_rotary_emb: 旋转位置编码
        mask_region_indices: Mask 区域索引 [B, seq_len]，True 表示 mask 区域
        mask_attention_weight: Mask 区域注意力权重倍数
    """
    batch_size, _, _ = (
        hidden_states.shape
        if encoder_hidden_states is None
        else encoder_hidden_states.shape
    )

    # 计算 Q, K, V
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    inner_dim = key.shape[-1]
    head_dim = inner_dim // attn.heads

    query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)

    # 处理 encoder_hidden_states（双流注意力）
    if encoder_hidden_states is not None:
        encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
        encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
        encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

        encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)

        if attn.norm_added_q is not None:
            encoder_hidden_states_query_proj = attn.norm_added_q(
                encoder_hidden_states_query_proj
            )
        if attn.norm_added_k is not None:
            encoder_hidden_states_key_proj = attn.norm_added_k(
                encoder_hidden_states_key_proj
            )

        # 拼接 text 和 image tokens
        query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
        key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
        value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)

    # 应用旋转位置编码
    if image_rotary_emb is not None:
        from diffusers.models.embeddings import apply_rotary_emb
        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)

    # 🎯 核心：构建 Mask 区域的注意力增强 mask
    if mask_region_indices is not None and attention_mask is None:
        seq_len = query.shape[2]
        
        # mask_region_indices 只包含 image tokens 的 mask
        image_mask = mask_region_indices[0]  # [image_seq_len]
        image_seq_len = image_mask.shape[0]
        text_seq_len = seq_len - image_seq_len
        
        # 创建完整序列的 mask：前面的 text tokens 为 False
        full_mask = torch.zeros(seq_len, dtype=torch.bool, device=query.device)
        full_mask[text_seq_len:] = image_mask
        
        # 创建注意力偏置矩阵
        attention_bias = torch.zeros(
            batch_size, 1, seq_len, seq_len,
            device=query.device, dtype=query.dtype
        )
        
        # 对 mask 区域的 key 增加注意力权重
        attention_bias[:, :, :, full_mask] = torch.log(
            torch.tensor(mask_attention_weight, device=query.device, dtype=query.dtype)
        )
        
        attention_mask = attention_bias

    # 执行注意力计算
    hidden_states = F.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False, attn_mask=attention_mask
    )
    hidden_states = hidden_states.transpose(1, 2).reshape(
        batch_size, -1, attn.heads * head_dim
    )
    hidden_states = hidden_states.to(query.dtype)

    # 分离 encoder_hidden_states 和 hidden_states
    if encoder_hidden_states is not None:
        encoder_hidden_states, hidden_states = (
            hidden_states[:, : encoder_hidden_states.shape[1]],
            hidden_states[:, encoder_hidden_states.shape[1] :],
        )

        # 输出投影
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)  # dropout
        encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        return (hidden_states, encoder_hidden_states)
    else:
        return hidden_states


def patch_transformer_attention(pipe, mask_region_indices=None, mask_attention_weight=2.0):
    """
    Patch Transformer 的 attention 机制以支持 mask 区域加权
    
    Args:
        pipe: FluxFillPipeline 实例
        mask_region_indices: Mask 区域索引 [B, seq_len]
        mask_attention_weight: Mask 区域注意力权重倍数
    """
    # 保存 model_config 到 pipe
    pipe._model_config = {
        'mask_region_indices': mask_region_indices,
        'mask_attention_weight': mask_attention_weight,
    }
    
    # 如果已经 patch 过，直接返回
    if hasattr(pipe, '_original_attn_forwards'):
        return
    
    # 保存所有 attention 层的原始 forward 方法
    pipe._original_attn_forwards = []
    
    # Patch transformer blocks
    for block in pipe.transformer.transformer_blocks:
        original_forward = block.attn.forward
        pipe._original_attn_forwards.append(original_forward)
        
        def create_patched_forward(attn_module, orig_forward):
            def patched_forward(hidden_states, encoder_hidden_states=None, 
                               attention_mask=None, image_rotary_emb=None, **kwargs):
                # 从 pipe 获取 model_config
                model_config = getattr(pipe, '_model_config', None) or {}
                mask_region_indices = model_config.get('mask_region_indices', None)
                mask_attention_weight = model_config.get('mask_attention_weight', 1.0)
                
                # 如果有 mask_region_indices，使用自定义 attention
                if mask_region_indices is not None:
                    return custom_attn_forward(
                        attn_module,
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        image_rotary_emb=image_rotary_emb,
                        mask_region_indices=mask_region_indices,
                        mask_attention_weight=mask_attention_weight,
                    )
                else:
                    # 否则使用原始 forward
                    return orig_forward(hidden_states, encoder_hidden_states, 
                                      attention_mask, image_rotary_emb, **kwargs)
            return patched_forward
        
        block.attn.forward = create_patched_forward(block.attn, original_forward)


def unpatch_transformer_attention(pipe):
    """
    恢复 Transformer 的原始 attention 机制
    
    Args:
        pipe: FluxFillPipeline 实例
    """
    if not hasattr(pipe, '_original_attn_forwards'):
        return
    
    # 恢复原始 forward 方法
    for i, block in enumerate(pipe.transformer.transformer_blocks):
        if i < len(pipe._original_attn_forwards):
            block.attn.forward = pipe._original_attn_forwards[i]
    
    # 清理
    delattr(pipe, '_original_attn_forwards')
    if hasattr(pipe, '_model_config'):
        delattr(pipe, '_model_config')

# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img.retrieve_latents
def retrieve_latents(
    encoder_output: torch.Tensor, generator: Optional[torch.Generator] = None, sample_mode: str = "sample"
):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")

def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu

@torch.no_grad()
def pipeline_with_logprob(
    self,
    prompt: Union[str, List[str]] = None,  # Redux模式下可选，如果不提供则必须提供 prompt_embeds
    prompt_2: Optional[Union[str, List[str]]] = None,
    image: Optional[torch.FloatTensor] = None,  # 目标图像（需要修复/扩展的图像）
    mask_image: Optional[torch.FloatTensor] = None,  # mask 图像（白色区域为需要填充的区域）
    masked_image_latents: Optional[torch.FloatTensor] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    strength: float = 1.0,
    num_inference_steps: int = 50,
    sigmas: Optional[List[float]] = None,
    guidance_scale: float = 30.0,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,  # Redux输出：图像特征嵌入（替代文本）
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,  # Redux输出：池化后的图像特征
    output_type: Optional[str] = "pil",
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 512,
    noise_level: float = 0.7,
    # 【新增】Weighted Attention 参数
    mask_region_indices: Optional[torch.Tensor] = None,  # Mask 区域索引 [B, seq_len]
    mask_attention_weight: float = 2.0,  # Mask 区域注意力权重倍数
):
    """
    FluxFill + Redux 的 pipeline，使用参考图像特征替代文本条件
    
    参数说明：
    - image: 目标图像（待编辑的图像），会与参考图像拼接成 diptych（双联画）
    - mask_image: mask 图像，指定需要填充/编辑的区域
    - prompt_embeds & pooled_prompt_embeds: 来自 FluxPriorReduxPipeline 提取的参考图像特征
      使用方式: 
        redux = FluxPriorReduxPipeline.from_pretrained(...)
        pipe_prior_output = redux(reference_image)
        pipeline_with_logprob(self, image=target_image, mask_image=mask, **pipe_prior_output)
    - mask_region_indices: 【新增】Mask 区域索引，用于加权注意力
    - mask_attention_weight: 【新增】Mask 区域注意力权重倍数
    """
    # 【新增】如果提供了 mask_region_indices，patch transformer attention
    use_weighted_attention = mask_region_indices is not None
    if use_weighted_attention:
        patch_transformer_attention(self, mask_region_indices, mask_attention_weight)
    
    try:
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        # Redux模式下，prompt可选但必须提供prompt_embeds
        if prompt_embeds is None and prompt is None:
            raise ValueError("Either prompt or prompt_embeds must be provided for Redux mode")
        
        self.check_inputs(
            prompt,
            prompt_2,
            strength,
            height,
            width,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
            image=image,
            mask_image=mask_image,
            masked_image_latents=masked_image_latents,
        )

        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        self._interrupt = False

        # 预处理初始图像（目标图像）
        init_image = self.image_processor.preprocess(image, height=height, width=width)
        init_image = init_image.to(dtype=torch.float32)

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            # Redux模式：从 prompt_embeds 获取 batch_size
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # 3. Prepare prompt embeddings
        # Redux模式：如果已提供 prompt_embeds，则跳过文本编码；否则使用文本编码
        if prompt_embeds is None:
            lora_scale = (
                self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
            )
            (
                prompt_embeds,
                pooled_prompt_embeds,
                text_ids,
            ) = self.encode_prompt(
                prompt=prompt,
                prompt_2=prompt_2,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                lora_scale=lora_scale,
            )
        else:
            # Redux模式：使用提供的图像特征嵌入
            # 确保 prompt_embeds 和 pooled_prompt_embeds 在正确的设备上
            prompt_embeds = prompt_embeds.to(device=device)
            pooled_prompt_embeds = pooled_prompt_embeds.to(device=device)
            
            # 为 Redux 特征创建 text_ids（与文本编码时的格式保持一致）
            # text_ids 用于位置编码，shape: (seq_len, 3)
            text_seq_len = prompt_embeds.shape[1]
            text_ids = torch.zeros(text_seq_len, 3, device=device, dtype=prompt_embeds.dtype)

        # 4. Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = (int(height) // self.vae_scale_factor // 2) * (int(width) // self.vae_scale_factor // 2)
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        # 根据 strength 调整 timesteps
        timesteps, num_inference_steps = self.get_timesteps(num_inference_steps, strength, device)

        if num_inference_steps < 1:
            raise ValueError(
                f"After adjusting the num_inference_steps by strength parameter: {strength}, the number of pipeline"
                f"steps is {num_inference_steps} which is < 1 and not appropriate for this pipeline."
            )
        latent_timestep = timesteps[:1].repeat(batch_size * num_images_per_prompt)

        # 5. Prepare latent variables
        num_channels_latents = self.vae.config.latent_channels
        latents, latent_image_ids = self.prepare_latents(
            init_image,
            latent_timestep,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        # 6. Prepare mask and masked image latents
        if masked_image_latents is not None:
            masked_image_latents = masked_image_latents.to(latents.device)
        else:
            mask_image = self.mask_processor.preprocess(mask_image, height=height, width=width)

            masked_image = init_image * (1 - mask_image)
            masked_image = masked_image.to(device=device, dtype=prompt_embeds.dtype)

            height, width = init_image.shape[-2:]
            mask, masked_image_latents = self.prepare_mask_latents(
                mask_image,
                masked_image,
                batch_size,
                num_channels_latents,
                num_images_per_prompt,
                height,
                width,
                prompt_embeds.dtype,
                device,
                generator,
            )
            # 将 mask 和 masked_image_latents 拼接在一起
            masked_image_latents = torch.cat((masked_image_latents, mask), dim=-1)

        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # handle guidance
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None

        # 准备用于存储所有中间结果的列表
        all_latents = [latents]
        all_log_probs = []

        # 7. Denoising loop
        # 核心去噪循环：使用 Redux 提取的图像特征（prompt_embeds & pooled_prompt_embeds）作为条件
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                # 将 latents 和 masked_image_latents 在序列维度拼接
                # 使用 Redux 提取的图像特征作为条件（encoder_hidden_states 和 pooled_projections）
                noise_pred = self.transformer(
                    hidden_states=torch.cat((latents, masked_image_latents), dim=2),
                    timestep=timestep / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,  # Redux 池化特征
                    encoder_hidden_states=prompt_embeds,  # Redux 图像特征嵌入
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    joint_attention_kwargs=self.joint_attention_kwargs,
                    return_dict=False,
                )[0]

                if noise_pred.isnan().any():
                    print("noise_pred contains NaN values")

                latents_dtype = latents.dtype

                # 使用 sde_step_with_logprob 替代原始的 scheduler.step
                latents, log_prob, _, _ = sde_step_with_logprob(
                    self.scheduler,
                    noise_pred.float(),
                    t.unsqueeze(0).repeat(latents.shape[0]),
                    latents.float(),
                    noise_level=noise_level,
                )

                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)

                all_latents.append(latents)
                all_log_probs.append(log_prob)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        # 8. Post-process the image
        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        latents = latents.to(dtype=self.vae.dtype)
        image = self.vae.decode(latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        # 返回图像、所有中间 latents、latent_ids、text_ids、所有 log_probs 以及 masked_image_latents
        return image, all_latents, latent_image_ids, text_ids, all_log_probs, masked_image_latents
    
    finally:
        # 【新增】恢复原始的 attention 机制
        if use_weighted_attention:
            unpatch_transformer_attention(self)
