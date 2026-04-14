"""
FluxFillPipeline with Latent Fusion

Extends FluxFillPipeline with latent-space token fusion/mixing during denoising.
At each denoising step, only the mask region retains the denoised latents,
while the non-mask region uses the original image latents (with matched noise).
"""

import torch
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Union

from diffusers import FluxFillPipeline
from diffusers.utils import (
    USE_PEFT_BACKEND,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
)
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
from diffusers.image_processor import PipelineImageInput
from PIL import Image

logger = logging.get_logger(__name__)


class FluxFillPipelineWithLatentFusion(FluxFillPipeline):
    """
    FluxFillPipeline with latent-space token fusion.

    At each denoising iteration:
    - Save the initial noise
    - After each step, blend denoised latents (mask region) with
      noised original latents (non-mask region)
    """

    @property
    def interrupt(self):
        return self._interrupt

    def _apply_latent_fusion(self, denoised_latents, initial_latents, mask):
        if mask.shape[1] == 1 and denoised_latents.shape[1] > 1:
            mask = mask.repeat(1, denoised_latents.shape[1], 1, 1)
        fused_latents = (1 - mask) * denoised_latents + mask * initial_latents
        return fused_latents

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        prompt_2: Optional[Union[str, List[str]]] = None,
        image: PipelineImageInput = None,
        mask_image: PipelineImageInput = None,
        masked_image_latents: Optional[torch.FloatTensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: List[int] = None,
        guidance_scale: float = 7.0,
        num_images_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        enable_latent_fusion: bool = True,
    ):
        if not hasattr(self, 'initial_latents'):
            self.initial_latents = None
        if not hasattr(self, 'latent_mask'):
            self.latent_mask = None
        self._interrupt = False

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        lora_scale = (
            joint_attention_kwargs.get("scale", None)
            if joint_attention_kwargs is not None else None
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

        num_channels_latents = self.vae.config.latent_channels
        latents, latent_image_ids = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        if enable_latent_fusion:
            self.initial_noise = latents.clone()

        if masked_image_latents is not None:
            masked_image_latents = masked_image_latents.to(
                device=latents.device, dtype=latents.dtype
            )
        else:
            image = self.image_processor.preprocess(image, height=height, width=width)
            mask_image = self.mask_processor.preprocess(
                mask_image, height=height, width=width
            )

            masked_image = image * (1 - mask_image)
            masked_image = masked_image.to(device=device, dtype=prompt_embeds.dtype)

            height_for_mask, width_for_mask = image.shape[-2:]
            mask, masked_image_latents = self.prepare_mask_latents(
                mask_image,
                masked_image,
                batch_size,
                num_channels_latents,
                num_images_per_prompt,
                height_for_mask,
                width_for_mask,
                prompt_embeds.dtype,
                device,
                generator,
            )
            masked_image_latents = torch.cat(
                (masked_image_latents, mask), dim=-1
            )

            if enable_latent_fusion:
                image_for_fusion = image.to(
                    device=device, dtype=prompt_embeds.dtype
                )
                if isinstance(generator, list):
                    image_latents_for_fusion = [
                        self.vae.encode(
                            image_for_fusion[i:i + 1]
                        ).latent_dist.sample(generator[i])
                        for i in range(image_for_fusion.shape[0])
                    ]
                    image_latents_for_fusion = torch.cat(
                        image_latents_for_fusion, dim=0
                    )
                else:
                    image_latents_for_fusion = self.vae.encode(
                        image_for_fusion
                    ).latent_dist.sample(generator)

                image_latents_for_fusion = (
                    (image_latents_for_fusion - self.vae.config.shift_factor)
                    * self.vae.config.scaling_factor
                )

                image_latents_for_fusion = self._pack_latents(
                    image_latents_for_fusion,
                    batch_size * num_images_per_prompt,
                    num_channels_latents,
                    height // self.vae_scale_factor,
                    width // self.vae_scale_factor,
                )
                self.image_latents_for_fusion = image_latents_for_fusion

        if enable_latent_fusion and mask_image is not None:
            packed_latent_height = (height // self.vae_scale_factor) // 2
            packed_latent_width = (width // self.vae_scale_factor) // 2

            if isinstance(mask_image, torch.Tensor):
                mask_for_fusion = mask_image.to(
                    device=device, dtype=self.dtype
                )
            else:
                mask_for_fusion = self.mask_processor.preprocess(mask_image)
                mask_for_fusion = mask_for_fusion.to(
                    device=device, dtype=self.dtype
                )

            if mask_for_fusion.dim() == 3:
                mask_for_fusion = mask_for_fusion.unsqueeze(0)
            elif mask_for_fusion.dim() == 2:
                mask_for_fusion = mask_for_fusion.unsqueeze(0).unsqueeze(0)

            self.latent_mask = torch.nn.functional.interpolate(
                mask_for_fusion,
                size=(packed_latent_height, packed_latent_width),
                mode='bilinear',
                align_corners=False
            )
            self.latent_mask = (self.latent_mask > 0.5).float()
            self.latent_mask = 1.0 - self.latent_mask

            if self.latent_mask.shape[0] != batch_size * num_images_per_prompt:
                self.latent_mask = self.latent_mask.repeat(
                    batch_size * num_images_per_prompt, 1, 1, 1
                )

        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        image_seq_len = latent_image_ids.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.base_image_seq_len,
            self.scheduler.config.max_image_seq_len,
            self.scheduler.config.base_shift,
            self.scheduler.config.max_shift,
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            timesteps,
            sigmas,
            mu=mu,
        )
        num_warmup_steps = max(
            len(timesteps) - num_inference_steps * self.scheduler.order, 0
        )
        self._num_timesteps = len(timesteps)

        if self.transformer.config.guidance_embeds:
            guidance = torch.full(
                [1], guidance_scale, device=device, dtype=torch.float32
            )
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None

        if masked_image_latents.dtype != latents.dtype:
            masked_image_latents = masked_image_latents.to(latents.dtype)

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                noise_pred = self.transformer(
                    hidden_states=torch.cat(
                        (latents, masked_image_latents), dim=2
                    ),
                    timestep=timestep / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    joint_attention_kwargs=joint_attention_kwargs,
                    return_dict=False,
                )[0]

                latents_dtype = latents.dtype
                latents = self.scheduler.step(
                    noise_pred, t, latents, return_dict=False
                )[0]

                if (enable_latent_fusion and self.latent_mask is not None
                        and hasattr(self, 'image_latents_for_fusion')):
                    init_latents_proper = self.image_latents_for_fusion.clone()

                    if i < len(timesteps) - 1:
                        noise_timestep = timesteps[i + 1]
                        init_latents_proper = self.scheduler.scale_noise(
                            init_latents_proper,
                            torch.tensor([noise_timestep], device=device),
                            self.initial_noise
                        )

                    packed_mask = self.latent_mask.squeeze(1)
                    packed_mask = packed_mask.reshape(
                        packed_mask.shape[0], -1, 1
                    )
                    packed_mask = packed_mask.to(
                        dtype=latents.dtype, device=latents.device
                    )
                    init_latents_proper = init_latents_proper.to(
                        dtype=latents.dtype, device=latents.device
                    )

                    latents = (
                        (1 - packed_mask) * latents
                        + packed_mask * init_latents_proper
                    )

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_output = callback_on_step_end(
                        self, i, t, callback_kwargs
                    )
                    latents = callback_output.pop("latents", latents)
                    prompt_embeds = callback_output.pop(
                        "prompt_embeds", prompt_embeds
                    )

                if (i == len(timesteps) - 1 or
                        ((i + 1) > num_warmup_steps
                         and (i + 1) % self.scheduler.order == 0)):
                    progress_bar.update()

        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(
                latents, height, width, self.vae_scale_factor,
            )
            latents = (
                (latents / self.vae.config.scaling_factor)
                + self.vae.config.shift_factor
            )
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(
                image, output_type=output_type
            )

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)
        return FluxPipelineOutput(images=image)


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.16,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


def retrieve_timesteps(
    scheduler,
    num_inference_steps=None,
    device=None,
    timesteps=None,
    sigmas=None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed.")

    if timesteps is not None:
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps

    return timesteps, num_inference_steps
