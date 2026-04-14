"""
ImageUniDG - Universal Defect Generation Model

Core inference class that combines:
- FLUX.1-Fill-dev for inpainting
- FLUX.1-Redux-dev for reference image conditioning
- Sobel edge detection for boundary enhancement
- Weighted mask attention for defect placement
- Adaptive head attention for per-head importance
- SAM2 for foreground segmentation (optional)
- Latent token fusion (optional)
- Automatic mask generation from templates
"""

import logging
import os
import random
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as TF
from PIL import Image
from diffusers import FluxFillPipeline, FluxPriorReduxPipeline

from .attention import custom_attn_forward, custom_attn_adaptive_head_forward
from .sobel import LearnableSobelLayer
from .pipeline_latent_fusion import FluxFillPipelineWithLatentFusion
from .mask_optimizer import MaskBasedBatchOptimizer
from .utils import (
    crop_back, crop_back_s1, crop_original,
    get_bbox_from_mask, expand_bbox, pad_to_square,
    box2squre, expand_image_mask,
)

logger = logging.getLogger(__name__)

# SAM2 optional import
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False


class ImageUniDG:
    """
    Universal Defect Generation model.

    Args:
        flux_model_path: Path to FLUX.1-Fill-dev model
        lora_weights_path: Path to LoRA weights (empty string to skip)
        redux_model_path: Path to FLUX.1-Redux-dev model
        device: Torch device string
        dtype: Torch dtype
        use_learnable_sobel_layer: Enable Sobel edge detection
        use_weighted_mask_attention: Enable weighted mask attention
        mask_attention_weight: Attention weight multiplier for mask region
        sobel_edge_strength: Sobel edge overlay strength
        use_adaptive_head: Enable adaptive per-head attention weighting
        adaptive_head_strength: Strength of adaptive head weighting [0, 1]
        use_latent_token_fusion: Enable latent-space token fusion
        template_folder: Path to contour template images for mask generation
        sam2_checkpoint: Path to SAM2 checkpoint
        sam2_config: Path to SAM2 config YAML
        enable_sam2: Enable SAM2 foreground segmentation
    """

    def __init__(
        self,
        flux_model_path: str,
        redux_model_path: str,
        lora_weights_path: str = "",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        use_learnable_sobel_layer: bool = True,
        use_weighted_mask_attention: bool = True,
        mask_attention_weight: float = 2.0,
        sobel_edge_strength: float = 1.0,
        use_adaptive_head: bool = False,
        adaptive_head_strength: float = 0.5,
        use_latent_token_fusion: bool = False,
        template_folder: Optional[str] = None,
        sam2_checkpoint: Optional[str] = None,
        sam2_config: Optional[str] = None,
        enable_sam2: bool = False,
    ):
        self.flux_model_path = flux_model_path
        self.lora_weights_path = lora_weights_path
        self.redux_model_path = redux_model_path
        self.device = device
        self.dtype = dtype
        self.size = (768, 768)

        # Mask template optimizer
        self.mask_optimizer = MaskBasedBatchOptimizer(
            template_folder=template_folder
        )

        # Feature toggles
        self.use_learnable_sobel_layer = use_learnable_sobel_layer
        self.use_weighted_mask_attention = use_weighted_mask_attention
        self.mask_attention_weight = mask_attention_weight
        self.sobel_edge_strength = sobel_edge_strength
        self.use_adaptive_head = use_adaptive_head
        self.adaptive_head_strength = adaptive_head_strength
        self.use_latent_token_fusion = use_latent_token_fusion

        # SAM2 config
        self.sam2_checkpoint = sam2_checkpoint
        self.sam2_config = sam2_config
        self.enable_sam2 = enable_sam2 and SAM2_AVAILABLE
        self.sam2_predictor = None

        # Initialize Sobel layer
        if self.use_learnable_sobel_layer:
            print("Initializing Sobel Edge Detection Layer...")
            self.sobel_layer = LearnableSobelLayer().to(device).to(dtype)
            print("✓ Sobel Layer initialized")

        # Initialize models
        self._init_models()

        # Initialize SAM2
        if self.enable_sam2:
            self._init_sam2()

        # Patch transformer attention if needed
        if self.use_weighted_mask_attention:
            print("Patching Transformer for Weighted Mask Attention...")
            self._patch_transformer_attention()
            print("✓ Transformer patched successfully")

    def _init_models(self):
        print(f"Loading models on {self.device}")

        if self.use_latent_token_fusion:
            self.pipe = FluxFillPipelineWithLatentFusion.from_pretrained(
                self.flux_model_path, torch_dtype=self.dtype
            ).to(self.device)
        else:
            self.pipe = FluxFillPipeline.from_pretrained(
                self.flux_model_path, torch_dtype=self.dtype
            ).to(self.device)

        if self.lora_weights_path:
            print(f"Loading LoRA weights from {self.lora_weights_path}")
            self.pipe.load_lora_weights(self.lora_weights_path)
        else:
            print("No LoRA weights provided, using base model")

        self.redux = FluxPriorReduxPipeline.from_pretrained(
            self.redux_model_path
        ).to(dtype=self.dtype).to(self.device)

        print("✓ Models loaded successfully")

    def _init_sam2(self):
        if not SAM2_AVAILABLE:
            logger.warning("SAM2 not installed, disabling foreground segmentation")
            self.enable_sam2 = False
            return
        if not self.sam2_checkpoint or not os.path.exists(self.sam2_checkpoint):
            logger.warning(f"SAM2 checkpoint not found: {self.sam2_checkpoint}")
            self.enable_sam2 = False
            return
        try:
            print(f"Initializing SAM2 (checkpoint: {self.sam2_checkpoint})")
            sam2_model = build_sam2(
                self.sam2_config, self.sam2_checkpoint, device=self.device
            )
            self.sam2_predictor = SAM2ImagePredictor(sam2_model)
            print("✓ SAM2 initialized")
        except Exception as e:
            logger.error(f"SAM2 init failed: {e}")
            self.enable_sam2 = False
            self.sam2_predictor = None

    def _patch_transformer_attention(self):
        """Patch transformer attention layers for weighted mask attention."""
        self.pipe._model_config = None
        self.original_attn_forwards = []

        for block in self.pipe.transformer.transformer_blocks:
            original_forward = block.attn.forward
            self.original_attn_forwards.append(original_forward)

            def create_patched_forward(attn_module, orig_forward):
                def patched_forward(hidden_states, encoder_hidden_states=None,
                                    attention_mask=None, image_rotary_emb=None, **kwargs):
                    model_config = getattr(self.pipe, '_model_config', None) or {}
                    mask_region_indices = model_config.get('mask_region_indices', None)
                    maw = model_config.get('mask_attention_weight', 1.0)

                    if mask_region_indices is not None:
                        if self.use_adaptive_head:
                            ahs = model_config.get('adaptive_head_strength', 0.5)
                            return custom_attn_adaptive_head_forward(
                                attn_module, hidden_states=hidden_states,
                                encoder_hidden_states=encoder_hidden_states,
                                attention_mask=attention_mask,
                                image_rotary_emb=image_rotary_emb,
                                mask_region_indices=mask_region_indices,
                                mask_attention_weight=maw,
                                adaptive_head_strength=ahs,
                            )
                        else:
                            return custom_attn_forward(
                                attn_module, hidden_states=hidden_states,
                                encoder_hidden_states=encoder_hidden_states,
                                attention_mask=attention_mask,
                                image_rotary_emb=image_rotary_emb,
                                mask_region_indices=mask_region_indices,
                                mask_attention_weight=maw,
                            )
                    else:
                        return orig_forward(
                            hidden_states, encoder_hidden_states,
                            attention_mask, image_rotary_emb, **kwargs
                        )
                return patched_forward

            block.attn.forward = create_patched_forward(block.attn, original_forward)

    # ---- Sobel edge helpers ----
    def _apply_sobel_edge_to_target(self, tar_image, ref_image, tar_mask):
        ref_tensor = torch.from_numpy(ref_image).permute(2, 0, 1).unsqueeze(0)
        ref_tensor = ref_tensor.to(self.device).to(self.dtype) / 255.0
        edge_ref = self.sobel_layer(ref_tensor)

        if tar_mask.sum() > 0:
            y1, y2, x1, x2 = get_bbox_from_mask(tar_mask)
            target_h, target_w = y2 - y1, x2 - x1
            scaled_edge = TF.interpolate(
                edge_ref, size=(target_h, target_w),
                mode='bilinear', align_corners=False
            )
            edge_for_tar = torch.zeros(
                1, 1, tar_image.shape[0], tar_image.shape[1],
                device=edge_ref.device, dtype=edge_ref.dtype
            )
            edge_for_tar[0, 0, y1:y2, x1:x2] = scaled_edge.squeeze(0).squeeze(0)
            edge_np = edge_for_tar.squeeze().float().cpu().numpy()
            edge_np = (edge_np * 255).astype(np.uint8)
            edge_3ch = np.stack([edge_np] * 3, axis=-1)
            tar_mask_3ch = np.stack([tar_mask] * 3, axis=-1)
            result = tar_image.astype(np.float32) + edge_3ch.astype(np.float32) * tar_mask_3ch * self.sobel_edge_strength
            return np.clip(result, 0, 255).astype(np.uint8)
        return tar_image

    def _extract_ref_mask_from_image(self, ref_image, threshold=0.95):
        ref_norm = ref_image.astype(np.float32) / 255.0
        brightness = ref_norm.mean(axis=2)
        return (brightness < threshold).astype(np.float32)

    # ---- SAM2 helpers ----
    def _extract_point_prompts_from_mask(self, ref_mask, num_points=5,
                                          strategy="centroid_and_random"):
        if ref_mask.max() > 1:
            ref_mask = (ref_mask > 128).astype(np.uint8)
        fg_coords = np.argwhere(ref_mask > 0)
        if len(fg_coords) == 0:
            h, w = ref_mask.shape
            return np.array([[w // 2, h // 2]]), np.array([1])

        points = []
        if strategy in ("centroid", "centroid_and_random"):
            cy, cx = fg_coords.mean(axis=0)
            points.append([cx, cy])
        if strategy in ("random", "centroid_and_random"):
            n = num_points - len(points)
            idx = np.random.choice(len(fg_coords), min(n, len(fg_coords)), replace=False)
            for i in idx:
                y, x = fg_coords[i]
                points.append([x, y])

        return np.array(points, dtype=np.float32), np.ones(len(points), dtype=np.int32)

    def _segment_foreground_with_sam2(self, tar_image, ref_mask, num_points=5):
        if not self.enable_sam2 or self.sam2_predictor is None:
            return np.ones(tar_image.shape[:2], dtype=np.uint8) * 255
        try:
            points, labels = self._extract_point_prompts_from_mask(ref_mask, num_points)
            self.sam2_predictor.set_image(tar_image)
            masks, scores, _ = self.sam2_predictor.predict(
                point_coords=points, point_labels=labels, multimask_output=True
            )
            best = masks[np.argmax(scores)]
            kernel = np.ones((5, 5), np.uint8)
            best = cv2.morphologyEx(best.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            best = cv2.morphologyEx(best, cv2.MORPH_OPEN, kernel)
            return (best * 255).astype(np.uint8)
        except Exception as e:
            logger.error(f"SAM2 segmentation failed: {e}")
            return np.ones(tar_image.shape[:2], dtype=np.uint8) * 255

    # ---- Mask region indices for attention ----
    def _compute_mask_region_indices(self, tar_mask, ref_image, image_size=(768, 768)):
        total_scale = 8 * 2  # vae_scale * pack_scale = 16
        latent_h = image_size[0] // total_scale
        latent_w = image_size[1] // total_scale

        ref_mask = self._extract_ref_mask_from_image(ref_image, threshold=0.95)
        ref_mask_latent = cv2.resize(ref_mask, (latent_w, latent_h), interpolation=cv2.INTER_AREA)
        left_region = ref_mask_latent > 0.5

        tar_mask_latent = cv2.resize(tar_mask.astype(np.float32), (latent_w, latent_h), interpolation=cv2.INTER_AREA)
        right_region = tar_mask_latent > 0.5

        full_mask_grid = np.concatenate([left_region, right_region], axis=1)
        mask_flat = full_mask_grid.flatten()
        return torch.from_numpy(mask_flat).to(self.device)

    # ---- Main inference ----
    def process_images(
        self,
        target_image: Union[Image.Image, np.ndarray],
        reference_mask: Union[Image.Image, np.ndarray],
        reference_image: Union[Image.Image, np.ndarray],
        target_mask: Optional[Union[Image.Image, np.ndarray]] = None,
        num_inference_steps: int = 28,
        seed: int = 42,
        guidance_scale: float = 3.5,
        blend_method: str = "crop_original",
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Generate defect on target image using reference defect.

        Args:
            target_image: Target image to add defect to
            reference_mask: Mask highlighting defect region in reference image (white = defect)
            reference_image: Reference image containing the defect
            target_mask: Mask specifying where to place the defect on the target image
                         (white = defect region). If None, auto-generates using template
                         library and optional SAM2 foreground segmentation (requires
                         template_folder to be configured).
            num_inference_steps: Denoising steps
            seed: Random seed
            guidance_scale: Classifier-free guidance scale
            blend_method: 'crop_original', 'gaussian', or 'none'

        Returns:
            (result_image, used_mask): Generated image and the mask used
        """
        try:
            # Convert inputs to numpy
            if isinstance(target_image, Image.Image):
                tar_image = np.asarray(target_image.convert("RGB"))
            else:
                tar_image = target_image

            if isinstance(reference_mask, Image.Image):
                ref_mask = np.asarray(reference_mask.convert("L"))
            else:
                ref_mask = reference_mask

            if isinstance(reference_image, Image.Image):
                ref_image = np.asarray(reference_image.convert("RGB"))
            else:
                ref_image = reference_image

            auto_generated_mask = target_mask is None

            if target_mask is None:
                if self.enable_sam2:
                    foreground_mask = self._segment_foreground_with_sam2(tar_image, ref_mask)
                else:
                    foreground_mask = np.ones_like(tar_image[:, :, 0], dtype=np.uint8) * 255

                tar_mask = self.mask_optimizer.generate_multiple_masks_in_target(
                    target_mask=foreground_mask, reference_mask=ref_mask,
                    num_masks=5, contours_per_mask=(1, 1), template_probability=0.4
                )
                tar_mask = random.choice(tar_mask)
            else:
                if isinstance(target_mask, Image.Image):
                    tar_mask = np.asarray(target_mask.convert("L"))
                else:
                    tar_mask = target_mask

            tar_mask_copy = tar_mask.copy()
            tar_mask = np.where(tar_mask > 128, 1, 0).astype(np.uint8)
            ref_mask = np.where(ref_mask > 128, 1, 0).astype(np.uint8)

            # Resize ref to match target
            if ref_image.shape[:2] != tar_image.shape[:2]:
                ref_image = cv2.resize(ref_image, (tar_image.shape[1], tar_image.shape[0]))
                ref_mask = cv2.resize(ref_mask, (tar_image.shape[1], tar_image.shape[0]))
            else:
                ref_mask = cv2.resize(ref_mask, (tar_image.shape[1], tar_image.shape[0]))

            # Handle empty mask
            if tar_mask.sum() == 0:
                if auto_generated_mask:
                    full_mask = np.ones_like(tar_image[:, :, 0], dtype=np.uint8) * 255
                    tar_mask = self.mask_optimizer.generate_multiple_masks_in_target(
                        target_mask=full_mask, reference_mask=ref_mask,
                        num_masks=5, contours_per_mask=(1, 1), template_probability=0.4
                    )
                    tar_mask = random.choice(tar_mask)
                    tar_mask_copy = tar_mask.copy()
                    tar_mask = np.where(tar_mask > 128, 1, 0).astype(np.uint8)
                    if tar_mask.sum() == 0:
                        raise ValueError("Generated mask is empty")
                else:
                    raise ValueError("Empty mask provided")

            if tar_mask.shape != tar_image.shape[:2]:
                tar_mask = cv2.resize(tar_mask, (tar_image.shape[1], tar_image.shape[0]))

            # Dilate mask
            kernel = np.ones((7, 7), np.uint8)
            tar_mask = cv2.dilate(tar_mask, kernel, iterations=2)

            # Crop region
            tar_box_yyxx = get_bbox_from_mask(tar_mask)
            tar_box_yyxx = expand_bbox(tar_mask, tar_box_yyxx, ratio=1.2)
            tar_box_yyxx_crop = expand_bbox(tar_image, tar_box_yyxx, ratio=2.0)
            tar_box_yyxx_crop = box2squre(tar_image, tar_box_yyxx_crop)

            y1, y2, x1, x2 = tar_box_yyxx_crop
            old_tar_image = tar_image.copy()

            tar_image = tar_image[y1:y2, x1:x2, :]
            tar_mask = tar_mask[y1:y2, x1:x2]
            H1, W1 = tar_image.shape[0], tar_image.shape[1]

            tar_image = pad_to_square(tar_image, pad_value=255)
            tar_mask = pad_to_square(tar_mask, pad_value=0)
            H2, W2 = tar_image.shape[0], tar_image.shape[1]

            tar_image = cv2.resize(tar_image, self.size)
            tar_mask = cv2.resize(tar_mask, self.size)
            tar_mask_for_attention = tar_mask.copy()

            # Process reference image
            ref_box_yyxx = get_bbox_from_mask(ref_mask)
            if ref_box_yyxx is None or ref_box_yyxx[0] >= ref_box_yyxx[1] or ref_box_yyxx[2] >= ref_box_yyxx[3]:
                masked_ref_image = cv2.resize(ref_image, self.size)
            else:
                y1r, y2r, x1r, x2r = ref_box_yyxx
                y1r, y2r = max(0, y1r), min(ref_image.shape[0], y2r)
                x1r, x2r = max(0, x1r), min(ref_image.shape[1], x2r)
                if y2r <= y1r or x2r <= x1r:
                    masked_ref_image = cv2.resize(ref_image, self.size)
                else:
                    ref_mask_3 = np.stack([ref_mask] * 3, -1)
                    masked_ref_image = ref_image * ref_mask_3 + np.ones_like(ref_image) * 255 * (1 - ref_mask_3)
                    masked_ref_image = masked_ref_image[y1r:y2r, x1r:x2r, :]
                    ref_mask_crop = ref_mask[y1r:y2r, x1r:x2r]
                    if masked_ref_image.size == 0:
                        masked_ref_image = cv2.resize(ref_image, self.size)
                    else:
                        masked_ref_image, ref_mask_crop = expand_image_mask(masked_ref_image, ref_mask_crop, ratio=1.3)
                        masked_ref_image = pad_to_square(masked_ref_image, pad_value=255, random=False)
                        masked_ref_image = cv2.resize(masked_ref_image.astype(np.uint8), self.size).astype(np.uint8)

            # Apply Sobel edge detection
            if self.use_learnable_sobel_layer:
                tar_image = self._apply_sobel_edge_to_target(tar_image, masked_ref_image, tar_mask_for_attention)

            # Redux processing
            pipe_prior_output = self.redux(Image.fromarray(masked_ref_image))

            # Create diptych
            diptych = np.concatenate([masked_ref_image, tar_image], axis=1)
            tar_mask_3ch = np.stack([tar_mask] * 3, -1)
            mask_black = np.zeros_like(tar_image)
            mask_diptych = np.concatenate([mask_black, tar_mask_3ch], axis=1)

            diptych = Image.fromarray(diptych)
            mask_diptych[mask_diptych == 1] = 255
            mask_diptych = Image.fromarray(mask_diptych)

            # Weighted attention config
            if self.use_weighted_mask_attention:
                mask_region_indices = self._compute_mask_region_indices(
                    tar_mask=tar_mask_for_attention,
                    ref_image=masked_ref_image,
                    image_size=self.size,
                )
                self.pipe._model_config = {
                    'mask_region_indices': mask_region_indices.unsqueeze(0),
                    'mask_attention_weight': self.mask_attention_weight,
                    'adaptive_head_strength': self.adaptive_head_strength,
                }
            else:
                self.pipe._model_config = None

            # Inference
            generator = torch.Generator(self.device).manual_seed(seed)
            try:
                edited_image = self.pipe(
                    image=diptych,
                    mask_image=mask_diptych,
                    height=mask_diptych.size[1],
                    width=mask_diptych.size[0],
                    max_sequence_length=512,
                    generator=generator,
                    num_inference_steps=num_inference_steps,
                    **pipe_prior_output,
                ).images[0]
            finally:
                if self.use_weighted_mask_attention:
                    self.pipe._model_config = None

            # Crop right half
            width_img, height_img = edited_image.size
            edited_image = edited_image.crop((width_img // 2, 0, width_img, height_img))
            edited_image = np.array(edited_image)

            # Blend back
            try:
                if blend_method == 'gaussian':
                    edited_image = crop_back_s1(
                        edited_image, old_tar_image.copy(),
                        np.array([H1, W1, H2, W2]),
                        np.array(tar_box_yyxx_crop),
                        is_histogram_refine=True,
                        tar_mask_original=tar_mask_copy,
                    )
                elif blend_method == 'crop_original':
                    tmf = tar_mask_copy.copy()
                    if tmf.max() <= 1:
                        tmf = (tmf * 255).astype(np.uint8)
                    edited_image = crop_original(
                        edited_image, old_tar_image.copy(),
                        np.array([H1, W1, H2, W2]),
                        np.array(tar_box_yyxx_crop), tmf,
                    )
                else:
                    edited_image = crop_back(
                        edited_image, old_tar_image.copy(),
                        np.array([H1, W1, H2, W2]),
                        np.array(tar_box_yyxx_crop),
                    )
            except Exception:
                y1, y2, x1, x2 = tar_box_yyxx_crop
                resized = cv2.resize(edited_image, (x2 - x1, y2 - y1))
                edited_image = old_tar_image.copy()
                edited_image[y1:y2, x1:x2, :] = resized

            return Image.fromarray(edited_image), Image.fromarray(tar_mask_copy)

        except Exception as e:
            print(f"Error processing images: {e}")
            import traceback
            traceback.print_exc()
            raise
