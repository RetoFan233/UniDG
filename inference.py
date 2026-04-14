"""
Gradio Interactive Interface for UniDG - Universal Defect Generation

Upload reference and target images with masks to synthesize realistic defects.
"""

import gradio as gr
import numpy as np
from PIL import Image
import torch
import os
import random
from datetime import datetime

from unidg import ImageUniDG

# Global model instance
model = None

# Cache directory
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def init_model(
    flux_model_path, lora_weights_path, redux_model_path,
    use_sobel, use_weighted_attention, mask_attention_weight,
    sobel_edge_strength, use_adaptive_head, adaptive_head_strength,
    use_latent_fusion, template_folder,
    enable_sam2, sam2_checkpoint, sam2_config,
):
    """Initialize the defect generation model."""
    global model
    try:
        if not lora_weights_path:
            lora_weights_path = ""

        if not os.path.exists(flux_model_path):
            return f"❌ FLUX model path does not exist: {flux_model_path}"
        if not os.path.exists(redux_model_path):
            return f"❌ Redux model path does not exist: {redux_model_path}"
        if lora_weights_path and not os.path.exists(lora_weights_path):
            return f"❌ LoRA weights path does not exist: {lora_weights_path}"
        if enable_sam2 and sam2_checkpoint and not os.path.exists(sam2_checkpoint):
            return f"❌ SAM2 checkpoint does not exist: {sam2_checkpoint}"

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Resolve template folder
        tf = template_folder.strip() if template_folder else None
        if tf and not os.path.exists(tf):
            tf = None

        model = ImageUniDG(
            flux_model_path=flux_model_path,
            lora_weights_path=lora_weights_path,
            redux_model_path=redux_model_path,
            device=device,
            dtype=torch.bfloat16,
            use_learnable_sobel_layer=use_sobel,
            use_weighted_mask_attention=use_weighted_attention,
            mask_attention_weight=mask_attention_weight,
            sobel_edge_strength=sobel_edge_strength,
            use_adaptive_head=use_adaptive_head,
            adaptive_head_strength=adaptive_head_strength,
            use_latent_token_fusion=use_latent_fusion,
            template_folder=tf,
            sam2_checkpoint=sam2_checkpoint if enable_sam2 else None,
            sam2_config=sam2_config if enable_sam2 else None,
            enable_sam2=enable_sam2,
        )

        status = f"✅ Model initialized successfully!\n"
        status += f"Device: {device}\n"
        status += f"Sobel: {'Enabled' if use_sobel else 'Disabled'}\n"
        status += f"Weighted Attention: {'Enabled' if use_weighted_attention else 'Disabled'}\n"
        status += f"SAM2: {'Enabled' if enable_sam2 else 'Disabled'}\n"
        status += f"Templates: {tf or 'None'}"
        return status

    except Exception as e:
        import traceback
        return f"❌ Model initialization failed!\n\nError: {e}\n\n{traceback.format_exc()}"


def generate_defect(
    reference_image, reference_mask, target_image, target_mask,
    num_inference_steps, seed, guidance_scale, blend_method, use_random_seed,
):
    """Generate defect synthesis."""
    global model

    if model is None:
        return None, None, "❌ Please initialize the model first!"
    if reference_image is None:
        return None, None, "❌ Please upload a reference image!"
    if reference_mask is None:
        return None, None, "❌ Please upload a reference mask!"
    if target_image is None:
        return None, None, "❌ Please upload a target image!"

    try:
        if use_random_seed:
            seed = random.randint(0, 1000000)
        seed = int(seed)

        # Convert to PIL
        for name, img in [("reference_image", reference_image),
                          ("reference_mask", reference_mask),
                          ("target_image", target_image)]:
            if isinstance(img, np.ndarray):
                pass  # ok

        if isinstance(reference_image, np.ndarray):
            reference_image = Image.fromarray(reference_image.astype(np.uint8))
        if isinstance(reference_mask, np.ndarray):
            reference_mask = Image.fromarray(reference_mask.astype(np.uint8))
        if isinstance(target_image, np.ndarray):
            target_image = Image.fromarray(target_image.astype(np.uint8))
        if target_mask is not None and isinstance(target_mask, np.ndarray):
            target_mask = Image.fromarray(target_mask.astype(np.uint8))

        if reference_image.mode != 'RGB':
            reference_image = reference_image.convert('RGB')
        if target_image.mode != 'RGB':
            target_image = target_image.convert('RGB')
        if reference_mask.mode != 'L':
            reference_mask = reference_mask.convert('L')
        if target_mask is not None and target_mask.mode != 'L':
            target_mask = target_mask.convert('L')

        result_image, generated_mask = model.process_images(
            target_image=target_image,
            reference_mask=reference_mask,
            reference_image=reference_image,
            target_mask=target_mask,
            num_inference_steps=num_inference_steps,
            seed=seed,
            guidance_scale=guidance_scale,
            blend_method=blend_method,
        )

        # Ensure RGB
        if isinstance(result_image, Image.Image):
            result_np = np.array(result_image)
            if result_np.max() < 10 and blend_method != 'crop_original':
                result_image, generated_mask = model.process_images(
                    target_image=target_image,
                    reference_mask=reference_mask,
                    reference_image=reference_image,
                    target_mask=target_mask,
                    num_inference_steps=num_inference_steps,
                    seed=seed,
                    guidance_scale=guidance_scale,
                    blend_method='crop_original',
                )

        if isinstance(result_image, Image.Image) and result_image.mode != 'RGB':
            result_image = result_image.convert('RGB')

        # Save results
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_image.save(os.path.join(CACHE_DIR, f"result_{ts}_seed{seed}.png"), format='PNG')
        generated_mask.save(os.path.join(CACHE_DIR, f"mask_{ts}_seed{seed}.png"), format='PNG')

        status = f"✅ Generation completed! (Seed: {seed})\n"
        status += f"Result size: {result_image.size}\nMask size: {generated_mask.size}"
        return result_image, generated_mask, status

    except Exception as e:
        import traceback
        return None, None, f"❌ Error: {e}\n\n{traceback.format_exc()}"


# ---- Gradio UI ----
with gr.Blocks(title="UniDG - Universal Defect Generation", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🔧 UniDG - Universal Defect Generation
    Upload reference and target images with masks to synthesize realistic defects.
    """)

    with gr.Tabs():
        # Tab 1: Model Configuration
        with gr.Tab("⚙️ Model Configuration"):
            gr.Markdown("### Model Paths and Settings")
            with gr.Row():
                with gr.Column():
                    flux_path = gr.Textbox(label="FLUX Model Path", placeholder="Path to FLUX.1-Fill-dev or HuggingFace model ID")
                    lora_path = gr.Textbox(label="LoRA Weights Path (optional)", value="", placeholder="Leave empty if not using LoRA")
                    redux_path = gr.Textbox(label="Redux Model Path", placeholder="Path to FLUX.1-Redux-dev")
                    template_folder_input = gr.Textbox(label="Template Folder (optional)", value="", placeholder="Path to contour template images folder")
                with gr.Column():
                    gr.Markdown("### Feature Toggles")
                    use_sobel = gr.Checkbox(label="Use Sobel Edge Detection", value=True)
                    use_weighted_attn = gr.Checkbox(label="Use Weighted Mask Attention", value=True)
                    use_adaptive = gr.Checkbox(label="Use Adaptive Head", value=False)
                    use_latent = gr.Checkbox(label="Use Latent Token Fusion", value=False)
                    enable_sam2 = gr.Checkbox(label="Enable SAM2 Foreground Segmentation", value=False)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Advanced Parameters")
                    mask_attn_weight = gr.Slider(1.0, 5.0, value=2.0, step=0.1, label="Mask Attention Weight")
                    sobel_strength = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Sobel Edge Strength")
                    adaptive_strength = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Adaptive Head Strength")
                with gr.Column():
                    gr.Markdown("### SAM2 Configuration")
                    sam2_ckpt = gr.Textbox(label="SAM2 Checkpoint", value="", placeholder="Path to SAM2 checkpoint")
                    sam2_cfg = gr.Textbox(label="SAM2 Config", value="configs/sam2.1/sam2.1_hiera_b+.yaml", placeholder="Path to SAM2 config")

            init_button = gr.Button("🚀 Initialize Model", variant="primary", size="lg")
            init_status = gr.Textbox(label="Initialization Status", interactive=False)

            init_button.click(
                fn=init_model,
                inputs=[flux_path, lora_path, redux_path,
                        use_sobel, use_weighted_attn, mask_attn_weight, sobel_strength,
                        use_adaptive, adaptive_strength, use_latent, template_folder_input,
                        enable_sam2, sam2_ckpt, sam2_cfg],
                outputs=init_status,
            )

        # Tab 2: Defect Generation
        with gr.Tab("🎨 Defect Generation"):
            gr.Markdown("### Input Images and Masks")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 📸 Reference (Defect Source)")
                    ref_image = gr.Image(label="Reference Image", type="pil", height=300)
                    ref_mask = gr.Image(label="Reference Mask (white = defect)", type="pil", height=300)
                with gr.Column():
                    gr.Markdown("#### 🎯 Target (Image to Edit)")
                    tar_image = gr.Image(label="Target Image", type="pil", height=300)
                    tar_mask = gr.Image(label="Target Mask (white = defect placement region)", type="pil", height=300)

            gr.Markdown("### Inference Parameters")
            with gr.Row():
                with gr.Column():
                    num_steps = gr.Slider(10, 100, value=28, step=1, label="Inference Steps")
                    guidance = gr.Slider(1.0, 10.0, value=3.5, step=0.1, label="Guidance Scale")
                with gr.Column():
                    blend_method = gr.Radio(
                        choices=["crop_original", "gaussian", "none"],
                        value="crop_original", label="Blend Method",
                    )
                    with gr.Row():
                        use_random = gr.Checkbox(label="Use Random Seed", value=False)
                        seed_input = gr.Number(label="Seed", value=42, precision=0)

            generate_button = gr.Button("✨ Generate Defect", variant="primary", size="lg")
            gr.Markdown("### Results")
            with gr.Row():
                output_image = gr.Image(label="Generated Result", type="pil", height=400, format="png")
                output_mask = gr.Image(label="Generated/Used Mask", type="pil", height=400, format="png")
            generation_status = gr.Textbox(label="Status", interactive=False, lines=4)

            generate_button.click(
                fn=generate_defect,
                inputs=[ref_image, ref_mask, tar_image, tar_mask,
                        num_steps, seed_input, guidance, blend_method, use_random],
                outputs=[output_image, output_mask, generation_status],
            )

        # Tab 3: Help
        with gr.Tab("📖 Help"):
            gr.Markdown("""
## How to Use

### Step 1: Configure Model
1. Set paths to FLUX.1-Fill-dev, FLUX.1-Redux-dev models
2. Optionally set LoRA weights path and template folder
3. Enable/disable features (Sobel, Weighted Attention, SAM2, etc.)
4. Click **Initialize Model**

### Step 2: Generate Defects
1. Upload **Reference Image** (contains the defect to transfer)
2. Upload **Reference Mask** (white = defect region)
3. Upload **Target Image** (image to add defect to)
4. Optionally upload **Target Mask** (or leave empty for auto-generation)
5. Adjust parameters and click **Generate Defect**

### Blend Methods
- `crop_original`: Overlay defect using mask (recommended)
- `gaussian`: Smooth gaussian blending
- `none`: Direct replacement

### Tips
- **Inference Steps**: 30-50 for speed, 50-80 for quality
- **Guidance Scale**: 3.5 is default, higher = more adherence
- **Seed**: Set a fixed seed for reproducible results
- **SAM2**: Enable for automatic foreground segmentation (requires SAM2 checkpoint)
- **Template Folder**: Provide contour templates for more varied mask shapes
            """)


if __name__ == "__main__":
    print("=" * 60)
    print("🔧 UniDG - Universal Defect Generation")
    print("=" * 60)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7862,
        share=False,
        show_error=True,
    )
