# Inference

UniDG takes four images: a reference image, a reference defect mask, a target image, and a target mask. White pixels mark the defect. The model paints that defect into the target region. Install from the repository root:

```bash
pip install -r requirements.txt
```

Optional foreground segmentation:

```bash
pip install sam2
```

## 1. Download the models

| Model | What it is | Where |
|---|---|---|
| FLUX.1-Fill-dev | Inpainting backbone | [black-forest-labs/FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) |
| FLUX.1-Redux-dev | Reference-image encoder | [black-forest-labs/FLUX.1-Redux-dev](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev) |
| UniDG-SFT-LoRA | Diversity-SFT adapter | [retofan23333/UniDG-SFT-LoRA-Release](https://huggingface.co/retofan23333/UniDG-SFT-LoRA-Release) |
| UniDG-RFT-LoRA | Consistency-RFT adapter | [retofan23333/UniDG-RFT-LoRA-Release](https://huggingface.co/retofan23333/UniDG-RFT-LoRA-Release) |
| SAM2.1 (optional) | Foreground mask | [facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus) |

The SFT release file is `pytorch_lora_weights.safetensors`. Load it on the original FLUX.1-Fill-dev.

The RFT release file is `adapter_model.safetensors`. It was trained on a Fill pipeline that already had the SFT LoRA merged into the weights. Loading the RFT file on the original Fill checkpoint does not reproduce the paper model.

## 2. Choose which LoRA to run

**SFT only.** Point `flux_model_path` at FLUX.1-Fill-dev and `lora_weights_path` at `pytorch_lora_weights.safetensors`.

**SFT then RFT (the paper model).** Merge the SFT LoRA into Fill, then load the RFT adapter on that directory:

```python
import torch
from diffusers import FluxFillPipeline

pipe = FluxFillPipeline.from_pretrained(
    "path/to/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16
)
pipe.load_lora_weights("path/to/pytorch_lora_weights.safetensors")
pipe.fuse_lora()
pipe.unload_lora_weights()
pipe.save_pretrained("path/to/FLUX-Fill-SFT-merged")
```

Use the merged directory as `flux_model_path`, and the RFT folder (the one that contains `adapter_model.safetensors`) as `lora_weights_path`. The same merged directory is `sft_model` if you train Consistency-RFT.

## 3. Gradio

```bash
python inference.py
```

Open `http://localhost:7862`.

1. Fill in the Fill, Redux, and LoRA paths. For automatic target masks, set the template folder to `assets/mask_templates`.
2. Click **Initialize Model**.
3. Upload the reference image, reference mask, and target image. Upload a target mask, or leave it empty when a template folder is set.
4. Click **Generate Defect**. The paper sampling setting is 28 steps, guidance 3.5.

`crop_original` pastes the generated defect back onto the untouched target. `gaussian` blends the seam. `none` keeps the raw edit.

## 4. Python

```python
from unidg import ImageUniDG
from PIL import Image
import torch

model = ImageUniDG(
    flux_model_path="path/to/FLUX.1-Fill-dev",          # or the merged SFT directory
    redux_model_path="path/to/FLUX.1-Redux-dev",
    lora_weights_path="path/to/pytorch_lora_weights.safetensors",  # or the RFT folder
    device="cuda:0",
    dtype=torch.bfloat16,
    use_learnable_sobel_layer=True,
    use_weighted_mask_attention=True,
    mask_attention_weight=2.0,
    sobel_edge_strength=1.0,
    template_folder="assets/mask_templates",  # only needed when target_mask is None
)

result_image, used_mask = model.process_images(
    target_image=Image.open("target.jpg"),
    reference_image=Image.open("reference.jpg"),
    reference_mask=Image.open("reference_mask.png"),
    target_mask=Image.open("target_mask.png"),  # or None
    num_inference_steps=28,
    seed=42,
    guidance_scale=3.5,
    blend_method="crop_original",
)
result_image.save("result.png")
used_mask.save("used_mask.png")
```

Pass `target_mask=None` only when `template_folder` is set. The template matcher builds a defect shape from `assets/mask_templates`. SAM2 can keep that shape inside the foreground:

```python
model = ImageUniDG(
    ...,
    template_folder="assets/mask_templates",
    enable_sam2=True,
    sam2_checkpoint="path/to/sam2.1_hiera_base_plus.pt",
    sam2_config="configs/sam2.1/sam2.1_hiera_b+.yaml",
)
```

## Arguments

| Argument | Default | Role |
|---|---|---|
| `num_inference_steps` | 28 | Denoising steps used in the paper |
| `guidance_scale` | 3.5 | Classifier-free guidance |
| `seed` | 42 | Sampling seed |
| `use_learnable_sobel_layer` | `True` | Sobel edge drawn into the mask |
| `sobel_edge_strength` | 1.0 | Strength of that edge |
| `use_weighted_mask_attention` | `True` | Extra attention on the defect region |
| `mask_attention_weight` | 2.0 | Strength of that extra attention |
| `use_adaptive_head` | `False` | Per-head reweighting, off in the paper setting |
| `adaptive_head_strength` | 0.5 | Strength of that reweighting, in `[0, 1]` |
| `use_latent_token_fusion` | `False` | Optional latent-token fusion |
| `blend_method` | `crop_original` | `crop_original`, `gaussian`, or `none` |
