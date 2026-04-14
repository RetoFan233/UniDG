# UniDG - Universal Defect Generation

**[Arxiv 2026]** Official inference code for *"Large-Scale Universal Defect Generation: Foundation Models and Datasets"*

[[Paper (Arxiv)](https://arxiv.org/abs/2604.08915)] [[UniDG-SFT-LoRA](https://huggingface.co/retofan23333/UniDG-SFT-LoRA-Release)] [[UniDG-RFT-LoRA](https://huggingface.co/retofan23333/UniDG-RFT-LoRA-Release)]

UniDG is a **universal defect generation foundation model** that transfers defects from a reference image to a specified target region via **Defect-Context Editing** and **MM-DiT multimodal attention**, without per-category fine-tuning. Trained on the proposed large-scale **UDG dataset** (300K normal-abnormal-mask-caption quadruplets), UniDG generalizes to unseen scenarios with a single reference defect image.

## Open-Source Roadmap

- [x] Arxiv paper
- [x] Inference code & Gradio demo
- [x] UniDG model weights (UniDG-SFT & UniDG-RFT)
- [ ] UDG dataset (300K quadruplets)
- [ ] Diversity-SFT training framework & sampling strategies
- [ ] Consistency-RFT training framework (Flow-GRPO + dual reward models)
- [ ] Defect-Und-Reward & Defect-Recog-Reward models
- [ ] UDG-Reward-Bench evaluation benchmark

> The full training pipeline, dataset, and reward models will be released upon paper acceptance. Stay tuned!

## Highlights

- **Defect-Context Editing**: Structured diptych input with adaptive defect cropping for contextual defect integration
- **MM-DiT Multimodal Attention**: Fuses VAE-encoded diptych latents with SigLIP reference-defect semantics via multimodal attention
- **Two-Stage Training**: *Diversity-SFT* (complementary sampling) + *Consistency-RFT* (Flow-GRPO with dual reward models)
- **Defect Enhancement**: Defect attention weighting and Sobel edge detection for improved fidelity
- **Training-Free Zero-Shot**: Generalizes to any unseen industrial/medical/natural scenario with a single reference
- **SAM2 Integration** (optional): Automatic foreground segmentation for target mask generation
- **Template-based Mask Generation**: Contour similarity matching for diverse defect mask shapes

## Installation

```bash
git clone -b inference https://github.com/RetoFan233/UniDG.git
cd UniDG
pip install -r requirements.txt

# (Optional) Install SAM2 for foreground segmentation
pip install sam2
```

## Required Models

Download the following models and place them in your preferred directory:

| Model | Description | Link |
|-------|-------------|------|
| FLUX.1-Fill-dev | MM-DiT inpainting backbone | [black-forest-labs/FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) |
| FLUX.1-Redux-dev | SigLIP-based reference conditioning | [black-forest-labs/FLUX.1-Redux-dev](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev) |
| LoRA weights (UniDG-SFT / UniDG-RFT) | Fine-tuned via Diversity-SFT / Consistency-RFT | [UniDG-SFT-LoRA](https://huggingface.co/retofan23333/UniDG-SFT-LoRA-Release) / [UniDG-RFT-LoRA](https://huggingface.co/retofan23333/UniDG-RFT-LoRA-Release) |
| SAM2.1 checkpoint | (Optional) Foreground segmentation | [facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus) |

## Quick Start

### Gradio Interface

```bash
python inference.py
```

Then open your browser at `http://localhost:7862`.

### Python API

```python
from unidg import ImageUniDG
from PIL import Image
import torch

model = ImageUniDG(
    flux_model_path="path/to/FLUX.1-Fill-dev",
    redux_model_path="path/to/FLUX.1-Redux-dev",
    lora_weights_path="path/to/lora_weights.safetensors",  # or "" for base model
    device="cuda:0",
    dtype=torch.bfloat16,
    use_learnable_sobel_layer=True,       # Defect Enhancement: Sobel edge
    use_weighted_mask_attention=True,     # Defect Enhancement: Defect attention
    mask_attention_weight=2.0,
    sobel_edge_strength=1.0,
)

# Load all 4 input images
reference_image = Image.open("reference.jpg")       # Image containing the defect
reference_mask = Image.open("reference_mask.png")    # White = defect region in reference
target_image = Image.open("target.jpg")              # Image to add defect to
target_mask = Image.open("target_mask.png")          # White = where to place defect on target

# Generate defect
result_image, used_mask = model.process_images(
    target_image=target_image,
    reference_image=reference_image,
    reference_mask=reference_mask,
    target_mask=target_mask,
    num_inference_steps=28,
    seed=42,
    guidance_scale=3.5,
    blend_method="crop_original",
)

result_image.save("result.png")
used_mask.save("used_mask.png")
```

## Auto Mask Generation (Optional)

By default, UniDG requires all 4 input images: **reference image**, **reference mask**, **target image**, and **target mask**. 

If you want to skip providing the target mask and let the model auto-generate one, you need to configure a **template folder** containing contour template mask images. Optionally, enabling **SAM2** further constrains the generated mask to the foreground region.

```python
model = ImageUniDG(
    ...,
    template_folder="path/to/clustered_templates/templates",  # Required for auto mask generation
    enable_sam2=True,                                         # Optional: constrain to foreground
    sam2_checkpoint="path/to/sam2.1_hiera_base_plus.pt",
    sam2_config="configs/sam2.1/sam2.1_hiera_b+.yaml",
)

# Now target_mask can be omitted
result_image, used_mask = model.process_images(
    target_image=target_image,
    reference_image=reference_image,
    reference_mask=reference_mask,
    target_mask=None,  # Auto-generated from templates + optional SAM2
)
```

Download pre-built templates: _Coming soon_

## Configuration

### Defect Enhancement

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_learnable_sobel_layer` | `True` | Sobel edge detection for boundary enhancement |
| `use_weighted_mask_attention` | `True` | Defect attention: weighted attention on mask/reference regions in MMA |
| `mask_attention_weight` | `2.0` | Attention weight multiplier for defect regions |
| `sobel_edge_strength` | `1.0` | Sobel edge overlay strength |
| `use_adaptive_head` | `False` | Adaptive per-head importance weighting |
| `adaptive_head_strength` | `0.5` | Adaptive head strength [0, 1] |

### Blend Methods

- `crop_original` (recommended): Overlay defect onto original image using mask
- `gaussian`: Smooth gaussian boundary blending with histogram matching
- `none`: Direct replacement with margin

### Inference Parameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `num_inference_steps` | 28 | 10-100 | Denoising steps (28 as in the paper) |
| `seed` | 42 | 0-∞ | Random seed for reproducibility |
| `guidance_scale` | 3.5 | 1.0-10.0 | Classifier-free guidance scale |

### Optional Features

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_latent_token_fusion` | `False` | Latent-space token fusion during denoising |
| `enable_sam2` | `False` | SAM2 foreground segmentation for auto target mask |
| `template_folder` | `None` | Path to contour template images for mask generation |

## Project Structure

```
UniDG/
├── inference.py                 # Gradio interactive interface
├── requirements.txt             # Python dependencies
├── configs/sam2.1/              # SAM2 configuration
├── unidg/
│   ├── __init__.py
│   ├── model.py                 # ImageUniDG - Defect-Context Editing + MM-DiT fusion
│   ├── attention.py             # Defect attention (weighted mask attention in MMA)
│   ├── sobel.py                 # Sobel edge detection layer
│   ├── pipeline_latent_fusion.py # Latent token fusion pipeline (optional)
│   ├── mask_optimizer.py        # Template-based mask generation optimizer
│   └── utils.py                 # Image crop/blend utilities
└── examples/                    # Example images
```

## Citation

```bibtex
@article{fan2026unidg,
  title={Large-Scale Universal Defect Generation: Foundation Models and Datasets},
  author={Fan, Yuanting and Liu, Jun and Gao, Bin-Bin and Chen, Xiaochen and Lin, Yuhuan and Dai, Zhewei and Zhan, Jiawei and Wang, Chengjie},
  journal={arXiv preprint arXiv:2604.08915},
  year={2026}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
