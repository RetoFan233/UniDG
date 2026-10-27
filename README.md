# UniDG: Unified Defect Generation via Defect-Context Editing

**[NeurIPS 2026]** Official code for *"UniDG: Unified Defect Generation via Defect-Context Editing"*

[[Paper (arXiv)](https://arxiv.org/abs/2604.08915)] [[UniDG-SFT-LoRA](https://huggingface.co/retofan23333/UniDG-SFT-LoRA-Release)] [[UniDG-RFT-LoRA](https://huggingface.co/retofan23333/UniDG-RFT-LoRA-Release)] [[Recover-Anything-LoRA](https://huggingface.co/retofan23333/UniDG-Recover-Anything-LoRA-Release)] [[Defect-Und-Reward](https://huggingface.co/retofan23333/UniDG-Defect-Und-Reward-Release)] [[Defect-Recog-Reward](https://huggingface.co/retofan23333/UniDG-Defect-Recog-Reward-Release)]

UniDG transfers a defect from one reference image into a chosen region of a target image. It is built on FLUX.1-Fill-dev and FLUX.1-Redux-dev, and is trained in two stages: Diversity-SFT, then Consistency-RFT (Flow-GRPO).

## Open-source status

- [x] arXiv paper
- [x] Inference code and Gradio demo
- [x] UniDG-SFT and UniDG-RFT LoRA weights
- [x] Mask templates for automatic target masks (`assets/mask_templates`, 1,427 masks)
- [x] Diversity-SFT training code
- [x] Consistency-RFT training code
- [x] Reward-model training code (understanding-reward conversations and the recognition-reward trainer)
- [x] Inpainting Agent code and 30000-step LoRA ([UniDG-Recover-Anything-LoRA](https://huggingface.co/retofan23333/UniDG-Recover-Anything-LoRA-Release))
- [x] Defect-Und-Reward ([UniDG-Defect-Und-Reward](https://huggingface.co/retofan23333/UniDG-Defect-Und-Reward-Release)) and Defect-Recog-Reward ([UniDG-Defect-Recog-Reward](https://huggingface.co/retofan23333/UniDG-Defect-Recog-Reward-Release)) checkpoints
- [ ] UDG dataset (about 300K quadruplets)
- [ ] UDG-Reward-Bench

## Install

```bash
git clone https://github.com/RetoFan233/UniDG.git
cd UniDG
pip install -r requirements.txt
```

Training also needs:

```bash
pip install -r train/requirements.txt
```

## Where to start

| What you want | Guide |
|---|---|
| Generate defects | [unidg/README.md](unidg/README.md) |
| Build the normal images used by Diversity-SFT | [train/recover/README.md](train/recover/README.md) |
| Train Diversity-SFT | [train/sft/README.md](train/sft/README.md) |
| Train Consistency-RFT | [train/rft/README.md](train/rft/README.md) |
| Train the reward models | [train/rewards/README.md](train/rewards/README.md) |

Run every command from the repository root.

### Inference

Download [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), [FLUX.1-Redux-dev](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev), and a LoRA. The SFT file on Hugging Face is `pytorch_lora_weights.safetensors`. The RFT file is `adapter_model.safetensors`, and it has to be loaded on top of a Fill pipeline that already has the SFT LoRA merged in. The merge steps are in the inference guide.

```bash
python inference.py
```

Open `http://localhost:7862`.

```python
from unidg import ImageUniDG
from PIL import Image
import torch

model = ImageUniDG(
    flux_model_path="path/to/FLUX.1-Fill-dev",
    redux_model_path="path/to/FLUX.1-Redux-dev",
    lora_weights_path="path/to/pytorch_lora_weights.safetensors",
    device="cuda:0",
    dtype=torch.bfloat16,
)
result_image, used_mask = model.process_images(
    target_image=Image.open("target.jpg"),
    reference_image=Image.open("reference.jpg"),
    reference_mask=Image.open("reference_mask.png"),
    target_mask=Image.open("target_mask.png"),
    num_inference_steps=28,
    seed=42,
    guidance_scale=3.5,
)
result_image.save("result.png")
```

White pixels in a mask are the defect region. To skip the target mask, pass `template_folder="assets/mask_templates"`.

## Layout

```
UniDG/
├── inference.py              # Gradio demo
├── unidg/                    # Inference package (see unidg/README.md)
├── configs/sam2.1/           # Optional SAM2 config
├── assets/mask_templates/    # Contour templates for auto masks
├── train/
│   ├── recover/              # Inpainting Agent (Recover-Anything)
│   ├── sft/                  # Diversity-SFT
│   ├── rft/                  # Consistency-RFT
│   └── rewards/              # Defect-Und data and Defect-Recog trainer
├── requirements.txt
└── train/requirements.txt
```

## Acknowledgements

Diversity-SFT and the Inpainting Agent are adapted from [Insert Anything](https://github.com/song-wensong/insert-anything). Consistency-RFT is adapted from [Flow-GRPO](https://github.com/yifan123/flow_grpo). Defect-Und-Reward is fine-tuned with [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). The Fill and Redux pipelines come from [Diffusers](https://github.com/huggingface/diffusers), and the optional foreground segmenter is [SAM 2](https://github.com/facebookresearch/segment-anything-2). FLUX.1-Fill-dev and FLUX.1-Redux-dev are released by Black Forest Labs.

The comparisons use [AnomalyDiffusion](https://github.com/sjtuplayer/anomalydiffusion), [AnoGen](https://github.com/gaobb/AnoGen), [DualAnoDiff](https://github.com/yinyjin/DualAnoDiff), [SeaS](https://github.com/HUST-SLOW/SeaS), and [AnyDoor](https://github.com/ali-vilab/AnyDoor). That evaluation reuses the source images and target masks released with AnomalyDiffusion, and the VisA generations released with SeaS.

## Citation

```bibtex
@inproceedings{fan2026unidg,
  title={UniDG: Unified Defect Generation via Defect-Context Editing},
  author={Fan, Yuanting and Liu, Jun and Gao, Bin-Bin and Chen, Xiaochen and Lin, Yuhuan and Dai, Zhewei and Zhan, Jiawei and Wang, Chengjie},
  booktitle={NeurIPS},
  volume={39},
  year={2026},
  publisher={Curran Associates, Inc.}
}
```

## License

This repository is licensed under the [Apache License 2.0](LICENSE). FLUX.1-dev weights keep the Black Forest Labs license, which is separate from the code license.
