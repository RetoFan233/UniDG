# Consistency-RFT

This stage runs Flow-GRPO on the merged Diversity-SFT model. It trains a new LoRA (rank 64, alpha 128). Each sample is scored by Defect-Und and Defect-Recog with weights 0.5 and 0.5. Defect-Und is a Qwen3-VL-4B checkpoint. Defect-Recog is the released SegFormer-B5 checkpoint; the paper text describes a ResNet-34 classifier plus a ViT-B/16 segmenter, and this repository uses SegFormer-B5 instead. The recognition score is still the mean of classification match, pixel AUROC, pixel AP, and PRO.

Commands are run from the repository root.

```bash
pip install -r requirements.txt
pip install -r train/requirements.txt
```

Install [FlashAttention](https://github.com/Dao-AILab/flash-attention) if you want it. Without it, the reward model uses SDPA.

## 1. Merge the SFT LoRA

`sft_model` must be a full FLUX.1-Fill pipeline directory, not the SFT LoRA file. Merge first:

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

`pytorch_lora_weights.safetensors` is either a checkpoint under `runs/sft/unidg_sft/ckpt/<step>/` or the released [UniDG-SFT-LoRA](https://huggingface.co/retofan23333/UniDG-SFT-LoRA-Release).

## 2. Edit `train/rft/config.yaml`

| Key | Set it to |
|---|---|
| `sft_model` | The merged directory from the step above |
| `redux_model` | FLUX.1-Redux-dev |
| `reward_model` | [retofan23333/UniDG-Defect-Und-Reward-Release](https://huggingface.co/retofan23333/UniDG-Defect-Und-Reward-Release), or your own merged Qwen3-VL directory. See [the reward guide](../rewards/README.md). |
| `recog_model` | `final_model.pth` from [retofan23333/UniDG-Defect-Recog-Reward-Release](https://huggingface.co/retofan23333/UniDG-Defect-Recog-Reward-Release) or the SegFormer-B5 trainer |
| `data_root` | Parent directory that contains `Generation/` and `research_data_2_processed/` |
| `train_metadata` | Defaults to `train/rft/train_metadata.jsonl` (3,868 entries, `mvtec-ad`/`visa`/`visa_2` excluded) |
| `test_metadata` | Defaults to `train/rft/test_metadata.jsonl` (436 entries, `mvtec-ad`/`visa`/`visa_2` excluded) |
| `num_gpus` | The same number you pass to `accelerate launch --num_processes` |

The appendix values already in the file: 768 resolution, AdamW learning rate `1e-4`, KL coefficient `0.001`, clip range `0.2`, group-wise advantage std, 8 images per prompt, and 37,000 training iterations. Eval uses 28 steps and guidance 3.5. Inside a group of 8, the copies use the `group_num_steps`, `group_guidance_scales`, `group_noise_levels`, and `group_negative_reference` lists. One copy is the appendix default (8 steps, guidance 3.5). A negative reference is a blank reference image. Shorter trajectories are padded so every GPU runs the same number of updates.

`num_gpus` has to match `--num_processes`. The loader also requires

```
samples_per_epoch_target / (num_gpus * train_batch_size / num_image_per_prompt)
```

to be an even integer of at least 2. With the defaults (target 32, batch 1, 8 images per prompt) that holds for 1, 2, 4, 8, and 16 GPUs. The 8-GPU paper run uses 32 batches per epoch.

One jsonl line:

```json
{"prompt": "A 'indentation' defect from Aluminum_Camera_Cover is transfered to another Aluminum_Camera_Cover.", "ref_image": "Generation/3CAD/SFT_Gen/ref_image/Aluminum_Camera_Cover-yashang-000195_1.png", "ref_mask": "Generation/3CAD/SFT_Gen/ref_mask/Aluminum_Camera_Cover-yashang-000195_1.png", "tar_mask": "Generation/3CAD/SFT_Gen/tar_mask/Aluminum_Camera_Cover-yashang-000195_1.png", "object": "Aluminum_Camera_Cover", "defect": "indentation", "original_defect": "yashang", "category_id": 17, "filename": "Aluminum_Camera_Cover-yashang-000195_1.png", "dataset": "3CAD", "avg_score": 5.0}
```

Required fields are `prompt`, `ref_image`, `ref_mask`, `tar_mask`, and `filename`. Relative paths are resolved against `data_root`; absolute paths are opened as written. `dataset` and `original_defect` are used by the recognition reward. `train/rft/train_metadata.jsonl` and `train/rft/test_metadata.jsonl` are included in the repository.

## 3. Launch

```bash
accelerate launch --num_processes 8 train/rft/train.py --config train/rft/config.py:unidg
```

For 16 GPUs, set `num_gpus: 16` and pass `--num_processes 16`. DeepSpeed ZeRO-2 is optional. If you use the config below, set `num_processes` inside it to the same `num_gpus`:

```bash
accelerate launch --config_file train/rft/accelerate_zero2.yaml train/rft/train.py --config train/rft/config.py:unidg
```

Without `WANDB_API_KEY`, logs stay offline. Checkpoints land here every 30 epochs:

```
runs/rft/checkpoints/checkpoint-<step>/lora/adapter_model.safetensors
```

That folder is a PEFT adapter. For inference, load it on the merged SFT pipeline, not on the original FLUX.1-Fill-dev. See [unidg/README.md](../../unidg/README.md).
