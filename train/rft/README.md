# Consistency-RFT

This stage runs Flow-GRPO on the merged Diversity-SFT model. It trains a new LoRA (rank 64, alpha 128) and scores each sample with the Defect-Und reward, a Qwen3-VL-4B checkpoint. The recognition reward is not used here.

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
| `reward_model` | A Qwen3-VL directory that `from_pretrained` can load. This is the merged Defect-Und checkpoint, not a bare LoRA folder. See [the reward guide](../rewards/README.md). |
| `train_metadata` | Training jsonl |
| `test_metadata` | Evaluation jsonl |
| `num_gpus` | The same number you pass to `accelerate launch --num_processes` |

The paper values already in the file: 768 resolution, 6 sampling steps during training, 28 steps at eval, guidance 3.5, noise level 0.8, Sobel strength 1.0, learning rate `3e-4`, batch size 1, 8 images per prompt.

`num_gpus` has to match `--num_processes`. The loader also requires

```
samples_per_epoch_target / (num_gpus * train_batch_size / num_image_per_prompt)
```

to be an even integer of at least 2. With the defaults (target 32, batch 1, 8 images per prompt) that holds for 1, 2, 4, 8, and 16 GPUs. The 8-GPU paper run uses 32 batches per epoch.

One jsonl line:

```json
{"prompt": "A 'scratch' defect from bottle is transfered to another bottle.", "ref_image": "/absolute/path/ref.png", "ref_mask": "/absolute/path/ref_mask.png", "tar_mask": "/absolute/path/tar_mask.png", "filename": "000.png", "dataset": "mvtec-ad", "original_defect": "scratch"}
```

Required fields are `prompt`, `ref_image`, `ref_mask`, `tar_mask`, and `filename`. Paths are opened as written, so absolute paths are the safe choice. `dataset` and `original_defect` are optional. A one-line sample with placeholder paths is `train/rft/examples/metadata.example.jsonl`. The training set used for the paper is not in this repository.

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
