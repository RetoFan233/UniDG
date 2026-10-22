# Inpainting Agent

This is the agent that builds the normal counterpart of a defect image. The paper calls it the Inpainting Agent. The training code calls it Recover-Anything. It is a FLUX.1-Fill-dev LoRA. Given a defect image and a mask, it fills the mask with normal appearance. Diversity-SFT reads those outputs from `train/inpainting_result/<stem>_inpainted.png` when `use_regularization_ok` is on.

The 30000-step LoRA that produced the released OK images is hosted on Hugging Face at [retofan23333/UniDG-Recover-Anything-LoRA-Release](https://huggingface.co/retofan23333/UniDG-Recover-Anything-LoRA-Release) (`pytorch_lora_weights.safetensors`, rank 512, ~3.5GB):

```bash
hf download retofan23333/UniDG-Recover-Anything-LoRA-Release --local-dir checkpoints/UniDG-Recover-Anything-LoRA-Release
```

MVTec-AD, VisA, and `visa_2` are excluded, along with the other held-out dataset names in `train/sft/unidg_sft/data/diversity_sampling.py`.

Commands are run from the repository root.

```bash
pip install -r requirements.txt
pip install -r train/requirements.txt
```

## Train

Edit `train/recover/config.yaml`. `flux_fill_path` is FLUX.1-Fill-dev. `train.dataset_roots` are the same `Generation` and `research_data_2_processed` trees used by Diversity-SFT. Each dataset folder needs `train/NG` and `train/refined_mask` (`pesudo_mask` is the fallback). `train/OK` is included when a dataset has it. Leave `lora_path: null` to train a new LoRA. Set it to a `pytorch_lora_weights.safetensors` file to continue.

Training masks a random region of the image and asks Fill to reconstruct it. On a defect image that random region does not cover the annotated defect. Resolution is 512, the prompt is empty, and the optimizer is Prodigy. This is separate from the 768px Diversity-SFT LoRA.

```bash
accelerate launch --num_processes 8 train/recover/train.py --config train/recover/config.yaml
```

Checkpoints land in `runs/recover/recover_anything/ckpt/<step>/`.

## Generate the OK images

```bash
python train/recover/generate_ok.py \
  --dataset-root /path/to/Generation \
  --dataset-root /path/to/research_data_2_processed \
  --flux-fill /path/to/FLUX.1-Fill-dev \
  --lora /path/to/pytorch_lora_weights.safetensors \
  --num-gpus 8
```

Each defect mask is expanded toward 20% of the crop, dilated, and filled at 512px for 50 steps with guidance 3.5. Existing `*_inpainted.png` files are skipped unless you pass `--overwrite`. The output path is the one Diversity-SFT opens.
