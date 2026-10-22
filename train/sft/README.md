# Diversity-SFT

This stage LoRA-tunes FLUX.1-Fill-dev, conditioned by FLUX.1-Redux-dev, on defect / mask pairs. The paper setting is already filled in: 768 resolution, LoRA rank 256, alpha 256, Prodigy, batch size 8, Sobel edges, and weighted mask attention. WandB is off.

Commands are run from the repository root.

```bash
pip install -r requirements.txt
pip install -r train/requirements.txt
```

## 1. Point the config at your data

Edit `train/sft/config.yaml`:

| Key | Set it to |
|---|---|
| `flux_fill_path` | A local FLUX.1-Fill-dev directory, or `black-forest-labs/FLUX.1-Fill-dev` if the Hub download is available |
| `flux_redux_path` | FLUX.1-Redux-dev, same idea |
| `train.academic_dataset_path` | The `Generation` root |
| `train.academic_dataset_path_2` | The `research_data_2_processed` root |
| `train.project_dataset_path` | Leave `null` unless you have a third root whose masks live in `train/pesudo_mask` |

Each dataset folder must look like this:

```
Generation/
  <dataset>/
    train/
      NG/
      refined_mask/
```

`train.use_regularization_ok` applies only to `academic_dataset_path`.

The loader skips these dataset names. They were held out of the paper run:

`mvtec-ad`, `visa`, `GoodsAD`, `LFSIM`, `RobustAD`, `AFID`, `BTAD`, `Cotton-Fabric`, `Crack500`, `GAPs`, `IPAS`, `ISP-AD`, `KolektorSDD2`, `MTD`, `Magnetic-defect`, `HWZK`, `AITEX`, `BC_Panel`, `LZ_LCDGlass`, `TianZhun`, `YZ_BOTTLECAP1`, `ContinualAD`, `RealIAD2`.

To log to WandB, replace `train.wandb: null` with a mapping that includes `project`. Leave it `null` to train without WandB. Set `train.preview_dir` to an existing image folder if you want the callback to write preview edits. An empty value skips that step.

## 2. Launch

The paper run used 8 GPUs. `batch_size` is the per-device batch.

```bash
accelerate launch --num_processes 8 train/sft/train.py --config train/sft/config.yaml
```

A checkpoint is written every 1000 steps:

```
runs/sft/unidg_sft/ckpt/<step>/pytorch_lora_weights.safetensors
```

That file is what the inference package loads as the SFT LoRA. Consistency-RFT does not load it with `pipe.load_lora_weights`. Merge it into FLUX.1-Fill-dev first. The merge snippet is in [unidg/README.md](../../unidg/README.md), and the merged directory is `sft_model` in the RFT config.

`train.resume_from_checkpoint` resumes from a `ckpt/<step>` directory. The default `null` starts a new LoRA.
