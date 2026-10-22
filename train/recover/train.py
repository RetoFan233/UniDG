"""Train the Inpainting Agent (Recover-Anything).

    accelerate launch --num_processes 8 train/recover/train.py --config train/recover/config.yaml
"""

import argparse
import os
import sys
import time

import lightning as L
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sft"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import RecoverDataset, collate_recover
from unidg_sft.callbacks import TrainingRecoverCallback
from unidg_sft.models.my_model import RecoverAnything


def get_rank():
    try:
        return int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        return 0


def main():
    parser = argparse.ArgumentParser(description="UniDG Inpainting Agent")
    parser.add_argument("--config", default="train/recover/config.yaml")
    args = parser.parse_args()

    rank = get_rank()
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    with open(args.config, "r") as handle:
        config = yaml.safe_load(handle)
    training = config["train"]
    run_name = training.get("run_name") or time.strftime("recover_%Y%m%d-%H%M%S")

    datasets = []
    for root in training.get("dataset_roots") or []:
        if not root or str(root).startswith("/path/to/"):
            raise SystemExit(f"Set train.dataset_roots in {args.config}")
        datasets.append(RecoverDataset(root, resolution=training.get("resolution", 512)))
    if not datasets or sum(len(item) for item in datasets) == 0:
        raise SystemExit("No Recover-Anything training images were found.")
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    loader = DataLoader(
        dataset,
        collate_fn=collate_recover,
        batch_size=training["batch_size"],
        shuffle=True,
        num_workers=training.get("dataloader_workers", 4),
    )
    lora_path = training.get("lora_path") or None
    model = RecoverAnything(
        flux_fill_id=config["flux_fill_path"],
        lora_config=training["lora_config"],
        lora_path=lora_path,
        device="cuda",
        dtype=getattr(torch, config.get("dtype", "bfloat16")),
        optimizer_config=training["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=training.get("gradient_checkpointing", True),
    )
    callbacks = [TrainingRecoverCallback(run_name, training_config=training)] if rank == 0 else []
    trainer = L.Trainer(
        accumulate_grad_batches=training.get("accumulate_grad_batches", 1),
        callbacks=callbacks,
        enable_checkpointing=False,
        enable_progress_bar=True,
        logger=False,
        max_steps=training.get("max_steps", -1),
        max_epochs=training.get("max_epochs", -1),
        gradient_clip_val=training.get("gradient_clip_val", 0.5),
    )
    trainer.training_config = training
    if rank == 0:
        save_dir = os.path.join(training.get("save_path", "runs/recover"), run_name)
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "config.yaml"), "w") as handle:
            yaml.safe_dump(config, handle)
    trainer.fit(model, loader)


if __name__ == "__main__":
    main()
