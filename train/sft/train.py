"""Diversity-SFT entry point.

    accelerate launch --num_processes 8 train/sft/train.py --config train/sft/config.yaml
"""

import argparse
import os
import sys
import time

import lightning as L
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unidg_sft.callbacks import TrainingIndustrialCallback
from unidg_sft.data.industrial_ref_data_cache import IndustrialRefDataset
from unidg_sft.models.my_model import InsertAnything


def get_rank():
    try:
        return int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        return 0


def custom_collate_fn(batch):
    has_original_list = [item.get("has_original", False) for item in batch]
    collated = {
        "ref": torch.stack([item["ref"] for item in batch]),
        "src": torch.stack([item["src"] for item in batch]),
        "result": torch.stack([item["result"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "has_original": torch.tensor(has_original_list, dtype=torch.bool),
    }
    if any(has_original_list):
        original_list = []
        for item in batch:
            if item.get("has_original", False):
                original_list.append(item["original"])
            else:
                original_list.append(torch.zeros_like(item["ref"]))
        collated["original"] = torch.stack(original_list)
    return collated


def build_dataset(training_config, dataset_root, mask_dir_name, use_regularization_ok=False, cross_roots=None, reset_cross_refs=False):
    if not dataset_root:
        return None
    return IndustrialRefDataset(
        dataset_root=dataset_root,
        resolution=training_config["resolution"],
        is_train=True,
        is_cross_reference=training_config["is_cross_reference"],
        is_reference_enhance=training_config["is_reference_enhance"],
        reference_augmentation_prob=training_config["reference_augmentation_prob"],
        num_workers=training_config["num_workers"],
        quality_sample_ratio=training_config["quality_sample_ratio"],
        mask_dir_name=mask_dir_name,
        use_regularization_ok=use_regularization_ok,
        cross_roots=cross_roots,
        reset_cross_refs=reset_cross_refs,
    )


def main():
    parser = argparse.ArgumentParser(description="UniDG Diversity-SFT")
    parser.add_argument("--config", default="train/sft/config.yaml")
    args = parser.parse_args()

    rank = get_rank()
    is_main_process = rank == 0
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    training_config = config["train"]
    run_name = training_config.get("run_name") or time.strftime("unidg_sft_%Y%m%d-%H%M%S")

    for key in ("academic_dataset_path", "academic_dataset_path_2"):
        path = training_config.get(key)
        if path and path.startswith("/path/to/"):
            raise SystemExit(f"Set train.{key} in {args.config}")

    roots = []
    if training_config.get("academic_dataset_path_2"):
        roots.append((training_config["academic_dataset_path_2"], "refined_mask", False))
    if training_config.get("academic_dataset_path"):
        roots.append((
            training_config["academic_dataset_path"],
            "refined_mask",
            training_config.get("use_regularization_ok", False),
        ))
    if training_config.get("project_dataset_path"):
        roots.append((training_config["project_dataset_path"], "pesudo_mask", False))
    datasets = []
    for index, (root, mask_name, regularize) in enumerate(roots):
        others = [(other, other_mask) for other, other_mask, _ in roots if other != root]
        built = build_dataset(
            training_config,
            root,
            mask_dir_name=mask_name,
            use_regularization_ok=regularize,
            cross_roots=others,
            reset_cross_refs=index == 0,
        )
        if built is not None:
            datasets.append(built)
    if not datasets:
        raise SystemExit("No dataset path is set.")
    train_dataset = datasets[0]
    for extra in datasets[1:]:
        train_dataset = train_dataset + extra

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=training_config["dataloader_workers"],
        collate_fn=custom_collate_fn,
    )

    resume_from = training_config.get("resume_from_checkpoint")
    model = InsertAnything(
        flux_fill_id=config["flux_fill_path"],
        flux_redux_id=config["flux_redux_path"],
        lora_config=training_config["lora_config"],
        lora_path=resume_from,
        device="cuda",
        dtype=getattr(torch, config["dtype"]),
        optimizer_config=training_config["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        resume_from_checkpoint=resume_from,
        use_learnable_sobel_layer=training_config.get("use_learnable_sobel_layer", False),
        use_unsupervised_dinov3_condition=training_config.get("use_unsupervised_dinov3_condition", False),
        dinov3_model_path=training_config.get("dinov3_model_path"),
        use_weighted_mask_attention=training_config.get("use_weighted_mask_attention", False),
    )

    callbacks = [TrainingIndustrialCallback(run_name, training_config=training_config)] if is_main_process else []
    trainer = L.Trainer(
        accumulate_grad_batches=training_config["accumulate_grad_batches"],
        callbacks=callbacks,
        enable_checkpointing=False,
        enable_progress_bar=True,
        logger=False,
        max_steps=training_config.get("max_steps", -1),
        max_epochs=training_config.get("max_epochs", -1),
        gradient_clip_val=training_config.get("gradient_clip_val", 0.5),
    )
    setattr(trainer, "training_config", training_config)

    save_path = training_config.get("save_path", "./runs/sft")
    if is_main_process:
        os.makedirs(os.path.join(save_path, run_name), exist_ok=True)
        with open(os.path.join(save_path, run_name, "config.yaml"), "w") as f:
            yaml.dump(config, f)

    trainer.fit(model, train_loader)


if __name__ == "__main__":
    main()
