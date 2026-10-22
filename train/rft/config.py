"""Paper RFT config. Edit config.yaml, then launch with --config train/rft/config.py:unidg."""

import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_config import get_config as base_config


def unidg():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "config.yaml"), "r") as f:
        user = yaml.safe_load(f)

    for key in ("sft_model", "redux_model", "reward_model", "recog_model", "train_metadata", "test_metadata"):
        value = str(user.get(key) or "")
        if not value or value.startswith("/path/to/"):
            raise SystemExit(f"Set {key} in train/rft/config.yaml")

    data_root = str(user.get("data_root") or "")
    if data_root.startswith("/path/to/"):
        data_root = ""

    num_gpus = int(user["num_gpus"])
    batch_size = int(user["train_batch_size"])
    images_per_prompt = int(user["num_image_per_prompt"])
    target = int(user["samples_per_epoch_target"])
    denom = num_gpus * batch_size / images_per_prompt
    batches = int(target / denom)
    if batches < 2 or batches % 2 != 0:
        raise SystemExit(
            "samples_per_epoch_target / (num_gpus * train_batch_size / num_image_per_prompt) "
            "must be an even integer >= 2. Lower num_gpus or raise samples_per_epoch_target."
        )

    config = base_config()
    config.pretrained.model = user["sft_model"]
    config.pretrained.redux_model = user["redux_model"]
    config.reward_model = user["reward_model"]
    config.data_root = data_root
    config.train_metadata = user["train_metadata"]
    config.test_metadata = user["test_metadata"]
    config.resolution = int(user["resolution"])
    config.mixed_precision = "bf16"
    config.use_lora = True
    config.use_sobel_edge = bool(user["use_sobel_edge"])
    config.sobel_edge_strength = float(user["sobel_edge_strength"])
    config.save_freq = int(user["save_freq"])
    config.eval_freq = int(user["eval_freq"])
    config.save_dir = user["save_dir"]
    config.run_name = "unidg_rft"
    config.per_prompt_stat_tracking = True

    config.sample.group_num_steps = [int(v) for v in user["group_num_steps"]]
    config.sample.group_guidance_scales = [float(v) for v in user["group_guidance_scales"]]
    config.sample.group_noise_levels = [float(v) for v in user["group_noise_levels"]]
    config.sample.group_negative_reference = [bool(v) for v in user["group_negative_reference"]]
    group_size = images_per_prompt
    if not (
        len(config.sample.group_num_steps)
        == len(config.sample.group_guidance_scales)
        == len(config.sample.group_noise_levels)
        == len(config.sample.group_negative_reference)
        == group_size
    ):
        raise SystemExit("The four group_* lists must each have num_image_per_prompt entries")
    # Every rank trains this many steps. Shorter group members are padded.
    config.sample.num_steps = max(config.sample.group_num_steps)
    config.sample.eval_num_steps = int(user["eval_num_steps"])
    config.sample.guidance_scale = float(user["guidance_scale"])
    config.sample.noise_level = float(user["noise_level"])
    config.sample.train_batch_size = batch_size
    config.sample.test_batch_size = batch_size
    config.sample.num_image_per_prompt = images_per_prompt
    config.sample.num_batches_per_epoch = batches
    config.sample.global_std = False
    config.sample.same_latent = False

    config.train.batch_size = batch_size
    config.train.gradient_accumulation_steps = batches // 2
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.99
    config.train.beta = float(user["beta"])
    config.train.clip_range = float(user["clip_range"])
    config.train.ema = True
    config.train.learning_rate = float(user["learning_rate"])
    config.train.lora_path = None
    config.max_train_steps = int(user["max_train_steps"])
    config.recog_model = user["recog_model"]

    config.reward_fn = {
        "defectgen_reward": float(user["defect_und_weight"]),
        "defectdet_reward": float(user["defect_recog_weight"]),
    }
    return config
