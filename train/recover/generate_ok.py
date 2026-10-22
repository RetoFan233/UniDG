"""Turn NG images into the normal counterparts used by Diversity-SFT.

Writes <dataset>/train/inpainting_result/<stem>_inpainted.png. Diversity-SFT
reads that file when use_regularization_ok is on.

The released OK images were made with the 30000-step Recover-Anything LoRA,
50 Fill steps, guidance 3.5, and an expanded defect mask.
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sft"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import _files, _mask_for
from geometry import box_to_square, crop_back, expand_bbox, expand_mask_to_ratio, get_bbox_from_mask, pad_to_square
from unidg_sft.data.diversity_sampling import is_excluded


def collect_tasks(dataset_root, overwrite):
    tasks = []
    root = Path(dataset_root)
    for sub in sorted(path for path in root.iterdir() if path.is_dir()):
        if is_excluded(sub.name):
            continue
        ng_dir = sub / "train" / "NG"
        mask_dir = sub / "train" / "refined_mask"
        if not mask_dir.exists():
            mask_dir = sub / "train" / "pesudo_mask"
        if not ng_dir.exists() or not mask_dir.exists():
            continue
        out_dir = sub / "train" / "inpainting_result"
        for image_path in _files(str(ng_dir)):
            stem = Path(image_path).stem
            mask_path = _mask_for(str(mask_dir), stem)
            if mask_path is None:
                continue
            output_path = out_dir / f"{stem}_inpainted.png"
            if output_path.exists() and not overwrite:
                continue
            tasks.append((image_path, mask_path, str(output_path)))
    return tasks


def recover_one(pipe, image_path, mask_path, output_path, size, steps, guidance, seed, target_mask_ratio, device):
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))
    mask = (mask > 128).astype(np.uint8)
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    if int(mask.sum()) == 0:
        return False
    if target_mask_ratio > 0:
        mask = expand_mask_to_ratio(mask, target_mask_ratio)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)

    box = expand_bbox(mask, get_bbox_from_mask(mask))
    box = expand_bbox(image, box)
    box = box_to_square(image, box)
    y1, y2, x1, x2 = box
    original = image.copy()
    crop = image[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]
    inner_hw = crop.shape[:2]
    crop = pad_to_square(crop, 255)
    crop_mask = pad_to_square(crop_mask, 0)
    padded_hw = crop.shape[:2]
    crop = cv2.resize(crop, size)
    crop_mask = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST)

    generator = torch.Generator(device).manual_seed(seed)
    edited = pipe(
        image=Image.fromarray(crop),
        mask_image=Image.fromarray((crop_mask * 255).astype(np.uint8)),
        prompt="",
        height=size[1],
        width=size[0],
        max_sequence_length=512,
        generator=generator,
        guidance_scale=guidance,
        num_inference_steps=steps,
    ).images[0]
    restored = crop_back(np.array(edited), original, box, inner_hw, padded_hw)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    Image.fromarray(restored).save(output_path)
    return True


def _worker(gpu_id, tasks, args):
    from diffusers import FluxFillPipeline

    device = f"cuda:{gpu_id}"
    pipe = FluxFillPipeline.from_pretrained(args.flux_fill, torch_dtype=torch.bfloat16).to(device)
    pipe.load_lora_weights(args.lora)
    done = 0
    for image_path, mask_path, output_path in tasks:
        if recover_one(
            pipe, image_path, mask_path, output_path,
            (args.resolution, args.resolution), args.steps, args.guidance, args.seed,
            args.target_mask_ratio, device,
        ):
            done += 1
    print(f"GPU {gpu_id} wrote {done} / {len(tasks)} images")


def main():
    parser = argparse.ArgumentParser(description="Generate inpainting_result OK images")
    parser.add_argument("--dataset-root", action="append", required=True)
    parser.add_argument("--flux-fill", required=True)
    parser.add_argument("--lora", required=True, help="Recover-Anything pytorch_lora_weights.safetensors")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-mask-ratio", type=float, default=0.2)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tasks = []
    for root in args.dataset_root:
        if root.startswith("/path/to/"):
            raise SystemExit("Pass a real --dataset-root")
        tasks.extend(collect_tasks(root, args.overwrite))
    print(f"OK images to generate: {len(tasks)}")
    if not tasks:
        return
    if args.num_gpus <= 1:
        _worker(0, tasks, args)
        return
    import torch.multiprocessing as mp

    chunks = [tasks[index::args.num_gpus] for index in range(args.num_gpus)]
    mp.set_start_method("spawn", force=True)
    processes = []
    for gpu_id, chunk in enumerate(chunks):
        if not chunk:
            continue
        process = mp.Process(target=_worker, args=(gpu_id, chunk, args))
        process.start()
        processes.append(process)
    for process in processes:
        process.join()


if __name__ == "__main__":
    main()
