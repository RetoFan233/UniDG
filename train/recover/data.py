"""Training pairs for the Inpainting Agent.

Each sample is a normal-looking target and a random mask. On a defect image the
random mask stays off the annotated defect, which is what the paper describes.
OK images, when a dataset has them, are masked anywhere.
"""

import glob
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation
from torch.utils.data import Dataset
from torchvision import transforms

from unidg_sft.data.diversity_sampling import is_excluded

IMAGE_GLOBS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG", "*.BMP")


def generate_random_masks(image_size, existing_mask=None, num_masks=None, min_area=0.001, max_area=0.05):
    height, width = image_size
    total_pixels = height * width
    if num_masks is None:
        num_masks = random.randint(1, 2)
    mask = np.zeros((height, width), dtype=np.uint8)
    forbidden = np.zeros((height, width), dtype=bool)
    if existing_mask is not None:
        defect = np.array(existing_mask)
        forbidden = defect > (0.5 if float(np.max(defect)) <= 1.0 else 128)
        forbidden = binary_dilation(forbidden, iterations=10)

    for _ in range(num_masks):
        kind = random.choice(("circle", "ellipse", "rectangle", "polygon"))
        area = random.uniform(min_area, max_area) * total_pixels
        for _attempt in range(50):
            tentative = np.zeros((height, width), dtype=np.uint8)
            try:
                if kind == "circle":
                    radius = max(1, int(np.sqrt(area / np.pi)))
                    if width <= 2 * radius or height <= 2 * radius:
                        continue
                    center = (random.randint(radius, width - radius - 1), random.randint(radius, height - radius - 1))
                    cv2.circle(tentative, center, radius, 255, -1)
                elif kind == "ellipse":
                    axis_a = max(1, int(np.sqrt(area / np.pi)))
                    axis_b = max(1, int(axis_a * random.uniform(0.3, 1.0)))
                    if width <= 2 * axis_a or height <= 2 * axis_b:
                        continue
                    center = (random.randint(axis_a, width - axis_a - 1), random.randint(axis_b, height - axis_b - 1))
                    cv2.ellipse(tentative, center, (axis_a, axis_b), random.randint(0, 180), 0, 360, 255, -1)
                elif kind == "rectangle":
                    rect_w = max(1, int(np.sqrt(area)))
                    rect_h = max(1, int(area / rect_w))
                    if rect_w >= width or rect_h >= height:
                        continue
                    origin = (random.randint(0, width - rect_w), random.randint(0, height - rect_h))
                    cv2.rectangle(tentative, origin, (origin[0] + rect_w, origin[1] + rect_h), 255, -1)
                else:
                    count = random.randint(3, 8)
                    radius = max(1, int(np.sqrt(area / np.pi)))
                    if width <= 2 * radius or height <= 2 * radius:
                        continue
                    center_x = random.randint(radius, width - radius - 1)
                    center_y = random.randint(radius, height - radius - 1)
                    points = []
                    for index in range(count):
                        angle = 2 * np.pi * index / count + random.uniform(-0.5, 0.5)
                        point_radius = radius * random.uniform(0.5, 1.0)
                        points.append([
                            int(center_x + point_radius * np.cos(angle)),
                            int(center_y + point_radius * np.sin(angle)),
                        ])
                    cv2.fillPoly(tentative, [np.array(points, dtype=np.int32)], 255)
            except ValueError:
                continue
            if not np.any(forbidden & (tentative > 0)):
                mask = np.maximum(mask, tentative)
                forbidden = forbidden | (tentative > 0)
                break
    return mask


def _files(directory):
    found = []
    for pattern in IMAGE_GLOBS:
        found.extend(glob.glob(os.path.join(directory, pattern)))
    unique = []
    seen = set()
    for path in sorted(found):
        key = str(Path(path).resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _mask_for(mask_dir, stem):
    for name in (f"{stem}_mask.png", f"{stem}.png", f"{stem}_mask.jpg", f"{stem}.jpg"):
        path = os.path.join(mask_dir, name)
        if os.path.exists(path):
            return path
    return None


class RecoverDataset(Dataset):
    def __init__(self, dataset_root, resolution=512):
        self.resolution = resolution
        self.samples = []
        root = Path(dataset_root)
        for sub in sorted(path for path in root.iterdir() if path.is_dir()):
            if is_excluded(sub.name):
                continue
            train_dir = sub / "train"
            ng_dir = train_dir / "NG"
            mask_dir = train_dir / "refined_mask"
            if not mask_dir.exists():
                mask_dir = train_dir / "pesudo_mask"
            if ng_dir.exists() and mask_dir.exists():
                for image_path in _files(str(ng_dir)):
                    mask_path = _mask_for(str(mask_dir), Path(image_path).stem)
                    if mask_path:
                        self.samples.append((image_path, mask_path))
            ok_dir = train_dir / "OK"
            if ok_dir.exists():
                for image_path in _files(str(ok_dir)):
                    self.samples.append((image_path, None))
        self.image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        self.mask_transform = transforms.ToTensor()
        print(f"Recover-Anything samples: {len(self.samples)} from {dataset_root}")

    def __len__(self):
        return len(self.samples)

    def _crop(self, image, mask):
        array = np.array(image)
        coords = np.where(mask > 0)
        white = np.zeros_like(array)
        if len(coords[0]):
            white[coords[0], coords[1]] = 255
            center_y = int(np.mean(coords[0]))
            center_x = int(np.mean(coords[1]))
        else:
            center_y = array.shape[0] // 2
            center_x = array.shape[1] // 2
        half = self.resolution // 2
        left = max(0, center_x - half)
        top = max(0, center_y - half)
        right = min(array.shape[1], center_x + half)
        bottom = min(array.shape[0], center_y + half)
        image_crop = image.crop((left, top, right, bottom))
        mask_crop = Image.fromarray(white).crop((left, top, right, bottom))
        return self._fit(image_crop), self._fit(mask_crop).convert("L")

    def _fit(self, image):
        width, height = image.size
        if width >= self.resolution and height >= self.resolution:
            left = (width - self.resolution) // 2
            top = (height - self.resolution) // 2
            return image.crop((left, top, left + self.resolution, top + self.resolution))
        canvas = Image.new("RGB", (self.resolution, self.resolution), (128, 128, 128))
        canvas.paste(image, ((self.resolution - width) // 2, (self.resolution - height) // 2))
        return canvas

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        try:
            image = Image.open(image_path).convert("RGB")
            image.load()
        except (OSError, Image.UnidentifiedImageError):
            image = Image.new("RGB", (self.resolution, self.resolution), (128, 128, 128))
        defect = None
        if mask_path is not None:
            try:
                defect = np.array(Image.open(mask_path).convert("L"))
            except (OSError, Image.UnidentifiedImageError):
                defect = None
        random_mask = generate_random_masks((image.size[1], image.size[0]), existing_mask=defect)
        target, condition = self._crop(image, random_mask)
        return {
            "pixel_values": self.image_transform(target),
            "conditioning_pixel_values": self.mask_transform(condition),
        }


def collate_recover(batch):
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]).float(),
        "conditioning_pixel_values": torch.stack([item["conditioning_pixel_values"] for item in batch]).float(),
    }
