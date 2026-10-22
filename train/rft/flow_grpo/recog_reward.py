"""Defect-Recog reward used by Consistency-RFT.

The paper describes a ResNet-34 classifier plus a ViT-B/16 segmenter.
The released checkpoint is SegFormer-B5, so this scorer is that updated model.
The score is still the mean of classification accuracy and pixel AUROC, AP, and PRO.
"""

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STANDARD_CATEGORIES = [
    "background", "abrasion", "black spot", "breakage", "bright line", "bruise",
    "bubble", "combined", "deformation", "dehiscence", "dirt", "discoloration",
    "fold", "foreign matter", "glue", "graze", "hole", "indentation", "knife grain",
    "misprint", "missing", "raised", "rust", "scraped", "scratch", "unclear",
    "watermark", "wrinkle",
]


def _strip_wrapper_prefix(state):
    cleaned = {}
    for key, value in state.items():
        cleaned[key[len("model."):] if key.startswith("model.") else key] = value
    return cleaned


def _to_numpy_image(image):
    if isinstance(image, Image.Image):
        array = np.array(image.convert("RGB"))
    elif isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
        if array.ndim == 3 and array.shape[0] in (1, 3):
            array = np.transpose(array, (1, 2, 0))
        if array.max() <= 1.0:
            array = array * 255.0
        array = array.astype(np.uint8)
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
    else:
        array = np.array(image)
        if array.dtype != np.uint8:
            array = (array * 255.0).clip(0, 255).astype(np.uint8) if array.max() <= 1.0 else array.astype(np.uint8)
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
    if array.shape[1] == array.shape[0] * 2:
        array = array[:, array.shape[0]:]
    return array


def _to_numpy_mask(mask):
    if isinstance(mask, Image.Image):
        array = np.array(mask.convert("L"))
    elif isinstance(mask, torch.Tensor):
        array = mask.detach().cpu().numpy()
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        elif array.ndim == 3 and array.shape[-1] == 1:
            array = array[:, :, 0]
        if array.max() <= 1.0:
            array = array * 255.0
        array = array.astype(np.uint8)
    else:
        array = np.array(mask)
        if array.ndim == 3:
            array = array[:, :, 0]
        if array.dtype != np.uint8:
            array = (array * 255.0).clip(0, 255).astype(np.uint8) if float(array.max()) <= 1.0 else array.astype(np.uint8)
    if int(array.max()) <= 1:
        return array > 0
    return array > 127


def _binary_auroc(gt, score):
    gt = gt.reshape(-1).astype(bool)
    score = score.reshape(-1).astype(np.float64)
    n_pos = int(gt.sum())
    n_neg = int(gt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(score, kind="mergesort")
    sorted_gt = gt[order]
    ranks = np.empty(gt.size, dtype=np.float64)
    ranks[order] = np.arange(1, gt.size + 1)
    # Average the ranks of tied scores.
    sorted_score = score[order]
    start = 0
    while start < gt.size:
        end = start + 1
        while end < gt.size and sorted_score[end] == sorted_score[start]:
            end += 1
        if end > start + 1:
            average = ranks[order[start:end]].mean()
            ranks[order[start:end]] = average
        start = end
    sum_pos = ranks[gt].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _average_precision(gt, score):
    gt = gt.reshape(-1).astype(bool)
    score = score.reshape(-1).astype(np.float64)
    n_pos = int(gt.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-score, kind="mergesort")
    hits = np.cumsum(gt[order])
    precision = hits / (np.arange(gt.size) + 1)
    return float(precision[gt[order]].sum() / n_pos)


def _pro(gt, score, max_fpr=0.3, thresholds=20):
    gt = gt.astype(bool)
    if gt.sum() == 0:
        return 0.0
    count, labels = cv2.connectedComponents(gt.astype(np.uint8))
    if count <= 1:
        return 0.0
    regions = [labels == lab for lab in range(1, count)]
    negative = max(int((~gt).sum()), 1)
    fprs = []
    pros = []
    for threshold in np.linspace(score.min(), score.max(), thresholds, endpoint=False):
        binary = score >= threshold
        fprs.append(np.logical_and(binary, ~gt).sum() / negative)
        overlaps = [np.logical_and(binary, region).sum() / region.sum() for region in regions]
        pros.append(float(np.mean(overlaps)))
    fprs = np.array(fprs)
    pros = np.array(pros)
    keep = fprs <= max_fpr
    if not keep.any():
        return 0.0
    xs = np.concatenate([[0.0], fprs[keep], [max_fpr]])
    ys = np.concatenate([[pros[keep][0]], pros[keep], [pros[keep][-1]]])
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    area = np.sum((ys[:-1] + ys[1:]) * np.diff(xs) / 2.0)
    return float(np.clip(area / max_fpr, 0.0, 1.0))


class SegFormerRecogScorer:
    def __init__(self, checkpoint, device, num_classes=28, image_size=512):
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        mapping_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "rewards", "recog", "data", "dataset_mapping.py")
        )
        namespace = {}
        exec(open(mapping_path).read(), namespace)
        self.mapping = namespace["dataset_mapping"]
        self.category_to_id = {name: index for index, name in enumerate(STANDARD_CATEGORIES)}

        config = SegformerConfig.from_pretrained("nvidia/mit-b5")
        config.num_labels = num_classes
        self.model = SegformerForSemanticSegmentation(config)
        checkpoint_obj = torch.load(checkpoint, map_location="cpu")
        state = checkpoint_obj["model_state_dict"] if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj else checkpoint_obj
        stripped = _strip_wrapper_prefix(state)
        missing, _unexpected = self.model.load_state_dict(stripped, strict=False)
        if len(missing) > 20:
            missing, _unexpected = self.model.load_state_dict(state, strict=False)
        if len(missing) > 20:
            raise RuntimeError(f"SegFormer checkpoint does not match nvidia/mit-b5 ({len(missing)} missing tensors)")
        self.model.to(device).eval()
        self.device = device
        self.image_size = image_size
        self.num_classes = num_classes

    def _gt_id(self, dataset_name, defect_name):
        standard = self.mapping.get(dataset_name, {}).get(defect_name)
        if standard in (None, "good"):
            return 0
        return int(self.category_to_id.get(standard, 0))

    @torch.no_grad()
    def score_pair(self, image, mask, dataset_name, defect_name):
        rgb = _to_numpy_image(image)
        gt = _to_numpy_mask(mask)
        rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt.astype(np.uint8), (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST).astype(bool)
        tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        for channel, (mean, std) in enumerate(zip(IMAGENET_MEAN, IMAGENET_STD)):
            tensor[channel] = (tensor[channel] - mean) / std
        logits = self.model(pixel_values=tensor.unsqueeze(0).to(self.device)).logits
        logits = F.interpolate(logits, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        pred = logits.argmax(dim=1)[0].cpu()
        counts = torch.bincount(pred.reshape(-1), minlength=self.num_classes)
        pred_id = int(counts[1:].argmax()) + 1 if int(counts[1:].sum()) > 0 else 0
        accuracy = 1.0 if pred_id == self._gt_id(dataset_name, defect_name) else 0.0
        foreground = torch.softmax(logits, dim=1)[0, 1:].sum(dim=0).cpu().numpy()
        auroc = _binary_auroc(gt, foreground)
        ap = _average_precision(gt, foreground)
        pro = _pro(gt, foreground)
        return (accuracy + auroc + ap + pro) / 4.0

    def __call__(self, images, masks, dataset_names, defect_names):
        return [
            self.score_pair(image, mask, dataset_name, defect_name)
            for image, mask, dataset_name, defect_name in zip(images, masks, dataset_names, defect_names)
        ]
