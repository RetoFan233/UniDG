"""Crop helpers used when the Inpainting Agent restores a normal image."""

import math

import cv2
import numpy as np


def _ratio_scale(area_ratio, knee=0.6, beta=0.1):
    if area_ratio < knee:
        return beta + (1 - beta) / knee * area_ratio
    return 1.0


def get_bbox_from_mask(mask):
    height, width = mask.shape[:2]
    if mask.sum() < 10:
        return 0, height, 0, width
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return int(y1), int(y2), int(x1), int(x2)


def expand_bbox(mask, box, min_crop=0):
    y1, y2, x1, x2 = box
    height, width = mask.shape[:2]
    area_ratio = ((y2 - y1 + 1) * (x2 - x1 + 1)) / float(height * width)
    area_ratio = max(area_ratio, 1e-8)
    ratio = math.sqrt(_ratio_scale(area_ratio) / area_ratio)
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)
    box_h = max(ratio * (y2 - y1 + 1), min_crop)
    box_w = max(ratio * (x2 - x1 + 1), min_crop)
    x1 = max(0, int(center_x - box_w * 0.5))
    x2 = min(width, int(center_x + box_w * 0.5))
    y1 = max(0, int(center_y - box_h * 0.5))
    y2 = min(height, int(center_y + box_h * 0.5))
    return y1, y2, x1, x2


def box_to_square(image, box):
    height, width = image.shape[:2]
    y1, y2, x1, x2 = box
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    box_h, box_w = y2 - y1, x2 - x1
    if box_h >= box_w:
        x1 = center_x - box_h // 2
        x2 = center_x + box_h // 2
    else:
        y1 = center_y - box_w // 2
        y2 = center_y + box_w // 2
    return max(0, y1), min(height, y2), max(0, x1), min(width, x2)


def pad_to_square(image, pad_value):
    height, width = image.shape[:2]
    if height == width:
        return image
    pad = abs(height - width)
    pad_1 = pad // 2
    pad_2 = pad - pad_1
    if image.ndim == 2:
        padding = ((0, 0), (pad_1, pad_2)) if height > width else ((pad_1, pad_2), (0, 0))
    else:
        padding = ((0, 0), (pad_1, pad_2), (0, 0)) if height > width else ((pad_1, pad_2), (0, 0), (0, 0))
    return np.pad(image, padding, constant_values=pad_value)


def crop_back(prediction, original, crop_box, inner_hw, padded_hw):
    """Paste the square Fill output back into the original image."""
    inner_h, inner_w = inner_hw
    padded_h, padded_w = padded_hw
    y1, y2, x1, x2 = crop_box
    prediction = cv2.resize(prediction, (padded_w, padded_h))
    margin = 2
    if inner_w < padded_w:
        pad_1 = (padded_w - inner_w) // 2
        pad_2 = padded_w - inner_w - pad_1
        prediction = prediction[:, pad_1:-pad_2 or None, :]
    elif inner_h < padded_h:
        pad_1 = (padded_h - inner_h) // 2
        pad_2 = padded_h - inner_h - pad_1
        prediction = prediction[pad_1:-pad_2 or None, :, :]
    restored = original.copy()
    restored[y1 + margin:y2 - margin, x1 + margin:x2 - margin, :] = prediction[margin:-margin, margin:-margin]
    return restored


def expand_mask_to_ratio(mask, target_ratio, max_iterations=50):
    total = mask.size
    target = int(total * target_ratio)
    if int(mask.sum()) >= target:
        return mask
    grown = mask.copy()
    original = mask.copy()
    kernel_size = 3
    for iteration in range(max_iterations):
        if iteration > 20:
            kernel_size = 7
        elif iteration > 10:
            kernel_size = 5
        grown = cv2.dilate(grown, np.ones((kernel_size, kernel_size), np.uint8), iterations=1)
        if int(grown.sum()) >= target:
            if int(grown.sum()) > target * 1.2 and kernel_size > 3:
                return cv2.dilate(original, np.ones((kernel_size - 2, kernel_size - 2), np.uint8), iterations=iteration + 1)
            return grown
    return grown
