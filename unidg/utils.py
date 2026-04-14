"""
Image processing utility functions for cropping, blending, and mask operations.
"""

import numpy as np
import cv2
import math


def f(r, T=0.6, beta=0.1):
    return np.where(r < T, beta + (1 - beta) / T * r, 1)


def get_bbox_from_mask(mask):
    """Get the bounding box of a binary mask."""
    h, w = mask.shape[0], mask.shape[1]
    if mask.sum() < 10:
        return 0, h, 0, w
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (y1, y2, x1, x2)


def expand_bbox(mask, yyxx, ratio, min_crop=0):
    """Expand the bounding box based on area ratio."""
    y1, y2, x1, x2 = yyxx
    H, W = mask.shape[0], mask.shape[1]

    yyxx_area = (y2 - y1 + 1) * (x2 - x1 + 1)
    r1 = yyxx_area / (H * W)
    r2 = f(r1)
    ratio = math.sqrt(r2 / r1)

    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    h = ratio * (y2 - y1 + 1)
    w = ratio * (x2 - x1 + 1)
    h = max(h, min_crop)
    w = max(w, min_crop)

    x1 = int(xc - w * 0.5)
    x2 = int(xc + w * 0.5)
    y1 = int(yc - h * 0.5)
    y2 = int(yc + h * 0.5)

    x1 = max(0, x1)
    x2 = min(W, x2)
    y1 = max(0, y1)
    y2 = min(H, y2)
    return (y1, y2, x1, x2)


def pad_to_square(image, pad_value=255, random=False):
    """Pad the image to a square shape."""
    H, W = image.shape[0], image.shape[1]
    if H == W:
        return image

    padd = abs(H - W)
    if random:
        padd_1 = int(np.random.randint(0, padd))
    else:
        padd_1 = int(padd / 2)
    padd_2 = padd - padd_1

    if len(image.shape) == 2:
        if H > W:
            pad_param = ((0, 0), (padd_1, padd_2))
        else:
            pad_param = ((padd_1, padd_2), (0, 0))
    elif len(image.shape) == 3:
        if H > W:
            pad_param = ((0, 0), (padd_1, padd_2), (0, 0))
        else:
            pad_param = ((padd_1, padd_2), (0, 0), (0, 0))

    image = np.pad(image, pad_param, 'constant', constant_values=pad_value)
    return image


def expand_image_mask(image, mask, ratio=1.4):
    """Expand image and mask by padding."""
    h, w = image.shape[0], image.shape[1]
    H, W = int(h * ratio), int(w * ratio)
    h1 = int((H - h) // 2)
    h2 = H - h - h1
    w1 = int((W - w) // 2)
    w2 = W - w - w1

    pad_param_image = ((h1, h2), (w1, w2), (0, 0))
    pad_param_mask = ((h1, h2), (w1, w2))
    image = np.pad(image, pad_param_image, 'constant', constant_values=255)
    mask = np.pad(mask, pad_param_mask, 'constant', constant_values=0)
    return image, mask


def box2squre(image, box):
    """Convert a bounding box to a square shape."""
    H, W = image.shape[0], image.shape[1]
    y1, y2, x1, x2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    h, w = y2 - y1, x2 - x1

    if h >= w:
        x1 = cx - h // 2
        x2 = cx + h // 2
    else:
        y1 = cy - w // 2
        y2 = cy + w // 2
    x1 = max(0, x1)
    x2 = min(W, x2)
    y1 = max(0, y1)
    y2 = min(H, y2)
    return (y1, y2, x1, x2)


def crop_back(pred, tar_image, extra_sizes, tar_box_yyxx_crop):
    """Crop predicted image back to the original image (direct replacement)."""
    H1, W1, H2, W2 = extra_sizes
    y1, y2, x1, x2 = tar_box_yyxx_crop
    pred = cv2.resize(pred, (W2, H2))
    m = 2

    if W1 == H1:
        if m != 0:
            tar_image[y1 + m:y2 - m, x1 + m:x2 - m, :] = pred[m:-m, m:-m]
        else:
            tar_image[y1:y2, x1:x2, :] = pred[:, :]
        return tar_image

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:, pad1:-pad2, :]
    else:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1:-pad2, :, :]

    gen_image = tar_image.copy()
    if m != 0:
        gen_image[y1 + m:y2 - m, x1 + m:x2 - m, :] = pred[m:-m, m:-m]
    else:
        gen_image[y1:y2, x1:x2, :] = pred[:, :]
    return gen_image


def _histogram_matching(source, reference):
    """Match the histogram of source image to reference."""
    matched = np.zeros_like(source)
    for channel in range(source.shape[2]):
        matched[:, :, channel] = _match_histogram_channel(
            source[:, :, channel],
            reference[:, :, channel]
        )
    return matched


def _match_histogram_channel(source, reference):
    """Match histogram for a single channel."""
    def get_cdf(image):
        hist, bins = np.histogram(image.flatten(), 256, [0, 256])
        cdf = hist.cumsum()
        cdf_normalized = cdf / float(cdf.max())
        return cdf_normalized

    source_cdf = get_cdf(source)
    reference_cdf = get_cdf(reference)

    lookup_table = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(reference_cdf - source_cdf[i])
        lookup_table[i] = np.argmin(diff)

    matched = cv2.LUT(source, lookup_table)
    return matched


def crop_back_s1(pred, tar_image, extra_sizes, tar_box_yyxx_crop,
                 is_histogram_refine=True, tar_mask_original=None):
    """Crop back with gaussian blending and optional histogram refinement."""
    H1, W1, H2, W2 = extra_sizes
    y1, y2, x1, x2 = tar_box_yyxx_crop
    pred = cv2.resize(pred, (W2, H2))
    m = 2

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:, pad1:W2 - pad2, :]
    elif H1 < H2:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1:H2 - pad2, :, :]

    roi_h, roi_w = y2 - y1, x2 - x1
    if pred.shape[0] != roi_h or pred.shape[1] != roi_w:
        pred = cv2.resize(pred, (roi_w, roi_h))

    gen_image = tar_image.copy()
    if m != 0 and roi_h > 2 * m and roi_w > 2 * m:
        gen_image[y1 + m:y2 - m, x1 + m:x2 - m, :] = pred[m:-m, m:-m]
    else:
        gen_image[y1:y2, x1:x2, :] = pred[:, :]

    if is_histogram_refine:
        tar_roi = tar_image[y1:y2, x1:x2, :].copy()
        gen_roi = gen_image[y1:y2, x1:x2, :].copy()
        matched_roi = _histogram_matching(gen_roi, tar_roi)
        gen_image[y1:y2, x1:x2, :] = matched_roi

    mask_limit = None
    if tar_mask_original is not None:
        mask_limit = tar_mask_original[y1:y2, x1:x2].copy().astype(np.float32)
        if mask_limit.max() > 1:
            mask_limit = mask_limit / 255.0
        mask_limit = np.clip(mask_limit, 0.0, 1.0)
        mask_limit = (mask_limit > 0.5).astype(np.float32)

    blend_width = 10
    max_blend_width = min(roi_h // 4, roi_w // 4, 20)
    blend_width = min(blend_width, max_blend_width)

    if blend_width <= 0 or roi_h <= 4 or roi_w <= 4:
        if mask_limit is None:
            return gen_image
        mask = mask_limit
    else:
        mask = np.zeros((roi_h, roi_w), dtype=np.float32)
        y_coords, x_coords = np.ogrid[0:roi_h, 0:roi_w]
        dist_to_edges = np.minimum(
            np.minimum(y_coords, roi_h - 1 - y_coords),
            np.minimum(x_coords, roi_w - 1 - x_coords)
        )
        max_possible_dist = min(roi_h // 2, roi_w // 2)
        if max_possible_dist > 0:
            normalized_dist = np.clip(
                dist_to_edges.astype(np.float32) / max_possible_dist, 0, 1
            )
            boundary_threshold = 0.25
            boundary_mask = normalized_dist <= boundary_threshold
            mask[boundary_mask] = (
                normalized_dist[boundary_mask] / boundary_threshold
            ) * 0.02
            center_mask = normalized_dist > boundary_threshold
            if np.any(center_mask):
                center_normalized = (
                    (normalized_dist[center_mask] - boundary_threshold)
                    / (1 - boundary_threshold)
                )
                power_factor = 0.4
                mask[center_mask] = np.power(center_normalized, power_factor)

        if blend_width > 2:
            kernel_size = max(3, blend_width // 3 * 2 + 1)
            if kernel_size % 2 == 0:
                kernel_size += 1
            try:
                sigma = max(0.5, blend_width / 8)
                mask_blurred = cv2.GaussianBlur(
                    mask, (kernel_size, kernel_size), sigma
                )
                edge_width = max(1, blend_width // 4)
                mask_blurred[:edge_width, :] *= 0.1
                mask_blurred[-edge_width:, :] *= 0.1
                mask_blurred[:, :edge_width] *= 0.1
                mask_blurred[:, -edge_width:] *= 0.1
                mask = mask_blurred
            except Exception:
                pass

        if mask_limit is not None:
            mask = mask * mask_limit

    mask_3d = np.stack([mask, mask, mask], axis=2)
    roi_gen = gen_image[y1:y2, x1:x2, :].astype(np.float32)
    roi_tar = tar_image[y1:y2, x1:x2, :].astype(np.float32)
    blended_roi = roi_tar * (1 - mask_3d) + roi_gen * mask_3d
    gen_image[y1:y2, x1:x2, :] = blended_roi.astype(np.uint8)
    return gen_image


def crop_original(pred, tar_image, extra_sizes, tar_box_yyxx_crop, tar_mask_original):
    """Overlay generated defect onto target image using mask directly."""
    H1, W1, H2, W2 = extra_sizes
    y1, y2, x1, x2 = tar_box_yyxx_crop

    pred = cv2.resize(pred, (W2, H2))

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:, pad1:W2 - pad2, :]
    elif H1 < H2:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1:H2 - pad2, :, :]

    target_h, target_w = y2 - y1, x2 - x1
    if pred.shape[0] != target_h or pred.shape[1] != target_w:
        pred = cv2.resize(pred, (target_w, target_h))

    mask_crop = tar_mask_original[y1:y2, x1:x2].copy()
    if mask_crop.max() > 1:
        mask_crop = mask_crop.astype(np.float32) / 255.0
    else:
        mask_crop = mask_crop.astype(np.float32)

    mask_crop_3ch = np.stack([mask_crop, mask_crop, mask_crop], axis=-1)

    gen_image = tar_image.copy()
    tar_crop = tar_image[y1:y2, x1:x2, :].copy()
    blended_crop = pred * mask_crop_3ch + tar_crop * (1 - mask_crop_3ch)
    gen_image[y1:y2, x1:x2, :] = blended_crop.astype(np.uint8)
    return gen_image


def crop_back_smooth(pred, tar_image, extra_sizes, tar_box_yyxx_crop,
                     blend_method="gaussian", blend_width=10):
    """Crop back with smooth blending (gaussian or poisson)."""
    H1, W1, H2, W2 = extra_sizes
    y1, y2, x1, x2 = tar_box_yyxx_crop
    pred = cv2.resize(pred, (W2, H2))
    m = 2

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:, pad1:W2 - pad2, :]
    elif H1 < H2:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1:H2 - pad2, :, :]

    target_h, target_w = y2 - y1, x2 - x1
    if pred.shape[0] != target_h or pred.shape[1] != target_w:
        pred = cv2.resize(pred, (target_w, target_h))

    gen_image = tar_image.copy()

    if blend_method == "gaussian":
        return _gaussian_blend(gen_image, pred, y1, y2, x1, x2, m, blend_width)
    else:
        if m != 0:
            gen_image[y1 + m:y2 - m, x1 + m:x2 - m, :] = pred[m:-m, m:-m]
        else:
            gen_image[y1:y2, x1:x2, :] = pred[:, :]
        return gen_image


def _gaussian_blend(gen_image, pred, y1, y2, x1, x2, m, blend_width):
    """Gaussian weight blending."""
    roi_h, roi_w = y2 - y1, x2 - x1
    mask = np.ones((roi_h, roi_w), dtype=np.float32)

    for i in range(blend_width):
        weight = (i + 1) / blend_width
        if i < roi_h:
            mask[i, :] = weight
        if roi_h - 1 - i >= 0:
            mask[roi_h - 1 - i, :] = weight
        if i < roi_w:
            mask[:, i] = np.minimum(mask[:, i], weight)
        if roi_w - 1 - i >= 0:
            mask[:, roi_w - 1 - i] = np.minimum(mask[:, roi_w - 1 - i], weight)

    mask = cv2.GaussianBlur(
        mask, (blend_width * 2 + 1, blend_width * 2 + 1), blend_width / 3
    )
    mask_3d = np.stack([mask, mask, mask], axis=2)

    roi_orig = gen_image[y1:y2, x1:x2, :].astype(np.float32)
    roi_pred = pred.astype(np.float32)
    blended_roi = roi_orig * (1 - mask_3d) + roi_pred * mask_3d
    gen_image[y1:y2, x1:x2, :] = blended_roi.astype(np.uint8)
    return gen_image
