"""
Mask-Based Batch Optimizer

Generates multiple defect masks within a target region by analyzing the
reference mask's shape and applying geometric/morphological transformations.

Supports:
- Contour template library from folder of mask images
- Similarity-based template matching
- Multi-contour composition per mask
- Perspective, elastic, wave, shear, and noise augmentations
"""

import cv2
import numpy as np
import random
import os
import glob
from typing import List, Tuple, Optional, Dict


class ContourTemplateLibrary:
    """Contour template library loaded from a folder of mask images."""

    def __init__(self, template_folder: Optional[str] = None,
                 min_contour_area: float = 20.0):
        self.template_folder = template_folder
        self.min_contour_area = min_contour_area
        self.contour_templates = []
        self.contour_features = []

        if template_folder and os.path.exists(template_folder):
            self._load_templates_from_folder()

    def _load_templates_from_folder(self):
        print(f"Loading contour templates from: {self.template_folder}")
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(self.template_folder, ext)))
            image_files.extend(glob.glob(os.path.join(self.template_folder, ext.upper())))

        print(f"Found {len(image_files)} images")
        valid_count = 0

        for img_path in image_files:
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                _, binary_mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for contour in contours:
                    if cv2.contourArea(contour) < self.min_contour_area:
                        continue
                    normalized = self._normalize_contour(contour)
                    features = self._extract_contour_features(normalized)
                    if features:
                        self.contour_templates.append(normalized)
                        self.contour_features.append(features)
                        valid_count += 1
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

        print(f"Loaded {valid_count} valid contour templates")

    def _normalize_contour(self, contour: np.ndarray) -> np.ndarray:
        if len(contour) < 3:
            return contour.astype(np.float32)
        x, y, w, h = cv2.boundingRect(contour)
        normalized = contour.copy().astype(np.float32)
        normalized[:, 0, 0] = (normalized[:, 0, 0] - x) / max(w, 1)
        normalized[:, 0, 1] = (normalized[:, 0, 1] - y) / max(h, 1)
        return normalized

    def denormalize_contour(self, normalized_contour: np.ndarray,
                           target_size: Tuple[int, int],
                           target_center: Tuple[int, int]) -> np.ndarray:
        if len(normalized_contour) < 3:
            return normalized_contour.astype(np.int32)
        target_w, target_h = target_size
        center_x, center_y = target_center
        restored = normalized_contour.copy().astype(np.float32)
        restored[:, 0, 0] = restored[:, 0, 0] * target_w
        restored[:, 0, 1] = restored[:, 0, 1] * target_h
        restored[:, 0, 0] += center_x - target_w // 2
        restored[:, 0, 1] += center_y - target_h // 2
        return restored.astype(np.int32)

    def _extract_contour_features(self, contour: np.ndarray) -> Dict:
        if len(contour) < 3:
            return {}
        try:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / max(h, 1)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            moments = cv2.moments(contour)
            if moments['m00'] != 0:
                hu_moments = cv2.HuMoments(moments).flatten()
                hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
            else:
                hu_moments = np.zeros(7)
            return {
                'area': area, 'perimeter': perimeter, 'circularity': circularity,
                'aspect_ratio': aspect_ratio, 'solidity': solidity,
                'hu_moments': hu_moments,
            }
        except Exception:
            return {}

    def find_similar_contours(self, reference_contour: np.ndarray,
                              top_k: int = 3) -> List[np.ndarray]:
        if not self.contour_templates:
            return []
        ref_features = self._extract_contour_features(reference_contour)
        if not ref_features:
            return random.sample(self.contour_templates,
                                 min(top_k, len(self.contour_templates)))
        similarities = []
        for tf in self.contour_features:
            similarities.append(self._calculate_similarity(ref_features, tf) if tf else 0)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.contour_templates[i] for i in top_indices]

    def _calculate_similarity(self, f1: Dict, f2: Dict) -> float:
        weights = {'circularity': 0.2, 'aspect_ratio': 0.2, 'solidity': 0.2, 'hu_moments': 0.4}
        similarity = 0.0
        weight_sum = 0.0
        for name, w in weights.items():
            if name in f1 and name in f2:
                if name == 'hu_moments':
                    s = 1.0 / (1.0 + np.mean(np.abs(f1[name] - f2[name])))
                else:
                    v1, v2 = f1[name], f2[name]
                    s = 1.0 - abs(v1 - v2) / max(v1, v2) if v1 > 0 and v2 > 0 else 0
                similarity += w * s
                weight_sum += w
        return similarity / max(weight_sum, 1e-6)

    def get_random_template(self) -> Optional[np.ndarray]:
        if not self.contour_templates:
            return None
        return random.choice(self.contour_templates).copy()


class MaskBasedBatchOptimizer:
    """Generates multiple similar masks within a target region."""

    def __init__(self, num_generated_masks: int = 10,
                 template_folder: Optional[str] = None,
                 min_contour_area: float = 20.0):
        self.num_generated_masks = num_generated_masks
        self.contour_library = ContourTemplateLibrary(template_folder, min_contour_area)
        self._initialize_template_contours()

    def set_template_folder(self, template_folder: str, min_contour_area: float = 20.0):
        self.contour_library = ContourTemplateLibrary(template_folder, min_contour_area)

    # ---- Predefined contour shapes ----
    def _initialize_template_contours(self):
        self.template_contours = {
            'scratch': self._create_scratch_contour(),
            'circle': self._create_circle_contour(),
            'ellipse': self._create_ellipse_contour(),
            'irregular': self._create_irregular_contour(),
        }

    def _create_scratch_contour(self, length=100, width=8):
        pts = []
        n = 20
        for i in range(n):
            t = i / (n - 1)
            x = int(t * length)
            y = int(width / 2 + random.uniform(-width / 4, width / 4) + np.sin(t * np.pi * 4) * width / 8)
            pts.append([x, y])
        for i in range(n - 1, -1, -1):
            t = i / (n - 1)
            x = int(t * length)
            y = int(-width / 2 + random.uniform(-width / 4, width / 4) + np.sin(t * np.pi * 4) * width / 8)
            pts.append([x, y])
        return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

    def _create_circle_contour(self, radius=30):
        pts = []
        for i in range(32):
            a = 2 * np.pi * i / 32
            r = radius + random.uniform(-radius * 0.1, radius * 0.1)
            pts.append([int(r * np.cos(a)), int(r * np.sin(a))])
        return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

    def _create_ellipse_contour(self, width=60, height=30):
        pts = []
        for i in range(32):
            a = 2 * np.pi * i / 32
            w = width / 2 + random.uniform(-width * 0.05, width * 0.05)
            h = height / 2 + random.uniform(-height * 0.05, height * 0.05)
            pts.append([int(w * np.cos(a)), int(h * np.sin(a))])
        return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

    def _create_irregular_contour(self, base_radius=35):
        pts = []
        for i in range(16):
            a = 2 * np.pi * i / 16 + random.uniform(-0.2, 0.2)
            r = base_radius * random.uniform(0.5, 1.5)
            pts.append([int(r * np.cos(a)), int(r * np.sin(a))])
        return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

    def get_random_template_contour(self, target_size=(100, 100), target_center=(50, 50)):
        if self.contour_library.contour_templates:
            nc = self.contour_library.get_random_template()
            if nc is not None:
                return self.contour_library.denormalize_contour(nc, target_size, target_center)
        return random.choice(list(self.template_contours.values())).copy()

    # ---- Analysis ----
    def extract_mask_contour(self, mask):
        binary = (mask > 128).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours

    def analyze_reference_mask_shape(self, reference_mask):
        contours = self.extract_mask_contour(reference_mask)
        if not contours:
            return {'contours': [], 'properties': []}
        shape_features = {'contours': contours, 'properties': []}
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 10:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
            else:
                ellipse = ((x + w // 2, y + h // 2), (w // 2, h // 2), 0)
            shape_features['properties'].append({
                'area': area, 'bbox': (x, y, w, h),
                'aspect_ratio': w / h if h > 0 else 1.0,
                'solidity': area / hull_area if hull_area > 0 else 1.0,
                'circularity': circularity, 'perimeter': perimeter,
                'ellipse': ellipse, 'contour': contour,
            })
        return shape_features

    # ---- Position generation ----
    def create_grid_positions(self, target_bbox, num_positions, margin=20):
        y1, x1, y2, x2 = target_bbox
        aw = x2 - x1 - 2 * margin
        ah = y2 - y1 - 2 * margin
        if aw <= 0 or ah <= 0:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            return [(cx, cy)] * num_positions
        cols = int(np.ceil(np.sqrt(num_positions * aw / ah)))
        rows = int(np.ceil(num_positions / cols))
        positions = []
        for i in range(num_positions):
            r, c = i // cols, i % cols
            cw, ch = aw / cols, ah / rows
            px = int(x1 + margin + c * cw + random.uniform(0, cw))
            py = int(y1 + margin + r * ch + random.uniform(0, ch))
            positions.append((px, py))
        return positions

    def generate_nearby_positions(self, base_pos, num, spread_radius, target_region_mask):
        positions = [base_pos]
        bx, by = base_pos
        for _ in range(1, num):
            for _ in range(20):
                a = random.uniform(0, 2 * np.pi)
                d = random.uniform(spread_radius * 0.3, spread_radius)
                nx = bx + int(d * np.cos(a))
                ny = by + int(d * np.sin(a))
                if (0 <= ny < target_region_mask.shape[0] and
                    0 <= nx < target_region_mask.shape[1] and
                    target_region_mask[ny, nx] > 128):
                    positions.append((nx, ny))
                    break
            else:
                ox = random.randint(-spread_radius // 4, spread_radius // 4)
                oy = random.randint(-spread_radius // 4, spread_radius // 4)
                nx = max(0, min(target_region_mask.shape[1] - 1, bx + ox))
                ny = max(0, min(target_region_mask.shape[0] - 1, by + oy))
                positions.append((nx, ny))
        return positions

    def find_alternative_position(self, orig_pos, existing_mask, template_size, target_region_mask):
        sr = max(template_size) // 2
        ox, oy = orig_pos
        for _ in range(10):
            a = random.uniform(0, 2 * np.pi)
            d = random.uniform(sr * 0.5, sr * 1.5)
            nx = ox + int(d * np.cos(a))
            ny = oy + int(d * np.sin(a))
            if (0 <= ny < target_region_mask.shape[0] and
                0 <= nx < target_region_mask.shape[1] and
                target_region_mask[ny, nx] > 128):
                cs = min(template_size) // 3
                y1 = max(0, ny - cs); y2 = min(existing_mask.shape[0], ny + cs)
                x1 = max(0, nx - cs); x2 = min(existing_mask.shape[1], nx + cs)
                ov = np.sum(existing_mask[y1:y2, x1:x2] > 0)
                total = (y2 - y1) * (x2 - x1)
                if total > 0 and ov / total < 0.3:
                    return (nx, ny)
        return None

    # ---- Transforms ----
    def apply_perspective_transform(self, contour, intensity=0.2):
        if len(contour) < 4:
            return contour
        x, y, w, h = cv2.boundingRect(contour)
        ms = intensity * min(w, h) / 2
        src = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        dst = np.float32([[x + random.uniform(-ms, ms), y + random.uniform(-ms, ms)],
                          [x + w + random.uniform(-ms, ms), y + random.uniform(-ms, ms)],
                          [x + w + random.uniform(-ms, ms), y + h + random.uniform(-ms, ms)],
                          [x + random.uniform(-ms, ms), y + h + random.uniform(-ms, ms)]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.perspectiveTransform(contour.reshape(-1, 1, 2).astype(np.float32), M).astype(np.int32)

    def apply_non_uniform_scaling(self, contour, scale_x_range=(0.7, 1.4), scale_y_range=(0.7, 1.4)):
        if len(contour) < 3:
            return contour
        M = cv2.moments(contour)
        cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
        cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
        sx, sy = random.uniform(*scale_x_range), random.uniform(*scale_y_range)
        sc = contour.copy().astype(np.float32).reshape(-1, 2)
        sc[:, 0] = cx + (sc[:, 0] - cx) * sx
        sc[:, 1] = cy + (sc[:, 1] - cy) * sy
        return sc.astype(np.int32).reshape(-1, 1, 2)

    def apply_shear_transform(self, contour, shear_x=0.0, shear_y=0.0):
        if len(contour) < 3:
            return contour
        M = np.array([[1, shear_x, 0], [shear_y, 1, 0]], dtype=np.float32)
        return cv2.transform(contour.reshape(-1, 1, 2).astype(np.float32), M).astype(np.int32)

    def apply_wave_distortion(self, contour, amp=10.0, freq=2.0, direction='both'):
        if len(contour) < 3:
            return contour
        x, y, w, h = cv2.boundingRect(contour)
        dc = contour.copy().astype(np.float32).reshape(-1, 2)
        for i in range(len(dc)):
            px, py = dc[i]
            if direction in ['x', 'both']:
                dc[i][0] += amp * np.sin((py - y) / max(h, 1) * freq * 2 * np.pi)
            if direction in ['y', 'both']:
                dc[i][1] += amp * np.sin((px - x) / max(w, 1) * freq * 2 * np.pi)
        return dc.astype(np.int32).reshape(-1, 1, 2)

    def apply_random_noise_to_contour(self, contour, noise_intensity=2.0):
        if len(contour) < 3:
            return contour
        nc = contour.copy().astype(np.float32).reshape(-1, 2)
        for i in range(len(nc)):
            nc[i][0] += random.gauss(0, noise_intensity)
            nc[i][1] += random.gauss(0, noise_intensity)
        return nc.astype(np.int32).reshape(-1, 1, 2)

    def _apply_morphological_transform(self, contour, edge_variation, mask_shape):
        temp = np.zeros(mask_shape, dtype=np.uint8)
        cv2.fillPoly(temp, [contour], 255)
        av = abs(edge_variation)
        ks = max(1, int(av * 30))
        if ks % 2 == 0: ks += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        iters = random.randint(1, max(1, int(av * 10)))
        if edge_variation > 0:
            morphed = cv2.dilate(temp, kernel, iterations=iters)
        else:
            morphed = cv2.erode(temp, kernel, iterations=iters)
        mc, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if mc:
            nc = max(mc, key=cv2.contourArea)
            if cv2.contourArea(nc) >= cv2.contourArea(contour) * 0.1:
                return nc
        return contour

    def _apply_basic_transform(self, contour, target_center, scale_factor, rotation_angle):
        M = cv2.moments(contour)
        cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
        cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
        cf = contour.astype(np.float32).reshape(-1, 2)
        cf = cf - np.array([cx, cy])
        cf = cf * scale_factor
        if rotation_angle != 0:
            c, s = np.cos(rotation_angle), np.sin(rotation_angle)
            rm = np.array([[c, -s], [s, c]])
            cf = np.dot(cf, rm.T)
        cf = cf + np.array(target_center)
        return cf.astype(np.int32).reshape(-1, 1, 2)

    def transform_contour_to_position_enhanced(self, contour, target_center,
            scale_factor=1.0, rotation_angle=0.0, edge_variation=0.1,
            mask_shape=None, enable_perspective=True, enable_elastic=False,
            enable_wave=True, enable_non_uniform_scale=True,
            enable_shear=True, enable_noise=True):
        cc = contour.copy()
        if edge_variation != 0 and mask_shape is not None:
            cc = self._apply_morphological_transform(cc, edge_variation, mask_shape)
        if enable_perspective and random.random() < 0.4:
            cc = self.apply_perspective_transform(cc, random.uniform(0.1, 0.3))
        if enable_non_uniform_scale and random.random() < 0.6:
            cc = self.apply_non_uniform_scaling(cc, (0.8, 1.3), (0.8, 1.3))
        if enable_shear and random.random() < 0.3:
            cc = self.apply_shear_transform(cc, random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2))
        if enable_wave and random.random() < 0.3:
            cc = self.apply_wave_distortion(cc, random.uniform(3, 8), random.uniform(1, 3), random.choice(['x', 'y', 'both']))
        cc = self._apply_basic_transform(cc, target_center, scale_factor, rotation_angle)
        if enable_noise and random.random() < 0.2:
            cc = self.apply_random_noise_to_contour(cc, random.uniform(0.5, 2.0))
        return cc

    def transform_contour_to_position(self, contour, target_center,
            scale_factor=1.0, rotation_angle=0.0, edge_variation=0.1, mask_shape=None):
        cc = contour.copy()
        if edge_variation != 0 and mask_shape is not None:
            cc = self._apply_morphological_transform(cc, edge_variation, mask_shape)
        return self._apply_basic_transform(cc, target_center, scale_factor, rotation_angle)

    def generate_mask_from_contour(self, contour, mask_shape):
        mask = np.zeros(mask_shape, dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        return mask

    # ---- Main generation ----
    def generate_multiple_masks_in_target(self, target_mask, reference_mask,
            num_masks=None, template_probability=0.3,
            enable_advanced_transforms=True, use_similarity_matching=True,
            enable_multi_contour=True, contours_per_mask=(1, 2),
            contour_overlap_threshold=0.1, scale_range=(0.9, 1.2)):
        if num_masks is None:
            num_masks = self.num_generated_masks

        shape_features = self.analyze_reference_mask_shape(reference_mask)
        reference_area = np.sum(reference_mask > 128)

        binary_target = (target_mask > 128).astype(np.uint8)
        contours, _ = cv2.findContours(binary_target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return [np.zeros_like(target_mask) for _ in range(num_masks)]

        largest = max(contours, key=cv2.contourArea)
        tb = cv2.boundingRect(largest)
        target_bbox = (tb[1], tb[0], tb[1] + tb[3], tb[0] + tb[2])

        target_region_mask = np.zeros_like(target_mask)
        cv2.fillPoly(target_region_mask, [largest], 255)

        base_positions = self.create_grid_positions(target_bbox, num_masks, margin=30)

        reference_contour = None
        similar_templates = []
        template_size = (100, 100)
        template_center = (50, 50)

        if shape_features['properties']:
            rp = max(shape_features['properties'], key=lambda x: x['area'])
            reference_contour = rp['contour']
            rb = cv2.boundingRect(reference_contour)
            template_size = (rb[2], rb[3])
            template_center = (template_size[0] // 2, template_size[1] // 2)
            if use_similarity_matching and self.contour_library.contour_templates:
                normalized_similar = self.contour_library.find_similar_contours(reference_contour, 10)
                similar_templates = [
                    self.contour_library.denormalize_contour(nc, template_size, template_center)
                    for nc in normalized_similar
                ]

        generated_masks = []
        for i, bp in enumerate(base_positions):
            if enable_multi_contour:
                mask = self._gen_multi(bp, target_region_mask, reference_contour,
                    similar_templates, template_size, template_center,
                    template_probability, use_similarity_matching,
                    enable_advanced_transforms, contours_per_mask,
                    contour_overlap_threshold, target_mask.shape, i + 1,
                    scale_range, reference_area)
            else:
                mask = self._gen_single(bp, target_region_mask, reference_contour,
                    similar_templates, template_size, template_center,
                    template_probability, use_similarity_matching,
                    enable_advanced_transforms, target_mask.shape, i + 1,
                    scale_range, reference_area)
            generated_masks.append(mask)
        return generated_masks

    def _pick_contour(self, ref_contour, similar_templates, template_size,
                      template_center, template_probability, use_similarity_matching):
        if random.random() < template_probability:
            if use_similarity_matching and similar_templates:
                return random.choice(similar_templates).copy()
            return self.get_random_template_contour(template_size, template_center)
        if ref_contour is not None:
            return ref_contour
        if use_similarity_matching and similar_templates:
            return random.choice(similar_templates).copy()
        return self.get_random_template_contour(template_size, template_center)

    def _rand_transform_params(self, scale_range):
        sf = random.uniform(scale_range[0], scale_range[1])
        ra = random.uniform(-np.pi / 3, np.pi / 3)
        mt = random.choice(['erode', 'dilate', 'none'])
        ev = (-random.uniform(0.02, 0.1) if mt == 'erode'
              else random.uniform(0.02, 0.1) if mt == 'dilate' else 0)
        return sf, ra, ev

    def _gen_multi(self, base_pos, trm, ref_contour, similar_templates,
            ts, tc, tp, usm, eat, cpm, cot, ms, idx, sr, ra):
        nc = random.randint(cpm[0], cpm[1])
        combined = np.zeros(ms, dtype=np.uint8)
        positions = self.generate_nearby_positions(base_pos, nc, min(ts) // 2, trm)
        for pos in positions:
            cc = self._pick_contour(ref_contour, similar_templates, ts, tc, tp, usm)
            sf, rot, ev = self._rand_transform_params(sr)
            tc_ = (self.transform_contour_to_position_enhanced(cc, pos, sf, rot, ev, ms)
                   if eat else self.transform_contour_to_position(cc, pos, sf, rot, ev, ms))
            sm = cv2.bitwise_and(self.generate_mask_from_contour(tc_, ms), trm)
            if np.sum(combined > 0) > 0:
                ov = np.sum(cv2.bitwise_and(combined, sm) > 0)
                sa = np.sum(sm > 0)
                if sa > 0 and ov / sa > cot:
                    np_ = self.find_alternative_position(pos, combined, ts, trm)
                    if np_:
                        tc_ = (self.transform_contour_to_position_enhanced(cc, np_, sf, rot, ev, ms)
                               if eat else self.transform_contour_to_position(cc, np_, sf, rot, ev, ms))
                        sm = cv2.bitwise_and(self.generate_mask_from_contour(tc_, ms), trm)
                    else:
                        continue
            combined = cv2.bitwise_or(combined, sm)
        return combined

    def _gen_single(self, pos, trm, ref_contour, similar_templates,
            ts, tc, tp, usm, eat, ms, idx, sr, ra):
        cc = self._pick_contour(ref_contour, similar_templates, ts, tc, tp, usm)
        sf, rot, ev = self._rand_transform_params(sr)
        tc_ = (self.transform_contour_to_position_enhanced(cc, pos, sf, rot, ev, ms)
               if eat else self.transform_contour_to_position(cc, pos, sf, rot, ev, ms))
        gm = cv2.bitwise_and(self.generate_mask_from_contour(tc_, ms), trm)
        if np.sum(gm > 128) < 20:
            sf2 = random.uniform(sr[1], sr[1] * 1.2)
            tc_ = (self.transform_contour_to_position_enhanced(cc, pos, sf2, 0, ev * 0.5, ms,
                        enable_perspective=False, enable_wave=False)
                   if eat else self.transform_contour_to_position(cc, pos, sf2, 0, ev * 0.5, ms))
            gm = cv2.bitwise_and(self.generate_mask_from_contour(tc_, ms), trm)
        return gm
