"""Paper Diversity-SFT sampling.

Three distributions, each traversed once:

1. Single Object Defect-Fill: the same defect image is reference and target.
2. Single Object Intra-Defect Cross-Sampling: another image of the same object
   and the same raw defect. The reference is drawn from the top-3 quality scores.
3. Multi-Object Intra-Defect Cross-Sampling: another object with the same mapped
   defect category. Selection uses the same top-3 rule.

Quality is the appendix score
Q = 0.3 * area + 0.4 * connectivity + 0.3 * color,
with color similarity exp(-||mu_ref - mu_tar||^2 / (2 * 0.1^2)) on RGB means in [0, 1].
"""

import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Datasets held out of the paper run, plus MVTec-AD / VisA which must never be trained on.
SKIP_DATASETS = {
    "mvtec-ad",
    "visa",
    "visa_2",
    "visa-2",
    "GoodsAD",
    "VisionDatasets",
    "LFSIM",
    "RobustAD",
    "AFID",
    "BTAD",
    "Cotton-Fabric",
    "Crack500",
    "GAPs",
    "IPAS",
    "ISP-AD",
    "KolektorSDD2",
    "MTD",
    "Magnetic-defect",
    "HWZK",
    "ShengYi",
    "TianZhun",
    "YiJia",
    "YZ_BOTTLECAP1",
    "YZ_BOTTLECAP2",
    "AITEX",
    "Insulator-Defect-Detection",
    "Apple2023_Cylinder",
    "Apple2023_Hemisphere",
    "BC_Panel",
    "Bearing",
    "CangHan",
    "CNCPAD518",
    "FCRCAM",
    "FSKD8X",
    "GuangTu",
    "GuangZi",
    "JPD7X",
    "JPD8X",
    "KaiYi",
    "LGPBZ",
    "LKMAC",
    "LZ_LCDGlass",
    "NaiShi",
    "NMJ",
    "PengDing",
    "RongQi",
    "ST_iPhone_Camera",
    "TDRCAM",
    "TDSIM",
    "WATCHANO",
    "XinHe_LiXun",
    "ZJCJ",
    "AutoVI",
    "coffee_leaves",
    "ContinualAD",
    "CSDD",
    "DS-VISION",
    "MANTA",
    "MulSen_AD",
    "NanoTwice",
    "PD-REAL",
    "rsdds",
    "Texture-AD",
    "RealIAD2",
}

BENCHMARK_KEYS = {"mvtec-ad", "visa", "visa-2"}
COLOR_SIGMA = 0.1
AREA_COEF = 0.3
CONN_COEF = 0.4
COLOR_COEF = 0.3
IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG", "*.JPEG", "*.BMP")


def is_excluded(name):
    key = name.lower().replace("_", "-")
    if key in BENCHMARK_KEYS:
        return True
    return name in SKIP_DATASETS


def _load_mapping():
    mapping_path = Path(__file__).resolve().parents[3] / "rewards" / "recog" / "data" / "dataset_mapping.py"
    namespace = {}
    exec(mapping_path.read_text(), namespace)
    return namespace["dataset_mapping"]


def _area_score(area_ratio):
    if 0.005 <= area_ratio <= 0.01:
        return 1.0
    if 0.01 < area_ratio <= 0.05:
        return 0.7
    if 0.001 <= area_ratio < 0.005:
        return 0.5
    return 0.1


def _connectivity_score(component_count):
    if component_count == 1:
        return 1.0
    if component_count in (2, 3):
        return 0.5
    return 0.0


def _mask_path_for(mask_dir, base_name):
    for candidate in (
        mask_dir / f"{base_name}_mask.png",
        mask_dir / f"{base_name}.png",
        mask_dir / f"{base_name}_mask.jpg",
        mask_dir / f"{base_name}.jpg",
    ):
        if candidate.exists():
            return candidate
    return None


def _parse_object_defect(base_name):
    parts = base_name.split("-")
    if len(parts) >= 3 and parts[0] and parts[1]:
        return parts[0], parts[1]
    return None, None


def _stats(image_path, mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if mask is None or image is None:
        return None
    binary = mask > 127
    area_ratio = float(binary.mean()) if binary.size else 0.0
    component_count = int(cv2.connectedComponents(binary.astype(np.uint8))[0] - 1)
    if binary.any():
        pixels = image[binary][:, ::-1].astype(np.float32) / 255.0
        color_mean = pixels.mean(axis=0)
    else:
        color_mean = np.zeros(3, dtype=np.float32)
    area = _area_score(area_ratio)
    conn = _connectivity_score(component_count)
    return {
        "area_score": area,
        "conn_score": conn,
        "intrinsic": AREA_COEF * area + CONN_COEF * conn,
        "color_mean": color_mean,
    }


def _color_score(ref_mean, tar_mean):
    distance_sq = float(np.sum((ref_mean - tar_mean) ** 2))
    return float(np.exp(-distance_sq / (2.0 * COLOR_SIGMA ** 2)))


def _quality(ref, target):
    return ref["intrinsic"] + COLOR_COEF * _color_score(ref["color_mean"], target["color_mean"])


def _pair(ref, target):
    return {
        "ref_image_path": ref["image_path"],
        "tar_image_path": target["image_path"],
        "ref_mask_path": ref["mask_path"],
        "tar_mask_path": target["mask_path"],
        "base_name": target["base_name"],
        "sub_dataset": target["dataset"],
        "defect_category": target["raw_key"],
        "reference_base_name": ref["base_name"],
        "reference_defect_category": ref["raw_key"],
        "is_self_reference": ref["image_path"] == target["image_path"],
        "distribution": "fill" if ref["image_path"] == target["image_path"] else (
            "intra" if ref["object_name"] == target["object_name"] else "cross"
        ),
    }


def _assign(records, rng, different_object, target_root=None, used_refs=None):
    pairs = []
    colors = np.stack([record["color_mean"] for record in records])
    intrinsic = np.array([record["intrinsic"] for record in records], dtype=np.float64)
    unused = set(range(len(records)))
    order = [
        index for index, record in enumerate(records)
        if target_root is None or record["root"] == target_root
    ]
    rng.shuffle(order)
    for target_index in order:
        target = records[target_index]
        candidates = []
        for index in unused:
            if index == target_index:
                continue
            ref = records[index]
            same_object = (ref["dataset"], ref["object_name"]) == (target["dataset"], target["object_name"])
            if different_object and same_object:
                continue
            if used_refs is not None and ref["image_path"] in used_refs:
                continue
            candidates.append(index)
        if not candidates:
            continue
        cand = np.asarray(candidates)
        diff = colors[cand] - colors[target_index]
        quality = intrinsic[cand] + COLOR_COEF * np.exp(-np.sum(diff * diff, axis=1) / (2.0 * COLOR_SIGMA ** 2))
        top_count = min(3, len(cand))
        top = np.argpartition(-quality, top_count - 1)[:top_count]
        chosen = int(cand[int(rng.choice(top))])
        unused.remove(chosen)
        if used_refs is not None:
            used_refs.add(records[chosen]["image_path"])
        pairs.append(_pair(records[chosen], target))
    return pairs


def _scan(dataset_root, mask_dir_name, mapping):
    records = []
    root = Path(dataset_root)
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or is_excluded(sub.name):
            continue
        train_dir = sub / "train"
        ng_dir = train_dir / "NG"
        mask_dir = train_dir / mask_dir_name
        if not mask_dir.exists():
            mask_dir = train_dir / "pesudo_mask"
        if not mask_dir.exists():
            mask_dir = train_dir / "refined_mask"
        if not ng_dir.exists() or not mask_dir.exists():
            continue
        image_paths = []
        for pattern in IMAGE_PATTERNS:
            image_paths.extend(ng_dir.glob(pattern))
        image_paths = sorted(set(path.resolve() for path in image_paths))
        for image_path in image_paths:
            base_name = image_path.stem
            object_name, defect_name = _parse_object_defect(base_name)
            mask_path = _mask_path_for(mask_dir, base_name)
            if mask_path is None:
                continue
            stats = _stats(image_path, mask_path)
            if stats is None:
                continue
            mapped = mapping.get(sub.name, {}).get(defect_name)
            records.append({
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "base_name": base_name,
                "root": str(root),
                "dataset": sub.name,
                "object_name": object_name,
                "defect_name": defect_name,
                "raw_key": f"{object_name}-{defect_name}" if object_name else base_name,
                "mapped_defect": mapped,
                **stats,
            })
    return records


_SCAN_CACHE = {}
_CROSS_REFS = set()


def _cached_scan(dataset_root, mask_dir_name, mapping):
    key = (str(Path(dataset_root)), mask_dir_name)
    if key not in _SCAN_CACHE:
        _SCAN_CACHE[key] = _scan(key[0], mask_dir_name, mapping)
    return _SCAN_CACHE[key]


def collect_diversity_samples(
    dataset_root,
    mask_dir_name="refined_mask",
    include_cross=True,
    cross_roots=None,
    reset_cross_refs=False,
):
    """Return the concatenated paper distributions. Pairing uses a fixed seed so every rank matches.

    cross_roots is a list of (root, mask_dir_name) used only for multi-object references.
    Targets always come from dataset_root. reset_cross_refs should be true for the first root
    in a process so a reference image is used once across roots.
    """
    if reset_cross_refs:
        _CROSS_REFS.clear()
    mapping = _load_mapping()
    local_root = str(Path(dataset_root))
    records = _cached_scan(local_root, mask_dir_name, mapping)
    rng = random.Random(0)
    fill = [_pair(record, record) for record in records]
    intra = []
    cross = []
    if include_cross:
        by_object_defect = defaultdict(list)
        for record in records:
            if not record["object_name"]:
                continue
            by_object_defect[(record["dataset"], record["object_name"], record["defect_name"])].append(record)
        for group in by_object_defect.values():
            if len(group) >= 2:
                intra.extend(_assign(group, rng, different_object=False))

        pooled = list(records)
        for extra_root, extra_mask in cross_roots or []:
            extra_key = str(Path(extra_root))
            if extra_key == local_root:
                continue
            pooled.extend(_cached_scan(extra_key, extra_mask, mapping))
        by_mapped = defaultdict(list)
        for record in pooled:
            if record["object_name"] and record["mapped_defect"] and record["mapped_defect"] != "good":
                by_mapped[record["mapped_defect"]].append(record)
        for group in by_mapped.values():
            local_targets = [record for record in group if record["root"] == local_root]
            if len(local_targets) == 0 or len(group) < 2:
                continue
            cross.extend(_assign(
                group, rng, different_object=True, target_root=local_root, used_refs=_CROSS_REFS,
            ))
    print(
        f"Diversity-SFT samples: fill={len(fill)} intra={len(intra)} cross={len(cross)} "
        f"from {len(records)} images"
    )
    return fill + intra + cross
