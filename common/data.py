from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


CLASS_NAMES = ("tree", "shrub", "grass", "background")
LEGACY_RAW_TO_CLASS = {0: 0, 85: 1, 170: 2, 255: 3}
STANDARD_RAW_TO_CLASS = {1: 0, 2: 1, 3: 2, 0: 3}
RAW_TO_CLASS = LEGACY_RAW_TO_CLASS
CLASS_TO_RAW = np.asarray([1, 2, 3, 0], dtype=np.uint8)
CLASS_COLORS = np.asarray(
    [[0, 255, 0], [255, 0, 0], [255, 255, 0], [0, 0, 0]], dtype=np.uint8
)
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"影像目录不存在: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def pair_images_and_masks(image_dir: str | Path, mask_dir: str | Path) -> list[tuple[Path, Path]]:
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    images = list_images(image_dir)
    masks = list_images(mask_dir)
    mask_by_key = {p.relative_to(mask_dir).with_suffix("").as_posix(): p for p in masks}
    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for image in images:
        key = image.relative_to(image_dir).with_suffix("").as_posix()
        mask = mask_by_key.get(key)
        if mask is None:
            missing.append(key)
        else:
            pairs.append((image, mask))
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"有 {len(missing)} 张影像缺少同名标签，例如: {preview}")
    if len(pairs) != len(masks):
        paired_keys = {p[1].relative_to(mask_dir).with_suffix("").as_posix() for p in pairs}
        extras = [k for k in mask_by_key if k not in paired_keys]
        raise ValueError(f"有 {len(extras)} 张标签缺少同名影像，例如: {', '.join(extras[:5])}")
    if not pairs:
        raise ValueError(f"没有在 {image_dir} 和 {mask_dir} 中找到影像/标签对")
    return pairs


def scene_group(stem: str) -> str:
    parts = stem.split("_")
    return "_".join(parts[:-2]) if len(parts) >= 3 else stem


def split_pairs_by_scene(
    pairs: Sequence[tuple[Path, Path]], val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42
) -> dict[str, list[tuple[Path, Path]]]:
    if not 0 <= val_ratio < 1 or not 0 <= test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio 与 test_ratio 必须非负且两者之和小于 1")
    grouped: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for pair in pairs:
        grouped[scene_group(pair[0].stem)].append(pair)
    groups = list(grouped)
    random.Random(seed).shuffle(groups)
    n = len(groups)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:
        n_test = max(1, n_test) if test_ratio > 0 else 0
        n_val = max(1, n_val) if val_ratio > 0 else 0
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test : n_test + n_val])
    result = {"train": [], "val": [], "test": []}
    for group, values in grouped.items():
        split = "test" if group in test_groups else "val" if group in val_groups else "train"
        result[split].extend(values)
    return result


def save_splits(splits: dict[str, Sequence[tuple[Path, Path]]], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, pairs in splits.items():
        text = "\n".join(pair[0].stem for pair in pairs)
        (output_dir / f"{split}.txt").write_text(text + ("\n" if text else ""), encoding="utf-8")


def load_split_pairs(
    image_dir: str | Path, mask_dir: str | Path, split_file: str | Path
) -> list[tuple[Path, Path]]:
    wanted = {line.strip() for line in Path(split_file).read_text(encoding="utf-8").splitlines() if line.strip()}
    pairs = pair_images_and_masks(image_dir, mask_dir)
    selected = [pair for pair in pairs if pair[0].stem in wanted]
    missing = wanted - {pair[0].stem for pair in selected}
    if missing:
        raise ValueError(f"划分文件中有 {len(missing)} 个名称未找到: {', '.join(sorted(missing)[:5])}")
    return selected


def detect_label_mapping(mask_paths: Iterable[Path], max_files: int = 128) -> dict[int, int]:
    values: set[int] = set()
    for index, path in enumerate(mask_paths):
        if index >= max_files:
            break
        with Image.open(path) as im:
            values.update(int(v) for v in np.unique(np.asarray(im.convert("L"))))
        if values & {85, 170, 255}:
            return LEGACY_RAW_TO_CLASS
        if values & {1, 2, 3}:
            return STANDARD_RAW_TO_CLASS
    if values <= {0}:
        raise ValueError("标签样本只有像素值 0，无法判断标签编码，请检查数据集")
    raise ValueError(f"无法识别标签编码，检测到像素值: {sorted(values)}")


def map_mask(mask: np.ndarray, raw_to_class: dict[int, int] = RAW_TO_CLASS) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask[..., 0]
    result = np.full(mask.shape, 255, dtype=np.uint8)
    for raw, cls in raw_to_class.items():
        result[mask == raw] = cls
    unknown = np.unique(mask[result == 255])
    if unknown.size:
        raise ValueError(f"标签中存在未配置的像素值: {unknown.tolist()}")
    return result


def class_mask_to_raw(mask: np.ndarray) -> np.ndarray:
    if mask.min() < 0 or mask.max() >= len(CLASS_TO_RAW):
        raise ValueError("类别标签必须位于 0..3")
    return CLASS_TO_RAW[mask]


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    if mask.min() < 0 or mask.max() >= len(CLASS_COLORS):
        raise ValueError("类别标签必须位于 0..3")
    return CLASS_COLORS[mask]


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def _joint_augment(image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
    if random.random() < 0.5:
        image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    k = random.randrange(4)
    if k:
        angle = 90 * k
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
        mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
    image = ImageEnhance.Color(image).enhance(random.uniform(0.9, 1.1))
    return image, mask


class SegmentationDataset(Dataset):

    def __init__(self, pairs: Sequence[tuple[Path, Path]], size: int = 256, augment: bool = False):
        self.pairs = list(pairs)
        self.size = size
        self.augment = augment
        self.raw_to_class = detect_label_mapping(pair[1] for pair in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as im:
            mask = im.convert("L")
        if image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        if mask.size != (self.size, self.size):
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.augment:
            image, mask = _joint_augment(image, mask)
        target = torch.from_numpy(map_mask(np.asarray(mask), self.raw_to_class).astype(np.int64, copy=False).copy())
        return image_to_tensor(image), target, image_path.name


class ImageDataset(Dataset):

    def __init__(self, paths: Sequence[Path], size: int = 256, augment: bool = False):
        self.paths = list(paths)
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        with Image.open(path) as im:
            image = im.convert("RGB")
        if image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        if self.augment:
            dummy = Image.new("L", image.size)
            image, _ = _joint_augment(image, dummy)
        return image_to_tensor(image), path.name


def count_raw_labels(mask_paths: Iterable[Path]) -> Counter:
    counts: Counter = Counter()
    for path in mask_paths:
        with Image.open(path) as im:
            values, nums = np.unique(np.asarray(im.convert("L")), return_counts=True)
        counts.update({int(v): int(n) for v, n in zip(values, nums)})
    return counts


def compute_class_weights(pairs: Sequence[tuple[Path, Path]], max_weight: float = 10.0) -> torch.Tensor:
    raw_counts = count_raw_labels(pair[1] for pair in pairs)
    mapping = detect_label_mapping(pair[1] for pair in pairs)
    counts = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    for raw, cls in mapping.items():
        counts[cls] += raw_counts.get(raw, 0)
    present = counts > 0
    median = np.median(counts[present])
    weights = np.ones_like(counts)
    weights[present] = median / counts[present]
    weights = np.clip(weights, 0.1, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def write_dataset_report(pairs: Sequence[tuple[Path, Path]], output_path: str | Path) -> dict:
    raw_counts = count_raw_labels(pair[1] for pair in pairs)
    mapping = detect_label_mapping(pair[1] for pair in pairs)
    total = sum(raw_counts.values())
    report = {
        "num_pairs": len(pairs),
        "raw_label_counts": {str(k): v for k, v in sorted(raw_counts.items())},
        "raw_label_percent": {str(k): round(v * 100.0 / total, 6) for k, v in sorted(raw_counts.items())},
        "mapping": {str(k): CLASS_NAMES[v] for k, v in mapping.items()},
    }
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
