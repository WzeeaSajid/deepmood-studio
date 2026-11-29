"""Deterministic train/validation split and unpaired reference-image sampling."""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder: str | Path) -> list[Path]:
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {p}")
    return sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in EXTS)


def split_images(paths: list[Path], fraction: float = 0.20, seed: int = 42) -> tuple[list[Path], list[Path]]:
    if len(paths) < 10:
        raise ValueError("At least 10 different images are needed for a train/validation split.")
    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    n = max(2, round(len(paths) * fraction))
    return shuffled[n:], shuffled[:n]


def open_image(path: Path, size: int, augment: bool, rng: random.Random) -> torch.Tensor:
    with Image.open(path) as img:
        im = ImageOps.exif_transpose(img).convert("RGB")
    # Square center crop rather than stretch pixels; slight random crop shift for train.
    w, h = im.size
    crop = min(w, h)
    if augment:
        scale = rng.uniform(0.78, 1.0)
        crop = max(8, int(crop * scale))
        left = rng.randrange(max(1, w - crop + 1))
        top = rng.randrange(max(1, h - crop + 1))
    else:
        left, top = (w - crop) // 2, (h - crop) // 2
    im = im.crop((left, top, left + crop, top + crop)).resize((size, size), Image.Resampling.BILINEAR)
    if augment and rng.random() < 0.5:
        im = ImageOps.mirror(im)
    arr = np.asarray(im, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def mood_augment(ref: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Produce a broader range of reference climates/tones without labels."""
    # Predicting from the displayed reference is still the actual training task.
    brightness = rng.uniform(0.55, 1.4)
    contrast = rng.uniform(0.65, 1.5)
    gains = torch.tensor([rng.uniform(0.55, 1.45) for _ in range(3)], dtype=ref.dtype).view(3,1,1)
    image = ((ref - 0.5) * contrast + 0.5) * brightness * gains
    return image.clamp(0, 1)


class PairDataset(Dataset):
    def __init__(self, paths: list[Path], size: int = 96, training: bool = True, seed: int = 42, repeats: int = 1):
        if len(paths) < 2:
            raise ValueError("A dataset split needs at least 2 images.")
        self.paths, self.size, self.training, self.seed, self.repeats = paths, size, training, seed, repeats
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.paths) * self.repeats

    def __getitem__(self, index: int):
        # Every validation batch is deterministic, training changes every epoch.
        rng = random.Random(self.seed * 1543 + (self.epoch if self.training else 0) * 10991 + index * 97)
        c_idx = index % len(self.paths)
        r_idx = (c_idx + 1 + rng.randrange(len(self.paths) - 1)) % len(self.paths)
        content = open_image(self.paths[c_idx], self.size, self.training, rng)
        reference = open_image(self.paths[r_idx], self.size, self.training, rng)
        if self.training:
            reference = mood_augment(reference, rng)
        return content, reference


def split_images_stratified(paths: list[Path], fraction: float = 0.20, seed: int = 42) -> tuple[list[Path],list[Path]]:
    """Split within each parent/source collection; never split crops of one saved file.

    This handles source-group proportions, NOT identity-level clustering (LFW lacks identities).
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for path in paths:
        groups[path.parent.name].append(path)
    if len(paths) < 10:
        raise ValueError("At least 10 distinct image assets are required")
    tr, va = [], []
    for group_name, items in sorted(groups.items()):
        if len(items) < 3:
            raise ValueError(f"Source group {group_name} requires at least 3 images")
        shuffled = sorted(items)
        random.Random(seed + sum(ord(c) for c in group_name)).shuffle(shuffled)
        n = max(1, round(len(shuffled) * fraction))
        tr.extend(shuffled[n:])
        va.extend(shuffled[:n])
    return sorted(tr), sorted(va)
