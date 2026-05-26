from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF


def _list_image_files(directory: Path, exts: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for ext in exts:
        files.extend(directory.glob(f"*{ext}"))
    return sorted(files)


def _try_mask_candidates(mask_dir: Path, stem: str, exts: Sequence[str]) -> Path | None:
    for ext in exts:
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            return p
    for ext in exts:
        p = mask_dir / f"{stem}_hair{ext}"
        if p.exists():
            return p
    return None


@dataclass(frozen=True)
class AugmentConfig:
    hflip_p: float = 0.5
    brightness: float = 0.1
    contrast: float = 0.1
    saturation: float = 0.05
    hue: float = 0.02


class HairOnlyDataset(Dataset):
    """
    Returns:
      image: FloatTensor (3,H,W) normalized
      label: LongTensor (H,W) with {0=bg,1=hair}
      stem: filename stem
    """
    def __init__(
        self,
        root: str | os.PathLike,
        split: str,  # "train" or "val"
        image_dir: str = "images",
        hair_dir: str = "mask_hair",
        exts: Sequence[str] = (".png", ".jpg", ".jpeg"),
        strict: bool = True,
        augment: bool = False,
        aug_cfg: AugmentConfig | None = None,
    ):
        self.root = Path(root)
        self.images_dir = self.root / split / image_dir
        self.hair_dir = self.root / split / hair_dir
        self.exts = tuple(exts)
        self.strict = strict
        self.augment = augment
        self.aug_cfg = aug_cfg or AugmentConfig()

        image_files = _list_image_files(self.images_dir, self.exts)
        samples = []
        missing = []

        for img_path in image_files:
            stem = img_path.stem
            hair_path = _try_mask_candidates(self.hair_dir, stem, self.exts)
            if hair_path is None:
                missing.append(stem)
                continue
            samples.append((img_path, hair_path))

        if strict and missing:
            raise FileNotFoundError(f"Missing hair mask for: {missing[:50]} ... total={len(missing)}")

        self.samples = samples

        self._jitter = ColorJitter(
            brightness=self.aug_cfg.brightness,
            contrast=self.aug_cfg.contrast,
            saturation=self.aug_cfg.saturation,
            hue=self.aug_cfg.hue,
        )

        # imagenet normalization
        self._mean = (0.485, 0.456, 0.406)
        self._std = (0.229, 0.224, 0.225)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, hair_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        hair = Image.open(hair_path).convert("L")

        if self.augment:
            if torch.rand(()) < float(self.aug_cfg.hflip_p):
                image = TF.hflip(image)
                hair = TF.hflip(hair)
            image = self._jitter(image)

        image_t = TF.to_tensor(image)
        image_t = TF.normalize(image_t, mean=self._mean, std=self._std)

        hair_t = (TF.to_tensor(hair)[0] > 0.5).long()  # (H,W) {0,1}

        return {"image": image_t, "label": hair_t, "stem": img_path.stem}
