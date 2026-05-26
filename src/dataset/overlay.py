"""Overlay a binary hair mask on top of an image in red.

Usage:
  python src/dataset/overlay.py --image path/to/30107.png --mask path/to/30107_hair.png --out path/to/30107_overlay.png

- The mask is treated as binary: any pixel value > 0 is considered foreground.
- Output is an RGB PNG (same size as the input image).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def _load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _load_mask(path: Path, size_hw: tuple[int, int]) -> np.ndarray:
    """Load mask as a boolean array with shape (H,W)."""
    mask_img = Image.open(path)

    # Convert to L (8-bit) so we can threshold robustly regardless of input mode.
    mask_l = mask_img.convert("L")

    # Ensure same spatial size as the image.
    h, w = size_hw
    if mask_l.size != (w, h):
        mask_l = mask_l.resize((w, h), resample=Image.NEAREST)

    mask = np.asarray(mask_l, dtype=np.uint8)
    return mask > 0


def overlay_red(image_rgb_u8: np.ndarray, mask_hw: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Return image with masked pixels overlaid in red."""
    if image_rgb_u8.ndim != 3 or image_rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got shape={image_rgb_u8.shape}")
    if mask_hw.ndim != 2:
        raise ValueError(f"Expected mask (H,W), got shape={mask_hw.shape}")

    h, w, _ = image_rgb_u8.shape
    if mask_hw.shape != (h, w):
        raise ValueError(f"Mask shape {mask_hw.shape} does not match image shape {(h, w)}")

    out = image_rgb_u8.astype(np.float32)
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)

    # Blend only where mask is true.
    idx = mask_hw
    out[idx] = (1.0 - alpha) * out[idx] + alpha * red

    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Overlay mask on image in red")
    parser.add_argument("--image", required=True, help="input image path")
    parser.add_argument("--mask", required=True, help="input mask path (binary/gray/RGB supported)")
    parser.add_argument("--out", required=True, help="output image path")
    args = parser.parse_args()

    image_path = Path(args.image)
    mask_path = Path(args.mask)
    out_path = Path(args.out)

    if not image_path.exists():
        raise FileNotFoundError(f"--image not found: {image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"--mask not found: {mask_path}")

    img = _load_rgb(image_path)
    h, w, _ = img.shape
    mask = _load_mask(mask_path, (h, w))

    out = overlay_red(img, mask, alpha=0.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGB").save(out_path)


if __name__ == "__main__":
    main()
