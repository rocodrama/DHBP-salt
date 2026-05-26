from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
from PIL import Image


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
# Standard ImageNet per-channel mean/std (RGB, range 0..1).
# Used by torchvision pretrained models and common segmentation backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def list_images_recursive(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return sorted(files)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def pil_open_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_square(pil_rgb: Image.Image, size: int) -> Image.Image:
    if pil_rgb.size == (size, size):
        return pil_rgb
    return pil_rgb.resize((size, size), resample=Image.BILINEAR)


def to_numpy_chw_norm(pil_rgb: Image.Image) -> np.ndarray:
    arr = np.asarray(pil_rgb).astype(np.float32) / 255.0  # HWC RGB 0..1
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    arr = (arr - mean) / std
    return arr


def softmax_c(x: np.ndarray, axis: int = 0) -> np.ndarray:
    # stable softmax
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def save_mask_u8(mask01: np.ndarray, out_path: Path) -> None:
    """mask01: 2D uint8/bool {0,1} or float {0,1}"""
    ensure_parent(out_path)
    m = np.asarray(mask01)
    if m.dtype != np.uint8:
        m = (m > 0.5).astype(np.uint8)
    Image.fromarray(m * 255).save(out_path)


def save_pil_png(pil_img: Image.Image, out_path: Path) -> None:
    ensure_parent(out_path)
    pil_img.save(out_path)


def overlay_rgb(rgb_uint8: np.ndarray, mask01: np.ndarray, *, alpha: float = 0.45, color_rgb=(0, 255, 0)) -> np.ndarray:
    base = np.asarray(rgb_uint8, dtype=np.uint8)
    out = base.copy()
    m = np.asarray(mask01).astype(bool)
    if m.any():
        color = np.array(color_rgb, dtype=np.float32)
        out[m] = (out[m].astype(np.float32) * (1.0 - float(alpha)) + color * float(alpha)).astype(np.uint8)
    return out


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    if not state_dict:
        return state_dict
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[len("module.") :]: v for k, v in state_dict.items()}


def _infer_num_classes_from_state(state_dict: Dict[str, Any], default: int = 2) -> int:
    # segmentation_models_pytorch usually has segmentation_head.0.weight with shape (C, ...)
    candidates: Iterable[str] = [
        "segmentation_head.0.weight",
        "segmentation_head.weight",
        "segmentation_head.1.weight",
    ]
    for k in candidates:
        w = state_dict.get(k)
        if hasattr(w, "shape") and len(w.shape) >= 1:
            return int(w.shape[0])

    # fallback: find any "segmentation_head" weight
    for k, v in state_dict.items():
        if "segmentation_head" in k and k.endswith("weight") and hasattr(v, "shape") and len(v.shape) >= 1:
            return int(v.shape[0])

    return int(default)


def build_smp_model(
    *,
    arch: str,
    encoder: str,
    num_classes: int,
    encoder_weights: str | None = None,
):
    import segmentation_models_pytorch as smp

    a = str(arch).lower()
    if a == "deeplabv3plus":
        return smp.DeepLabV3Plus(
            encoder_name=str(encoder),
            encoder_weights=encoder_weights,
            classes=int(num_classes),
            activation=None,
        )
    if a == "unet":
        return smp.Unet(
            encoder_name=str(encoder),
            encoder_weights=encoder_weights,
            classes=int(num_classes),
            activation=None,
        )
    if a in {"unetplusplus", "unet++"}:
        return smp.UnetPlusPlus(
            encoder_name=str(encoder),
            encoder_weights=encoder_weights,
            classes=int(num_classes),
            activation=None,
        )
    raise ValueError(f"Unknown arch: {arch}")


def load_ckpt_any(ckpt_path: Path) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (state_dict, cfg_dict). cfg_dict may be empty."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict):
        cfg = ckpt.get("cfg") if isinstance(ckpt.get("cfg"), dict) else {}
        if "model_state" in ckpt and isinstance(ckpt["model_state"], dict):
            state = ckpt["model_state"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        elif all(isinstance(k, str) for k in ckpt.keys()):
            # might already be a raw state_dict
            state = ckpt  # type: ignore[assignment]
        else:
            raise KeyError("Unsupported checkpoint dict format")
        state = _strip_module_prefix(state)
        return state, (cfg or {})

    raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")


def model_params_from_cfg_or_state(cfg: Dict[str, Any], state_dict: Dict[str, Any]) -> Tuple[str, str, int]:
    # defaults
    arch = "deeplabv3plus"
    encoder = "resnet50"
    num_classes = _infer_num_classes_from_state(state_dict, default=2)

    # cfg from train.py is OmegaConf.to_container(cfg, resolve=True)
    if isinstance(cfg, dict):
        model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
        if isinstance(model_cfg, dict):
            arch = str(model_cfg.get("arch", arch))
            encoder = str(model_cfg.get("encoder", encoder))
            if "num_classes" in model_cfg:
                try:
                    num_classes = int(model_cfg.get("num_classes"))
                except Exception:
                    pass

    return arch, encoder, int(num_classes)


def sanitize_relpath(rel: Path) -> Path:
    # prevent path traversal if someone passes weird input
    s = str(rel).replace("\\", "/")
    s = re.sub(r"^(/|\\)+", "", s)
    s = s.replace("..", "__")
    return Path(s)
