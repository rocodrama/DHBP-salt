from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# Postprocess deps
import cv2
from scipy.ndimage import binary_fill_holes

try:
    from .hairseg_utils import (
        pil_open_rgb,
        resize_square,
        to_numpy_chw_norm,
        save_mask_u8,
        save_pil_png,
        softmax_c,
        overlay_rgb,
    )
except Exception:
    from hairseg_utils import (  # type: ignore
        pil_open_rgb,
        resize_square,
        to_numpy_chw_norm,
        save_mask_u8,
        save_pil_png,
        softmax_c,
        overlay_rgb,
    )

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _save_full_roi(out_path: Path, size: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size), 255, dtype=np.uint8), mode="L").save(out_path)


def _save_scalp_overlay(
    rgb_u8: np.ndarray,
    scalp_bool: np.ndarray,
    out_path: Path,
    *,
    roi_color_rgb: tuple[int, int, int] = (0, 80, 255),
    scalp_color_rgb: tuple[int, int, int] = (0, 255, 0),
    roi_alpha: float = 0.35,
    scalp_alpha: float = 0.45,
) -> None:
    base = rgb_u8.astype(np.float32)
    out = base.copy()

    # ROI is full image here
    roi_color = np.array(roi_color_rgb, dtype=np.float32)
    out = out * (1.0 - float(roi_alpha)) + roi_color[None, None, :] * float(roi_alpha)

    if scalp_bool.any():
        scalp_color = np.array(scalp_color_rgb, dtype=np.float32)
        out[scalp_bool] = out[scalp_bool] * (1.0 - float(scalp_alpha)) + scalp_color[None, :] * float(scalp_alpha)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(out_path)


def _hair_mask01_from_onnx_output(
    out: np.ndarray,
    *,
    use_threshold: bool,
    th_hair: float,
    th_skin: float,
    matte_threshold: float = 0.5,
) -> np.ndarray:
    if out.ndim != 4:
        raise RuntimeError(f"Unexpected ONNX output shape: {out.shape}")
    n, c, h, w = out.shape
    if n != 1:
        raise RuntimeError(f"Unexpected batch dim: {out.shape}")

    if c == 1:
        matte = out[0, 0]
        return (matte > float(matte_threshold)).astype(np.uint8)

    if bool(use_threshold) and c >= 3:
        prob = softmax_c(out[0], axis=0)  # C,H,W
        p_hair = prob[1]
        p_skin = prob[2]
        return ((p_hair > float(th_hair)) & (p_skin < float(th_skin))).astype(np.uint8)

    pred = np.argmax(out[0], axis=0)  # H,W
    return (pred == 1).astype(np.uint8)


def _ensure_odd_positive(k: int) -> int:
    k = int(k)
    if k < 1:
        k = 1
    if k % 2 == 0:
        k += 1
    return k


def _postprocess_hair_mask(
    rgb_u8: np.ndarray,
    hair01: np.ndarray,
    *,
    close_k: int,
    close_it: int,
    min_hole_area: int,
    z_th: float,
    near_r: int,
    inner_r: int,
    grad_th: float,
) -> np.ndarray:
    """
    Postprocess pipeline:
    1) closing으로 헤어 외곽 경계 복원(끊김 방지)
    2) binary_fill_holes로 내부 hole 추출
    3) hole의 RGB 색 분포(robust median+MAD)로 scalp-like 색을 찾고,
       hole 주변(near_r) & hair envelope 내부에서만 hair에서 제거
    """
    h, w, _ = rgb_u8.shape
    if hair01.ndim != 2:
        raise ValueError("hair01 must be HxW")

    hair_bool = hair01.astype(bool)

    # 1) Close boundary (helps find stable envelope for hole detection)
    k = _ensure_odd_positive(close_k)
    it = max(1, int(close_it))
    m = (hair_bool.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m_closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=it)
    hair_c = (m_closed > 0)

    # Inner region: preserve edge detail by only removing in eroded core
    inner_r = max(0, int(inner_r))
    if inner_r > 0:
        k_in = _ensure_odd_positive(inner_r * 2 + 1)
        ker_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_in, k_in))
        hair_inner = cv2.erode((hair_c.astype(np.uint8) * 255), ker_in, iterations=1) > 0
    else:
        hair_inner = hair_c

    # 2) Holes (need closed boundary)
    hair_f = binary_fill_holes(hair_c)  # filled/envelope
    holes = hair_f & (~hair_c)

    if int(holes.sum()) < int(min_hole_area):
        return hair_c.astype(np.uint8)

    # 3) Sample hole color in RGB (robust)
    rgb = rgb_u8.astype(np.float32)
    s = rgb[holes]
    if s.shape[0] < 10:
        return hair_c.astype(np.uint8)

    mu = np.median(s, axis=0)  # (3,)
    mad = np.median(np.abs(s - mu), axis=0) + 1e-6
    denom = 1.4826 * mad  # robust scale
    z = np.abs(rgb - mu[None, None, :]) / denom[None, None, :]

    scalp_like = (z[:, :, 0] < float(z_th)) & (z[:, :, 1] < float(z_th)) & (z[:, :, 2] < float(z_th))

    # 4) Limit to near holes (spatial constraint)
    near_r = max(1, int(near_r))
    k2 = _ensure_odd_positive(near_r * 2 + 1)
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
    holes_u8 = (holes.astype(np.uint8) * 255)
    near = cv2.dilate(holes_u8, kernel2, iterations=1) > 0

    # Texture gate: don't remove on strong edges (hair strands / boundaries)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    texture_ok = grad < float(grad_th)

    # 5) Remove only in inner hair region (preserve detail), and avoid strong edges
    remove = scalp_like & near & hair_f & hair_inner & texture_ok

    refined = hair_c & (~remove)
    return refined.astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="Folder inference using ONNXRuntime (app-style outputs)")
    ap.add_argument("--input", required=True, help="input folder (non-recursive)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--ckpt", required=True, help="onnx model path (.onnx)")
    ap.add_argument("--size", type=int, default=512, help="resize to size x size (default: 512)")
    ap.add_argument("--overlay_alpha", type=float, default=0.6, help="overlay alpha (default: 0.6)")

    ap.add_argument("--use_threshold", action="store_true", help="if set, use prob thresholds (3-class only)")
    ap.add_argument("--th_hair", type=float, default=0.45, help="hair prob threshold")
    ap.add_argument("--th_skin", type=float, default=0.30, help="skin prob upper threshold")
    ap.add_argument("--matte_threshold", type=float, default=0.5, help="matte threshold when output C=1")

    # Postprocess controls
    ap.add_argument("--disable_postprocess", action="store_true", help="disable postprocess (use raw mask for all)")
    ap.add_argument("--pp_close_k", type=int, default=2, help="postprocess: closing kernel size (odd, default: 5)")
    ap.add_argument("--pp_close_it", type=int, default=1, help="postprocess: closing iterations (default: 1)")
    ap.add_argument("--pp_min_hole_area", type=int, default=5, help="postprocess: min hole area to activate (default: 20 px)")
    ap.add_argument("--pp_z_th", type=float, default=2.0, help="postprocess: robust z-threshold in RGB (default: 3.0)")
    ap.add_argument("--pp_near_r", type=int, default=25, help="postprocess: near-hole radius (default: 25 px)")
    ap.add_argument("--pp_inner_r", type=int, default=2, help="postprocess: remove only in eroded inner hair region (default: 2)")
    ap.add_argument("--pp_grad_th", type=float, default=35.0, help="postprocess: do not remove when gradient >= this (default: 35.0)")

    args = ap.parse_args()

    in_dir = Path(args.input)
    out_root = Path(args.out)
    onnx_path = Path(args.ckpt)

    if not in_dir.is_dir():
        raise SystemExit(f"--input is not a folder: {in_dir}")
    if not onnx_path.is_file():
        raise SystemExit(f"--ckpt not found: {onnx_path}")

    available = set(ort.get_available_providers())
    preferred = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "TensorrtExecutionProvider",
        "ROCMExecutionProvider",
        "AzureExecutionProvider",
        "CPUExecutionProvider",
    ]
    providers = [p for p in preferred if p in available]
    if not providers:
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = sess.get_inputs()[0].name

    images = [p for p in sorted(in_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    print(f"Found {len(images)} images under {in_dir}")
    if not images:
        return

    for i, in_path in enumerate(images, 1):
        stem = in_path.stem

        out_img = out_root / "image" / f"{stem}.png"
        out_roi = out_root / "roi" / f"{stem}.png"
        out_mask = out_root / "mask" / f"{stem}.png"

        # NEW: postprocessed mask folder
        out_post_mask = out_root / "post_mask" / f"{stem}.png"

        # NOTE: overlay/scalp/scalp_overlay are now generated from postprocessed mask
        out_overlay = out_root / "overlay" / f"{stem}.png"
        out_scalp = out_root / "scalp" / f"{stem}.png"
        out_scalp_overlay = out_root / "scalp_overlay" / f"{stem}.png"

        try:
            im = pil_open_rgb(in_path)
        except Exception as e:
            print(f"[SKIP] open fail: {in_path} ({e})")
            continue

        im = resize_square(im, int(args.size))
        rgb_u8 = np.asarray(im, dtype=np.uint8)
        x = to_numpy_chw_norm(im)[None, ...].astype(np.float32)  # 1,3,H,W

        (out,) = sess.run(None, {input_name: x})
        hair01 = _hair_mask01_from_onnx_output(
            out,
            use_threshold=bool(args.use_threshold),
            th_hair=float(args.th_hair),
            th_skin=float(args.th_skin),
            matte_threshold=float(args.matte_threshold),
        )

        # Postprocess (default ON)
        if bool(args.disable_postprocess):
            post_hair01 = hair01
        else:
            post_hair01 = _postprocess_hair_mask(
                rgb_u8,
                hair01,
                close_k=int(args.pp_close_k),
                close_it=int(args.pp_close_it),
                min_hole_area=int(args.pp_min_hole_area),
                z_th=float(args.pp_z_th),
                near_r=int(args.pp_near_r),
                inner_r=int(args.pp_inner_r),
                grad_th=float(args.pp_grad_th),
            )

        # Save base outputs
        save_pil_png(im, out_img)
        _save_full_roi(out_roi, int(args.size))
        save_mask_u8(hair01, out_mask)

        # Save postprocessed mask
        out_post_mask.parent.mkdir(parents=True, exist_ok=True)
        save_mask_u8(post_hair01, out_post_mask)

        # overlay/scalp/scalp_overlay are generated from postprocessed mask
        ovr = overlay_rgb(rgb_u8, post_hair01, alpha=float(args.overlay_alpha), color_rgb=(0, 255, 0))
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ovr, mode="RGB").save(out_overlay)

        scalp_bool = ~post_hair01.astype(bool)
        out_scalp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((scalp_bool.astype(np.uint8) * 255), mode="L").save(out_scalp)
        _save_scalp_overlay(rgb_u8, scalp_bool, out_scalp_overlay)

        if i == 1 or i % 50 == 0 or i == len(images):
            print(f"Progress: {i}/{len(images)}")

    print("Done.")
    print(f"Saved outputs -> {out_root}")
    print("Postprocessed masks saved ->", (out_root / "post_mask"))


if __name__ == "__main__":
    main()
