import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RUNNER_VERSION = "2026-02-20-run_model-v6-mode-threshold-disable-postprocess"


def _softmax_chw(logits_chw: np.ndarray) -> np.ndarray:
    """Stable softmax over channel axis for (C,H,W) float array."""
    x = logits_chw.astype(np.float32)
    x_max = np.max(x, axis=0, keepdims=True)
    e = np.exp(x - x_max)
    return e / (np.sum(e, axis=0, keepdims=True) + 1e-12)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    a = 0.055
    return np.where(c <= 0.04045, c / 12.92, ((c + a) / (1.0 + a)) ** 2.4)


def _rgb_u8_to_lab(pix_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB pixels to CIE Lab (D65), output float32.

    pix_u8: (...,3) uint8
    returns: (...,3) float32 in Lab
    """
    rgb = pix_u8.astype(np.float32) / 255.0
    rgb_lin = _srgb_to_linear(rgb)

    # sRGB D65 -> XYZ (0..1)
    # Matrix from IEC 61966-2-1:1999
    r = rgb_lin[..., 0]
    g = rgb_lin[..., 1]
    b = rgb_lin[..., 2]
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    # D65 reference white
    xn, yn, zn = 0.95047, 1.0, 1.08883
    x = x / xn
    y = y / yn
    z = z / zn

    eps = 216.0 / 24389.0  # (6/29)^3
    k = 24389.0 / 27.0

    def f(t):
        return np.where(t > eps, np.cbrt(t), (k * t + 16.0) / 116.0)

    fx = f(x)
    fy = f(y)
    fz = f(z)

    L = (116.0 * fy) - 16.0
    a = 500.0 * (fx - fy)
    b2 = 200.0 * (fy - fz)
    lab = np.stack([L, a, b2], axis=-1).astype(np.float32)
    return lab


def _kmeans_pp_init(x: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """k-means++ initialization for (N,D) float array."""
    n = x.shape[0]
    centers = np.empty((k, x.shape[1]), dtype=np.float32)
    idx0 = rng.randint(0, n)
    centers[0] = x[idx0]
    dist2 = np.sum((x - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        probs = dist2 / (dist2.sum() + 1e-12)
        idx = rng.choice(n, p=probs)
        centers[i] = x[idx]
        dist2 = np.minimum(dist2, np.sum((x - centers[i]) ** 2, axis=1))
    return centers


def _kmeans(x: np.ndarray, k: int, iters: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Simple k-means for (N,D). Returns (centers, labels)."""
    rng = np.random.RandomState(int(seed))
    centers = _kmeans_pp_init(x, int(k), rng)
    labels = np.zeros((x.shape[0],), dtype=np.int32)
    for _ in range(int(iters)):
        # assign
        d2 = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        # update
        for j in range(int(k)):
            m = labels == j
            if np.any(m):
                centers[j] = x[m].mean(axis=0)
            else:
                centers[j] = x[rng.randint(0, x.shape[0])]
    return centers.astype(np.float32), labels


def _robust_center_sigma(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Robust per-dimension center/sigma using median+MAD."""
    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0)
    sigma = 1.4826 * mad
    sigma = np.clip(sigma, 2.0, None)
    return med.astype(np.float32), sigma.astype(np.float32)


def _find_holes(inv_bool: np.ndarray) -> np.ndarray:
    """Find holes in a binary image given its inverse mask.

    inv_bool: True for background pixels (within ROI). We mark all inv pixels connected
    to image borders as "outside"; holes are inv pixels not connected to borders.
    """
    if inv_bool.dtype != bool:
        inv = inv_bool.astype(bool)
    else:
        inv = inv_bool

    h, w = inv.shape
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    # seed with border pixels
    for x in range(w):
        if inv[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if inv[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if inv[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if inv[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    # 4-neighbor flood fill
    while q:
        y, x = q.popleft()
        ny = y - 1
        if ny >= 0 and inv[ny, x] and not visited[ny, x]:
            visited[ny, x] = True
            q.append((ny, x))
        ny = y + 1
        if ny < h and inv[ny, x] and not visited[ny, x]:
            visited[ny, x] = True
            q.append((ny, x))
        nx = x - 1
        if nx >= 0 and inv[y, nx] and not visited[y, nx]:
            visited[y, nx] = True
            q.append((y, nx))
        nx = x + 1
        if nx < w and inv[y, nx] and not visited[y, nx]:
            visited[y, nx] = True
            q.append((y, nx))

    holes = inv & (~visited)
    return holes


def _estimate_rgb_stats(rgb_u8: np.ndarray, sample_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (center_rgb, sigma_rgb, n_samples) from sample_mask region."""
    m = sample_mask.astype(bool)
    if not m.any():
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32) * 10.0, 0

    samples = rgb_u8[m].reshape(-1, 3).astype(np.float32)
    n = int(samples.shape[0])
    if n == 0:
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32) * 10.0, 0

    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0)
    sigma = 1.4826 * mad
    sigma = np.clip(sigma, 6.0, None)  # prevent over-sensitive removal

    z = np.abs((samples - med) / sigma)
    inliers = np.all(z < 3.0, axis=1)
    if int(np.count_nonzero(inliers)) >= 50:
        center = samples[inliers].mean(axis=0)
    else:
        center = med

    return center.astype(np.float32), sigma.astype(np.float32), n


def _grad_mag_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Simple gradient magnitude on grayscale in 0..255 scale."""
    gray = (0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]).astype(np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    return np.sqrt(gx * gx + gy * gy)


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask.astype(bool))
    if ys.size == 0:
        return None
    y0 = int(ys.min())
    y1 = int(ys.max())
    x0 = int(xs.min())
    x1 = int(xs.max())
    return x0, y0, x1, y1


def _expand_bbox(b: tuple[int, int, int, int], w: int, h: int, margin: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = b
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(w - 1, x1 + margin)
    y1 = min(h - 1, y1 + margin)
    return x0, y0, x1, y1


def _dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation with a disk-ish structuring element using shifts.

    radius <= ~10 is fine for 512^2.
    """
    m = mask.astype(bool)
    if radius <= 0:
        return m
    h, w = m.shape
    pad = int(radius)
    padded = np.pad(m, ((pad, pad), (pad, pad)), mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if (dy * dy + dx * dx) > r2:
                continue
            ys = pad + dy
            xs = pad + dx
            out |= padded[ys : ys + h, xs : xs + w]
    return out


def refine_hair_mask_remove_scalp_quantile_rgb(
    rgb_u8: np.ndarray,
    hair01: np.ndarray,
    *,
    ref_quantile: float = 0.85,
    dist_thresh: float = 25.0,
    min_hair_pixels: int = 300,
) -> tuple[np.ndarray, dict]:
    """Remove scalp-like pixels by estimating a scalp reference color.

    Heuristic:
    - If predicted hair pixels are too few -> skip
    - Inside the current hair mask, take pixels in the top brightness quantile
      (these tend to be scalp leaks / specular scalp)
    - Compute robust reference RGB from that subset
    - Remove hair pixels within RGB Euclidean distance <= dist_thresh

    Notes:
    - Does NOT use user ROI.
    - This is intentionally aggressive as a cleanup stage.
    """
    h, w = hair01.shape
    hair = hair01.astype(bool)
    hair_pixels = int(np.count_nonzero(hair))
    dbg: dict = {
        "enabled": True,
        "hair_pixels": int(hair_pixels),
        "ref_quantile": float(ref_quantile),
        "dist_thresh": float(dist_thresh),
        "min_hair_pixels": int(min_hair_pixels),
        "removed_pixels": 0,
        "ref_rgb": None,
        "lum_thresh": None,
        "skipped": False,
    }

    if hair_pixels < int(min_hair_pixels):
        dbg["skipped"] = True
        dbg["skip_reason"] = "hair_pixels < scalp_min_pixels"
        return hair01, dbg

    pix = rgb_u8.astype(np.float32)
    lum = (0.299 * pix[..., 0] + 0.587 * pix[..., 1] + 0.114 * pix[..., 2])
    lum_in = lum[hair]
    if lum_in.size < int(min_hair_pixels):
        dbg["skipped"] = True
        dbg["skip_reason"] = "not_enough_pixels"
        return hair01, dbg

    q = float(np.clip(ref_quantile, 0.5, 0.99))
    lum_t = float(np.quantile(lum_in, q))
    dbg["lum_thresh"] = lum_t

    ref_mask = hair & (lum >= lum_t)
    n_ref = int(np.count_nonzero(ref_mask))
    dbg["ref_pixels"] = int(n_ref)
    if n_ref < 30:
        dbg["skipped"] = True
        dbg["skip_reason"] = "ref_pixels < 30"
        return hair01, dbg

    ref_pix = rgb_u8[ref_mask].reshape(-1, 3).astype(np.float32)
    ref_rgb = np.median(ref_pix, axis=0)
    dbg["ref_rgb"] = [float(ref_rgb[0]), float(ref_rgb[1]), float(ref_rgb[2])]

    # Distance for all pixels, but apply only inside hair mask
    diff = pix.reshape(-1, 3) - ref_rgb[None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=1)).reshape(h, w)
    remove = hair & (dist <= float(dist_thresh))
    removed = int(np.count_nonzero(remove))

    out = hair01.copy().astype(np.uint8)
    out[remove] = 0
    dbg["removed_pixels"] = int(removed)
    return out, dbg


def _scalp_like_mask(
    rgb_u8: np.ndarray,
    *,
    center: np.ndarray,
    sigma: np.ndarray,
    z_thresh: float,
    sat_thresh: float,
    lum_min: float,
    grad_thresh: float,
) -> np.ndarray:
    """Return boolean mask of pixels that look like scalp by color/texture."""
    h, w, _ = rgb_u8.shape
    grad = _grad_mag_u8(rgb_u8).reshape(-1)

    pix = rgb_u8.reshape(-1, 3).astype(np.float32)
    z = np.abs((pix - center[None, :]) / sigma[None, :])
    z_ok = np.all(z < float(z_thresh), axis=1)

    sat = (pix.max(axis=1) - pix.min(axis=1))
    lum = (0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2])

    ok = z_ok & (sat < float(sat_thresh)) & (lum > float(lum_min)) & (grad < float(grad_thresh))
    return ok.reshape(h, w)


def _scalp_like_mask_lab_clusters(
    rgb_u8: np.ndarray,
    *,
    centers_lab: np.ndarray,
    sigmas_lab: np.ndarray,
    z_thresh: float,
    lum_min_L: float,
) -> np.ndarray:
    """Scalp-like predicate using nearest robust LAB cluster."""
    h, w, _ = rgb_u8.shape
    lab = _rgb_u8_to_lab(rgb_u8).reshape(-1, 3)

    # (N,K,3) -> z per dim -> max z
    diff = np.abs(lab[:, None, :] - centers_lab[None, :, :])
    z = diff / (sigmas_lab[None, :, :] + 1e-6)
    zmax = np.max(z, axis=2)  # (N,K)
    best = np.min(zmax, axis=1)  # (N,)

    L = lab[:, 0]
    ok = (best < float(z_thresh)) & (L > float(lum_min_L))
    return ok.reshape(h, w)


def refine_hair_mask_remove_scalp_like(
    rgb_u8: np.ndarray,
    hair01: np.ndarray,
    removal_roi_bool: np.ndarray | None = None,
    *,
    mode: str = "global",
    # aggressive defaults (remove scalp thoroughly)
    z_thresh_lab: float = 3.2,
    lum_min_L: float = 18.0,
    min_hole_pixels: int = 80,
    k_max: int = 3,
    band_radius: int = 10,
    sample_grad_max: float = 28.0,
    sample_sat_max: float = 95.0,
    sample_lum_min: float = 35.0,
    inside_sample_lum_min_L: float = 42.0,
) -> tuple[np.ndarray, dict]:
    """Remove scalp-like pixels from hair mask using scalp color estimated from image.

        Strategy (no user ROI dependency):
        - primary: sample scalp candidates from holes inside predicted hair mask
        - fallback/boost: also sample from a near-hair outside ring (dilated(hair) \ hair)
            and from inside-hair bright/low-texture pixels
        - run LAB k-means (2~3 clusters)
        - remove pixels inside hair mask that match nearest LAB cluster (robust z)
    """
    h, w = hair01.shape
    hair = hair01.astype(bool)

    # IMPORTANT: sampling must NOT depend on user ROI.
    # We sample scalp color from holes inside the predicted hair region globally.
    inv = (~hair)
    holes = _find_holes(inv)
    hole_pixels = int(np.count_nonzero(holes))

    debug: dict = {
        "hole_pixels": hole_pixels,
        "removed_pixels": 0,
        "removed_mode": str(mode),
    }

    grad = _grad_mag_u8(rgb_u8)
    pix = rgb_u8.astype(np.float32)
    sat = (pix.max(axis=2) - pix.min(axis=2))
    lum = (0.299 * pix[..., 0] + 0.587 * pix[..., 1] + 0.114 * pix[..., 2])

    # sampling region: bbox around predicted hair, expanded
    bbox = _bbox_from_mask(hair)
    if bbox is None:
        return hair01, debug
    margin = max(12, int(0.08 * max(h, w)))
    x0, y0, x1, y1 = _expand_bbox(bbox, w, h, margin)
    bbox_mask = np.zeros((h, w), dtype=bool)
    bbox_mask[y0 : y1 + 1, x0 : x1 + 1] = True

    # Candidate samples
    hole_mask = holes
    ring_mask = _dilate_bool(hair, int(band_radius)) & (~hair)
    ring_mask &= bbox_mask

    # inside-hair: bright & low texture candidates (for sparse hair scalp)
    lab_all = None  # lazily computed
    inside_mask = hair & bbox_mask
    inside_mask &= (grad < float(sample_grad_max))
    inside_mask &= (sat < float(sample_sat_max))
    # use Lab-L when we compute lab; temporary use luminance gate
    inside_mask &= (lum > float(sample_lum_min))

    # outside ring: also low texture, low sat, above lum min (avoid walls by bbox)
    ring_mask &= (grad < float(sample_grad_max))
    ring_mask &= (sat < float(sample_sat_max))
    ring_mask &= (lum > float(sample_lum_min))

    # Merge sample pixels, but keep counts per source for debugging
    hole_rgb = rgb_u8[hole_mask].reshape(-1, 3)
    ring_rgb = rgb_u8[ring_mask].reshape(-1, 3)
    inside_rgb = rgb_u8[inside_mask].reshape(-1, 3)
    debug["hole_samples"] = int(hole_rgb.shape[0])
    debug["ring_samples"] = int(ring_rgb.shape[0])
    debug["inside_samples_preL"] = int(inside_rgb.shape[0])

    # If hole pixels are too few, rely more on ring/inside samples.
    if int(hole_rgb.shape[0]) < int(min_hole_pixels):
        debug["fallback_sampling"] = True
    else:
        debug["fallback_sampling"] = False

    # Compose sample set with caps to keep kmeans fast
    rng = np.random.RandomState(0)
    samples_rgb_list = []
    if hole_rgb.shape[0] > 0:
        samples_rgb_list.append(hole_rgb)
    if ring_rgb.shape[0] > 0:
        samples_rgb_list.append(ring_rgb)
    if inside_rgb.shape[0] > 0:
        samples_rgb_list.append(inside_rgb)

    if not samples_rgb_list:
        return hair01, debug

    samples_rgb = np.concatenate(samples_rgb_list, axis=0)
    n_samples = int(samples_rgb.shape[0])
    if n_samples > 40000:
        sel = rng.choice(n_samples, size=40000, replace=False)
        samples_rgb = samples_rgb[sel]
        n_samples = int(samples_rgb.shape[0])

    samples_lab = _rgb_u8_to_lab(samples_rgb)

    # Apply additional inside-hair L gating (avoid sampling dark hair)
    # Only affects inside samples but we can't track per-source after concat;
    # so we do a global L gate that's conservative.
    Ls = samples_lab[:, 0]
    keep = Ls > float(inside_sample_lum_min_L)
    if int(np.count_nonzero(keep)) >= 300:
        samples_lab = samples_lab[keep]
        n_samples = int(samples_lab.shape[0])
        debug["samples_after_L_gate"] = int(n_samples)
    else:
        debug["samples_after_L_gate"] = int(n_samples)

    k = 3
    if n_samples < 400:
        k = 2
    if n_samples < 200:
        k = 1
    k = int(min(int(k_max), max(1, k)))
    debug["k"] = int(k)

    if k == 1:
        c_lab, s_lab = _robust_center_sigma(samples_lab)
        centers_lab = c_lab[None, :]
        sigmas_lab = s_lab[None, :]
    else:
        centers, labels = _kmeans(samples_lab.astype(np.float32), k=k, iters=14, seed=0)
        centers_lab = np.zeros((k, 3), dtype=np.float32)
        sigmas_lab = np.zeros((k, 3), dtype=np.float32)
        for j in range(k):
            m = labels == j
            if int(np.count_nonzero(m)) < 30:
                centers_lab[j] = centers[j]
                sigmas_lab[j] = np.array([6.0, 6.0, 6.0], dtype=np.float32)
            else:
                c, s = _robust_center_sigma(samples_lab[m])
                centers_lab[j] = c
                sigmas_lab[j] = s

    debug["lab_centers"] = centers_lab.round(3).tolist()
    debug["lab_sigmas"] = sigmas_lab.round(3).tolist()
    debug["band_radius"] = int(band_radius)
    debug["sample_grad_max"] = float(sample_grad_max)
    debug["sample_sat_max"] = float(sample_sat_max)
    debug["sample_lum_min"] = float(sample_lum_min)
    debug["inside_sample_lum_min_L"] = float(inside_sample_lum_min_L)

    # Candidate region for removal (apply region). If None, apply globally.
    if removal_roi_bool is not None:
        apply_region = removal_roi_bool.astype(bool)
    else:
        apply_region = np.ones((h, w), dtype=bool)

    scalp_like = _scalp_like_mask_lab_clusters(
        rgb_u8,
        centers_lab=centers_lab,
        sigmas_lab=sigmas_lab,
        z_thresh=z_thresh_lab,
        lum_min_L=lum_min_L,
    )

    out = hair01.copy().astype(np.uint8)

    if str(mode).lower() not in {"global", "region_grow"}:
        debug["warning"] = f"unknown mode={mode}, fallback to global"

    if str(mode).lower() == "region_grow":
        # Keep the old behavior available if you want it later.
        visited = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque()
        seeds = holes
        visited[seeds] = True
        ys, xs = np.nonzero(seeds)
        for y, x in zip(ys.tolist(), xs.tolist()):
            q.append((y, x))
        removed = 0
        while q:
            y, x = q.popleft()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                if visited[ny, nx]:
                    continue
                visited[ny, nx] = True
                if apply_region[ny, nx] and out[ny, nx] == 1 and scalp_like[ny, nx]:
                    out[ny, nx] = 0
                    removed += 1
                    q.append((ny, nx))
                else:
                    if (not hair[ny, nx]) and apply_region[ny, nx]:
                        q.append((ny, nx))
        debug["removed_pixels"] = int(removed)
    else:
        # Global removal: remove scalp-like pixels anywhere inside hair mask
        remove = (out == 1) & apply_region & scalp_like
        removed = int(np.count_nonzero(remove))
        out[remove] = 0
        debug["removed_pixels"] = int(removed)

    debug["scalp_like_in_hair"] = int(np.count_nonzero((hair01.astype(bool)) & scalp_like))
    debug["z_thresh_lab"] = float(z_thresh_lab)
    debug["lum_min_L"] = float(lum_min_L)

    return out, debug


def preprocess_image(image_path: Path, target_size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    test_onnx.py 기준 정책:
    - (size,size)로 강제 리사이즈 (stretch)
    - RGB
    - float32 /255
    - HWC->CHW
    - NCHW 배치 추가

    Returns:
      input_tensor: (1,3,H,W) float32
      rgb_u8: (H,W,3) uint8 (resized)
    """
    try:
        pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise ValueError(f"이미지를 읽을 수 없습니다: {image_path} ({e})")

    if pil.size != (target_size, target_size):
        pil = pil.resize((target_size, target_size), resample=Image.BILINEAR)
    rgb_u8 = np.asarray(pil, dtype=np.uint8)
    x = rgb_u8.astype(np.float32) / 255.0
    # ImageNet normalization (matches training pipeline)
    x[..., 0] = (x[..., 0] - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    x[..., 1] = (x[..., 1] - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
    x[..., 2] = (x[..., 2] - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, 0)
    return x, rgb_u8


def run_inference(onnx_path: Path, input_tensor: np.ndarray) -> np.ndarray:
    """
    출력 matte: (1,1,H,W) 가정
    """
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
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    return outputs[0]


def to_hair_mask01(
    output_tensor: np.ndarray,
    *,
    mode: str = "auto",
    matte_threshold: float = 0.5,
    th_hair: float = 0.45,
    th_skin: float = 0.30,
) -> np.ndarray:
    """Convert ONNX output to binary hair mask (H,W) uint8 {0,1}.

    Modes:
    - auto:
        - (1,1,H,W): matte > matte_threshold
        - (1,C,H,W), C>=3: infer_test-style threshold (softmax) using th_hair/th_skin
        - (1,C,H,W), otherwise: argmax==1
    - matte: force matte thresholding (C must be 1)
    - argmax: force argmax==1
    - threshold: force infer_test-style thresholding (C must be >=3)

    infer_test threshold rule (3-class): hair = (p_hair > th_hair) & (p_skin < th_skin)
    where hair=class1, skin=class2.
    """
    if output_tensor.ndim != 4:
        raise ValueError(f"Unexpected ONNX output shape: {output_tensor.shape}")

    n, c, h, w = output_tensor.shape
    if n != 1:
        raise ValueError(f"Unexpected batch dim: {output_tensor.shape}")

    m = str(mode).lower().strip()
    if m not in {"auto", "matte", "argmax", "threshold"}:
        raise ValueError(f"Unknown --mode: {mode}")

    if m == "auto":
        if c == 1:
            m = "matte"
        elif c >= 3:
            m = "threshold"
        else:
            m = "argmax"

    if m == "matte":
        if c != 1:
            raise ValueError(f"--mode matte requires output C=1, got C={c}")
        matte = output_tensor[0, 0]
        return (matte > float(matte_threshold)).astype(np.uint8)

    if m == "threshold":
        if c < 3:
            raise ValueError(f"--mode threshold requires output C>=3, got C={c}")
        logits = output_tensor[0]  # (C,H,W)
        prob = _softmax_chw(logits)  # (C,H,W)
        p_hair = prob[1]
        p_skin = prob[2]
        hair = (p_hair > float(th_hair)) & (p_skin < float(th_skin))
        return hair.astype(np.uint8)

    # argmax
    pred = np.argmax(output_tensor[0], axis=0)  # (H,W)
    return (pred == 1).astype(np.uint8)


def save_pred(hair01: np.ndarray, pred_path: Path) -> None:
    """Save hair mask as grayscale PNG (0 or 255)."""
    if hair01.ndim != 2:
        raise ValueError(f"Unexpected hair mask shape: {hair01.shape}")
    pred_u8 = (hair01.astype(np.uint8) * 255)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred_u8, mode="L").save(pred_path)


def _load_mask_bool(mask_path: Path, target_size: int) -> np.ndarray:
    """Load a PNG mask as boolean array (H,W). Missing file -> all False."""
    if not mask_path or not mask_path.is_file():
        return np.zeros((target_size, target_size), dtype=bool)
    pil = Image.open(mask_path).convert("L").resize((target_size, target_size), resample=Image.NEAREST)
    arr = np.asarray(pil, dtype=np.uint8)
    return arr > 127


def save_scalp_mask(
    hair01: np.ndarray,
    roi_path: Path | None,
    scalp_path: Path,
    target_size: int,
) -> None:
    """Save scalp mask as (roi - hair) in L-mode PNG.

    - roi: white inside polygon (renderer saves roi/<view>.png)
    - hair: hair01 mask
    """
    if hair01.ndim != 2:
        raise ValueError(f"Unexpected hair mask shape: {hair01.shape}")

    h, w = hair01.shape
    if (h != target_size) or (w != target_size):
        hair_img = Image.fromarray((hair01.astype(np.uint8) * 255), mode="L").resize((target_size, target_size), resample=Image.NEAREST)
        hair01 = (np.asarray(hair_img, dtype=np.uint8) > 127).astype(np.uint8)

    roi_bool = _load_mask_bool(roi_path, target_size) if roi_path else np.zeros((target_size, target_size), dtype=bool)
    hair_bool = hair01.astype(bool)
    scalp_bool = roi_bool & (~hair_bool)

    scalp_u8 = (scalp_bool.astype(np.uint8) * 255)
    scalp_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scalp_u8, mode="L").save(scalp_path)


def save_overlay(rgb_u8: np.ndarray, hair01: np.ndarray, overlay_path: Path, alpha_scale: float = 0.6) -> None:
    """
    overlay PNG:
    - base는 (H,W,3) RGB (resized)
    - green(0,255,0)와 alpha(matte*alpha_scale)로 블렌딩
    """
    if hair01.ndim != 2:
        raise ValueError(f"Unexpected hair mask shape: {hair01.shape}")
    matte_u8 = (hair01.astype(np.uint8) * 255)

    h, w = hair01.shape[:2]
    base = np.asarray(rgb_u8, dtype=np.uint8)
    if base.shape[0] != h or base.shape[1] != w:
        base = np.asarray(Image.fromarray(base).resize((w, h), resample=Image.BILINEAR), dtype=np.uint8)

    green = np.zeros((h, w, 3), dtype=np.uint8)
    green[..., 1] = 255  # RGB green

    alpha = (matte_u8.astype(np.float32) * float(alpha_scale)).clip(0, 255).astype(np.uint8)
    a = (alpha.astype(np.float32) / 255.0)[..., None]

    out = (base.astype(np.float32) * (1.0 - a) + green.astype(np.float32) * a).astype(np.uint8)

    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGB").save(overlay_path)


def save_scalp_overlay(
    rgb_u8: np.ndarray,
    roi_path: Path | None,
    hair01: np.ndarray,
    out_path: Path,
    target_size: int,
    roi_color_rgb: tuple[int, int, int] = (0, 80, 255),
    scalp_color_rgb: tuple[int, int, int] = (0, 255, 0),
    roi_alpha: float = 0.35,
    scalp_alpha: float = 0.45,
) -> None:
    """Save an RGB overlay image:
    - ROI region tinted blue-ish
    - Scalp region (ROI - hair) tinted green
    """
    base = np.asarray(rgb_u8, dtype=np.uint8)
    if base.shape[0] != target_size or base.shape[1] != target_size:
        base = np.asarray(Image.fromarray(base).resize((target_size, target_size), resample=Image.BILINEAR), dtype=np.uint8)

    roi_bool = _load_mask_bool(roi_path, target_size) if roi_path else np.zeros((target_size, target_size), dtype=bool)

    if hair01.ndim != 2:
        raise ValueError(f"Unexpected hair mask shape: {hair01.shape}")
    if hair01.shape[0] != target_size or hair01.shape[1] != target_size:
        hair_img = Image.fromarray((hair01.astype(np.uint8) * 255), mode="L").resize((target_size, target_size), resample=Image.NEAREST)
        hair01 = (np.asarray(hair_img, dtype=np.uint8) > 127).astype(np.uint8)

    scalp_bool = roi_bool & (~hair01.astype(bool))

    out = base.astype(np.float32)

    # Apply ROI tint first (blue-ish)
    if roi_bool.any():
        roi_a = float(roi_alpha)
        color = np.array(roi_color_rgb, dtype=np.float32)[None, None, :]
        m = roi_bool[..., None].astype(np.float32)
        out = out * (1.0 - m * roi_a) + color * (m * roi_a)

    # Apply scalp tint on top (green)
    if scalp_bool.any():
        scalp_a = float(scalp_alpha)
        color = np.array(scalp_color_rgb, dtype=np.float32)[None, None, :]
        m = scalp_bool[..., None].astype(np.float32)
        out = out * (1.0 - m * scalp_a) + color * (m * scalp_a)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Hair matte ONNX runner (single image mode for Electron)")
    parser.add_argument("--input", type=str, required=True, help="입력 이미지 파일 경로")
    parser.add_argument("--ckpt", type=str, required=True, help="ONNX 모델 경로")
    parser.add_argument("--size", type=int, required=True, help="추론 입력 사이즈 (예: 1024)")
    parser.add_argument("--pred", type=str, required=True, help="hair mask 저장 경로 (.png)")
    parser.add_argument("--overlay", type=str, default=None, help="overlay 저장 경로 (.png)")
    parser.add_argument("--roi", type=str, default=None, help="ROI 마스크 경로 (.png) (없으면 scalp는 0)")
    parser.add_argument("--scalp", type=str, default=None, help="scalp 마스크 저장 경로 (.png)")
    parser.add_argument("--scalp_overlay", type=str, default=None, help="ROI+scalp overlay 저장 경로 (.png)")

    # Masking behavior (infer_test compatibility)
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "argmax", "threshold", "matte"],
        help="masking mode: auto|argmax|threshold|matte (default: auto)",
    )
    parser.add_argument("--th_hair", type=float, default=0.45, help="threshold mode: p_hair > th_hair (default: 0.45)")
    parser.add_argument("--th_skin", type=float, default=0.30, help="threshold mode: p_skin < th_skin (default: 0.30)")
    parser.add_argument("--matte_threshold", type=float, default=0.5, help="matte mode: matte > threshold (default: 0.5)")

    # Postprocess toggle
    parser.add_argument(
        "--disable_postprocess",
        action="store_true",
        help="if set, skip scalp-removal postprocess (closer to infer_test raw masks)",
    )

    # Postprocess knobs (optional; defaults tuned to be aggressive)
    parser.add_argument("--scalp_ref_quantile", type=float, default=0.85, help="두피색 추정용: hair mask 안 밝기 상위 분위수 (0~1)")
    parser.add_argument("--scalp_dist", type=float, default=25.0, help="두피색과 유사하면 제거하는 RGB 거리")
    parser.add_argument("--scalp_min_pixels", type=int, default=300, help="hair mask 픽셀이 너무 적으면 후처리 스킵")

    args = parser.parse_args()

    input_path = Path(args.input)
    onnx_path = Path(args.ckpt)
    pred_path = Path(args.pred)
    overlay_path = Path(args.overlay) if args.overlay else None
    roi_path = Path(args.roi) if args.roi else None
    scalp_path = Path(args.scalp) if args.scalp else None
    scalp_overlay_path = Path(args.scalp_overlay) if args.scalp_overlay else None

    if not input_path.is_file():
        print(f"[Error] --input이 파일이 아닙니다: {input_path}", file=sys.stderr)
        sys.exit(2)
    if not onnx_path.is_file():
        print(f"[Error] ONNX 모델 파일이 없습니다: {onnx_path}", file=sys.stderr)
        sys.exit(2)

    try:
        x, rgb_u8 = preprocess_image(input_path, target_size=int(args.size))
        out = run_inference(onnx_path, x)
        hair01 = to_hair_mask01(
            out,
            mode=str(args.mode),
            matte_threshold=float(args.matte_threshold),
            th_hair=float(args.th_hair),
            th_skin=float(args.th_skin),
        )

        roi_bool = _load_mask_bool(roi_path, int(args.size)) if roi_path else np.zeros((int(args.size), int(args.size)), dtype=bool)

        pp = None
        if not bool(args.disable_postprocess):
            # Postprocess: remove scalp-colored pixels that leaked into hair mask
            # - scalp sampling: holes inside hair mask (NOT user ROI)
            # - removal region: apply globally on hair mask (NOT user ROI)
            hair01, pp1 = refine_hair_mask_remove_scalp_like(rgb_u8, hair01, removal_roi_bool=None, mode="global")
            hair01, pp2 = refine_hair_mask_remove_scalp_quantile_rgb(
                rgb_u8,
                hair01,
                ref_quantile=float(args.scalp_ref_quantile),
                dist_thresh=float(args.scalp_dist),
                min_hair_pixels=int(args.scalp_min_pixels),
            )
            pp = {"lab_kmeans": pp1, "quantile_rgb": pp2}
        save_pred(hair01, pred_path)
        if overlay_path:
            save_overlay(rgb_u8, hair01, overlay_path, alpha_scale=0.6)
        scalp_bool = roi_bool & (~hair01.astype(bool))
        roi_area = int(np.count_nonzero(roi_bool))
        scalp_area = int(np.count_nonzero(scalp_bool))
        scalp_pct = (float(scalp_area) / float(roi_area) * 100.0) if roi_area > 0 else 0.0

        if scalp_path:
            # save from already computed scalp_bool for consistency
            scalp_u8 = (scalp_bool.astype(np.uint8) * 255)
            scalp_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(scalp_u8, mode="L").save(scalp_path)
        if scalp_overlay_path:
            save_scalp_overlay(
                rgb_u8,
                roi_path=roi_path,
                hair01=hair01,
                out_path=scalp_overlay_path,
                target_size=int(args.size),
                roi_color_rgb=(0, 80, 255),
                scalp_color_rgb=(0, 255, 0),
                roi_alpha=0.35,
                scalp_alpha=0.45,
            )
        # Print a single JSON line for the Electron renderer
        print(
            json.dumps(
                {
                    "runner_version": RUNNER_VERSION,
                    "mode": str(args.mode),
                    "disable_postprocess": bool(args.disable_postprocess),
                    "output_shape": list(out.shape) if hasattr(out, "shape") else None,
                    "scalp_pct": scalp_pct,
                    "roi_area": roi_area,
                    "scalp_area": scalp_area,
                    "pp": pp,
                },
                ensure_ascii=False,
            )
        )
        sys.exit(0)
    except Exception as e:
        print(f"[Error] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
