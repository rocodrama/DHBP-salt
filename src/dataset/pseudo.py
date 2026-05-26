#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image
from tqdm import tqdm

from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------
# utils
# ----------------------------
def list_images_recursive(root: Path):
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def save_u8(path: Path, img_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_u8)


def bin01_to_255(mask01: np.ndarray):
    return (mask01.astype(np.uint8) * 255)


def read_mask_255(p: Path):
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Failed to read mask: {p}")
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    return m


def overlay_red(image_bgr_u8: np.ndarray, mask01: np.ndarray, alpha=0.45):
    """mask01 True인 곳을 빨간색으로 오버레이"""
    out = image_bgr_u8.copy()
    red = np.zeros_like(out)
    red[:, :, 2] = 255
    out = np.where(mask01[..., None], (alpha * red + (1 - alpha) * out).astype(np.uint8), out)
    return out


def find_class_id(id2label: dict, keywords: list[str]) -> int | None:
    for k, v in id2label.items():
        name = str(v).lower()
        if any(kw.lower() in name for kw in keywords):
            return int(k)
    return None


# ----------------------------
# blackhat scalp pseudo (scalp.py 핵심만)
# ----------------------------
def blackhat(gray, ksize):
    k = int(max(3, ksize) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)


def remove_small(bin_img_0_255, min_area=60):
    num, labels, stats, _ = cv2.connectedComponentsWithStats((bin_img_0_255 > 0).astype(np.uint8), 8)
    out = np.zeros_like(bin_img_0_255, dtype=np.uint8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def get_params(H: int, W: int, preset: str):
    scale = max(H, W) / 512.0
    if preset == "dark":
        return dict(bh_ksize=int(round(9 * scale)) | 1, bh_th=12, l_th=70,  v_th=80,  min_area=40)
    if preset == "blonde":
        return dict(bh_ksize=int(round(11 * scale)) | 1, bh_th=8,  l_th=135, v_th=150, min_area=60)
    if preset == "white":
        return dict(bh_ksize=int(round(13 * scale)) | 1, bh_th=6,  l_th=170, v_th=180, min_area=80)
    return dict(bh_ksize=int(round(11 * scale)) | 1, bh_th=9, l_th=140, v_th=155, min_area=70)


def detect_hair_strands(img_bgr, scalp_mask_0_255, preset="auto"):
    H, W = scalp_mask_0_255.shape
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    V = hsv[:, :, 2]
    L = lab[:, :, 0]

    ps = get_params(H, W, preset)

    V_s = V[scalp_mask_0_255 == 255]
    L_s = L[scalp_mask_0_255 == 255]
    if V_s.size > 0:
        adj = (np.clip(np.mean(V_s), 60, 200) - 120) / 80.0
        ps["v_th"] = int(np.clip(ps["v_th"] + 10 * adj, 60, 200))
        ps["l_th"] = int(np.clip(ps["l_th"] + 10 * adj, 60, 200))

    dark = cv2.max((V < ps["v_th"]).astype(np.uint8) * 255,
                   (L < ps["l_th"]).astype(np.uint8) * 255)

    bh = blackhat(gray, ps["bh_ksize"])
    _, bh_bin = cv2.threshold(bh, ps["bh_th"], 255, cv2.THRESH_BINARY)

    hair = cv2.max(dark, bh_bin)
    hair = cv2.bitwise_and(hair, scalp_mask_0_255)
    hair = remove_small(hair, min_area=ps["min_area"])
    hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return hair, bh


def make_visible_scalp(img_bgr, hair_mask_0_255, preset="auto", gap_erode=1, bh_guard_pctl=92):
    scalp = hair_mask_0_255.copy()

    se3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    scalp = cv2.morphologyEx(scalp, cv2.MORPH_OPEN, se3, iterations=1)
    scalp = cv2.erode(scalp, se3, iterations=1)

    hair_strands, bh_map = detect_hair_strands(img_bgr, scalp, preset=preset)

    if gap_erode > 0:
        hair_core = cv2.erode(hair_strands, se3, iterations=int(gap_erode))
    else:
        hair_core = hair_strands

    visible = cv2.subtract(scalp, hair_core)

    vals = bh_map[scalp == 255]
    if vals.size > 0 and bh_guard_pctl > 0:
        thr = np.percentile(vals, np.clip(bh_guard_pctl, 50, 99.5))
        _, guard = cv2.threshold(bh_map, thr, 255, cv2.THRESH_BINARY)
        guard = cv2.bitwise_and(guard, scalp)
        visible[guard > 0] = 0

    visible = cv2.morphologyEx(visible, cv2.MORPH_CLOSE, se3, iterations=1)
    visible = remove_small(visible, min_area=60)
    return visible


# ----------------------------
# main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="input image folder (recursive)")
    ap.add_argument("--out", required=True, help="output root folder")
    ap.add_argument("--model", default="jonathandinu/face-parsing", help="HF model id")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--size", type=int, default=512)

    # scalp pseudo params
    ap.add_argument("--preset", choices=["dark", "blonde", "white", "auto"], default="auto")
    ap.add_argument("--gap_erode", type=int, default=0)
    ap.add_argument("--bh_guard_pctl", type=float, default=95.0)

    args = ap.parse_args()

    in_root = Path(args.image)
    out_root = Path(args.out)

    out_img_root = out_root / "image"
    out_hair_root = out_root / "hair"
    out_scalp_root = out_root / "scalp_pseudo"
    out_hairps_root = out_root / "hair_pseudo"
    out_ovr_root = out_root / "overlay"

    # 1) SegFormer 로드
    if args.device != "cpu" and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    processor = SegformerImageProcessor.from_pretrained(args.model, use_fast=False)
    model = SegformerForSemanticSegmentation.from_pretrained(args.model).to(device).eval()

    id2label = model.config.id2label
    hair_id = find_class_id(id2label, ["hair"])
    if hair_id is None:
        raise RuntimeError(f"hair label not found in id2label: {id2label}")
    print("hair_id:", hair_id)

    paths = list_images_recursive(in_root)
    if not paths:
        print("No images found.")
        return

    with torch.no_grad():
        for p in tqdm(paths):
            rel = p.relative_to(in_root)
            stem = rel.stem

            # --- read + resize to 512 (저장도 512로)
            pil = Image.open(p).convert("RGB").resize((args.size, args.size), Image.BILINEAR)
            rgb = np.array(pil)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # --- stage A: segformer => hair mask (512x512)
            inputs = processor(images=pil, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits  # (1,C,h,w)

            logits_up = torch.nn.functional.interpolate(
                logits, size=(args.size, args.size), mode="bilinear", align_corners=False
            )
            seg = logits_up.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            hair_255 = bin01_to_255(seg == int(hair_id))

            # --- stage B: scalp_pseudo from hair mask
            scalp_255 = make_visible_scalp(
                bgr, hair_255, preset=args.preset, gap_erode=args.gap_erode, bh_guard_pctl=args.bh_guard_pctl
            )

            # --- stage C: hair_pseudo = hair - scalp
            hair_pseudo_255 = cv2.subtract(hair_255, scalp_255)
            overlay = overlay_red(bgr, hair_pseudo_255 > 0)

            # --- save (folder structure 유지)
            save_u8(out_img_root / rel.parent / f"{stem}.png", bgr)
            save_u8(out_hair_root / rel.parent / f"{stem}.png", hair_255)
            save_u8(out_scalp_root / rel.parent / f"{stem}.png", scalp_255)
            save_u8(out_hairps_root / rel.parent / f"{stem}.png", hair_pseudo_255)
            save_u8(out_ovr_root / rel.parent / f"{stem}.png", overlay)

    print("Done:", out_root)


if __name__ == "__main__":
    main()
