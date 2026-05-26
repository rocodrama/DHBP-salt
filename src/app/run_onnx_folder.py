from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

try:
    # when executed as a module: python -m src.app.run_onnx_folder
    from .hairseg_utils import (
        list_images_recursive,
        pil_open_rgb,
        resize_square,
        to_numpy_chw_norm,
        save_mask_u8,
        save_pil_png,
        softmax_c,
        overlay_rgb,
        sanitize_relpath,
    )
except Exception:
    # when executed as a script from this folder: python run_onnx_folder.py
    from hairseg_utils import (  # type: ignore
        list_images_recursive,
        pil_open_rgb,
        resize_square,
        to_numpy_chw_norm,
        save_mask_u8,
        save_pil_png,
        softmax_c,
        overlay_rgb,
        sanitize_relpath,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Folder inference using ONNXRuntime")
    ap.add_argument("--input", required=True, help="input folder (recursive)")
    ap.add_argument("--out", required=True, help="output folder (mirrors input structure)")
    ap.add_argument("--ckpt", required=True, help="onnx model path (.onnx)")
    ap.add_argument("--size", type=int, default=512, help="resize to size x size (default: 512)")
    ap.add_argument("--overlay_alpha", type=float, default=0.6, help="overlay alpha (default: 0.6)")

    # optional threshold mode for 3-class model
    ap.add_argument("--use_threshold", action="store_true", help="if set, use prob thresholds (3-class only)")
    ap.add_argument("--th_hair", type=float, default=0.45, help="hair prob threshold")
    ap.add_argument("--th_skin", type=float, default=0.30, help="skin prob upper threshold")
    ap.add_argument("--matte_threshold", type=float, default=0.5, help="matte threshold when output C=1")

    args = ap.parse_args()

    in_root = Path(args.input)
    out_root = Path(args.out)
    onnx_path = Path(args.ckpt)

    if not in_root.is_dir():
        raise SystemExit(f"--input is not a folder: {in_root}")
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

    images = list_images_recursive(in_root)
    print(f"Found {len(images)} images under {in_root}")
    if not images:
        return

    for i, img_path in enumerate(images, 1):
        rel = sanitize_relpath(img_path.relative_to(in_root))
        out_img_path = out_root / rel.parent / "image" / f"{rel.stem}.png"
        out_roi_path = out_root / rel.parent / "roi" / f"{rel.stem}.png"
        out_mask_path = out_root / rel.parent / "mask" / f"{rel.stem}.png"
        out_overlay_path = out_root / rel.parent / "overlay" / f"{rel.stem}.png"
        out_scalp_path = out_root / rel.parent / "scalp" / f"{rel.stem}.png"
        out_scalp_overlay_path = out_root / rel.parent / "scalp_overlay" / f"{rel.stem}.png"

        try:
            im = pil_open_rgb(img_path)
        except Exception as e:
            print(f"[SKIP] open fail: {img_path} ({e})")
            continue

        im = resize_square(im, int(args.size))
        save_pil_png(im, out_img_path)

        # ROI is full image (white)
        out_roi_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((int(args.size), int(args.size)), 255, dtype=np.uint8), mode="L").save(out_roi_path)

        rgb_u8 = np.asarray(im, dtype=np.uint8)
        x = to_numpy_chw_norm(im)[None, ...].astype(np.float32)  # 1,3,H,W

        (out,) = sess.run(None, {input_name: x})  # 1,C,H,W or 1,1,H,W
        if out.ndim != 4:
            raise RuntimeError(f"Unexpected ONNX output shape: {out.shape}")
        c = int(out.shape[1])
        if c == 1:
            matte = out[0, 0]
            hair01 = (matte > float(args.matte_threshold)).astype(np.uint8)
        elif bool(args.use_threshold) and c >= 3:
            prob = softmax_c(out[0], axis=0)  # C,H,W
            p_hair = prob[1]
            p_skin = prob[2]
            hair01 = ((p_hair > float(args.th_hair)) & (p_skin < float(args.th_skin))).astype(np.uint8)
        else:
            pred = np.argmax(out[0], axis=0)  # H,W
            hair01 = (pred == 1).astype(np.uint8)

        save_mask_u8(hair01, out_mask_path)

        ovr = overlay_rgb(rgb_u8, hair01, alpha=float(args.overlay_alpha), color_rgb=(0, 255, 0))
        out_overlay_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ovr).save(out_overlay_path)

        # scalp = roi - hair (roi is full)
        scalp_bool = ~hair01.astype(bool)
        out_scalp_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((scalp_bool.astype(np.uint8) * 255), mode="L").save(out_scalp_path)

        # scalp_overlay: ROI blue + scalp green (same scheme as app runner)
        base = rgb_u8.astype(np.float32)
        out_img = base * (1.0 - 0.35) + np.array([0, 80, 255], dtype=np.float32)[None, None, :] * 0.35
        if scalp_bool.any():
            out_img[scalp_bool] = out_img[scalp_bool] * (1.0 - 0.45) + np.array([0, 255, 0], dtype=np.float32)[None, :] * 0.45
        out_u8 = np.clip(out_img, 0, 255).astype(np.uint8)
        out_scalp_overlay_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out_u8, mode="RGB").save(out_scalp_overlay_path)

        if i == 1 or i % 100 == 0 or i == len(images):
            print(f"Progress: {i}/{len(images)}")

    print("Done.")
    print(f"Saved masks -> {out_root}")


if __name__ == "__main__":
    main()
