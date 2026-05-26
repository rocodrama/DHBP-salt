from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

try:
    import torch
except Exception as e:  # pragma: no cover
    raise SystemExit("PyTorch is required for run_pt_folder.py") from e

try:
    from .hairseg_utils import (
        list_images_recursive,
        pil_open_rgb,
        resize_square,
        to_numpy_chw_norm,
        save_mask_u8,
        softmax_c,
        sanitize_relpath,
        load_ckpt_any,
        model_params_from_cfg_or_state,
        build_smp_model,
    )
except Exception:
    from hairseg_utils import (  # type: ignore
        list_images_recursive,
        pil_open_rgb,
        resize_square,
        to_numpy_chw_norm,
        save_mask_u8,
        softmax_c,
        sanitize_relpath,
        load_ckpt_any,
        model_params_from_cfg_or_state,
        build_smp_model,
    )


def _pick_device(device: str) -> torch.device:
    d = str(device).lower()
    if d in {"auto", "best"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if d in {"cuda", "gpu"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _clamp_num_workers(num_workers: int) -> int:
    n = int(num_workers)
    if n <= 0:
        return 0
    cpu = os.cpu_count() or 1
    # Windows spawn + too many workers can look like a hang.
    # Keep a conservative cap, but still allow parallelism.
    cap = max(1, min(cpu - 1, 16))
    return min(n, cap)


class _InferDataset(torch.utils.data.Dataset):
    def __init__(self, *, paths: list[Path], in_root: Path, size: int):
        self.paths = paths
        self.in_root = in_root
        self.size = int(size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        try:
            im = pil_open_rgb(p)
            im = resize_square(im, int(self.size))
            x_np = to_numpy_chw_norm(im).astype("float32")
            x = torch.from_numpy(x_np)
            rel = sanitize_relpath(p.relative_to(self.in_root))
            return {"ok": True, "rel": str(rel).replace("\\", "/"), "x": x}
        except Exception as e:
            return {"ok": False, "path": str(p), "error": str(e)}


def _collate_infer(batch):
    errors = [(b.get("path", ""), b.get("error", "")) for b in batch if not b.get("ok")]
    ok_items = [b for b in batch if b.get("ok")]
    if not ok_items:
        return {"rels": [], "xs": None, "errors": errors}
    rels = [b["rel"] for b in ok_items]
    xs = torch.stack([b["x"] for b in ok_items], dim=0)
    return {"rels": rels, "xs": xs, "errors": errors}


def _iter_image_batches(
    *,
    images: list[Path],
    in_root: Path,
    size: int,
    num_workers: int,
    batch_size: int,
):
    """Yields batches as dicts: {rels: [str], xs: Tensor[B,3,H,W]}."""
    bs = max(1, int(batch_size))
    if int(num_workers) <= 0:
        rels: list[str] = []
        xs: list[torch.Tensor] = []
        errors: list[tuple[str, str]] = []

        def _flush():
            nonlocal rels, xs, errors
            if xs:
                yield {"rels": rels, "xs": torch.stack(xs, dim=0), "errors": errors}
            elif errors:
                yield {"rels": [], "xs": None, "errors": errors}
            rels = []
            xs = []
            errors = []

        for p in images:
            try:
                im = pil_open_rgb(p)
                im = resize_square(im, int(size))
                x_np = to_numpy_chw_norm(im).astype("float32")
                x = torch.from_numpy(x_np)
                rel = sanitize_relpath(p.relative_to(in_root))
                rels.append(str(rel).replace("\\", "/"))
                xs.append(x)
            except Exception as e:
                errors.append((str(p), str(e)))

            if len(xs) >= bs:
                yield from _flush()

        yield from _flush()
        return

    from torch.utils.data import DataLoader

    dl = DataLoader(
        _InferDataset(paths=images, in_root=in_root, size=int(size)),
        batch_size=bs,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=False,
        drop_last=False,
        collate_fn=_collate_infer,
        persistent_workers=bool(int(num_workers) > 0),
    )

    for b in dl:
        yield b


def main() -> None:
    ap = argparse.ArgumentParser(description="Image/Folder inference using PyTorch checkpoint (saves masks only)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="input image file OR folder (recursive)")
    # Back-compat: older name for folder mode
    src.add_argument("--input", help="input folder (recursive) [deprecated: use --image]")

    ap.add_argument("--out", required=True, help="output folder (mirrors input structure; masks only)")
    ap.add_argument("--ckpt", required=True, help="checkpoint path (.pt)")
    ap.add_argument("--size", type=int, default=512, help="resize to size x size (default: 512)")
    ap.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda (default: auto)")
    ap.add_argument("--batch_size", type=int, default=1, help="inference batch size (default: 1)")
    ap.add_argument("--num_workers", type=int, default=0, help="DataLoader workers for IO/preprocess (default: 0)")

    # optional threshold mode for 3-class model
    ap.add_argument("--use_threshold", action="store_true", help="if set, use prob thresholds (3-class only)")
    ap.add_argument("--th_hair", type=float, default=0.45, help="hair prob threshold")
    ap.add_argument("--th_skin", type=float, default=0.30, help="skin prob upper threshold")

    args = ap.parse_args()

    in_path = Path(args.image or args.input)
    out_root = Path(args.out)
    ckpt_path = Path(args.ckpt)
    if not in_path.exists():
        raise SystemExit(f"--image/--input not found: {in_path}")
    if not ckpt_path.is_file():
        raise SystemExit(f"--ckpt not found: {ckpt_path}")

    device = _pick_device(args.device)
    num_workers = _clamp_num_workers(int(args.num_workers))
    if int(args.num_workers) != int(num_workers):
        print(f"Clamped --num_workers {int(args.num_workers)} -> {int(num_workers)}")
    print(f"Device: {device.type} (torch.cuda.is_available={torch.cuda.is_available()})")
    print(f"Batch size: {int(args.batch_size)}")
    print(f"Num workers: {int(num_workers)}")

    state_dict, cfg = load_ckpt_any(ckpt_path)
    arch, encoder, num_classes = model_params_from_cfg_or_state(cfg, state_dict)
    model = build_smp_model(arch=arch, encoder=encoder, num_classes=num_classes, encoder_weights=None)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)

    if in_path.is_dir():
        in_root = in_path
        images = list_images_recursive(in_root)
        print(f"Found {len(images)} images under {in_root}")
    else:
        in_root = in_path.parent
        images = [in_path]
        print(f"Found 1 image: {in_path}")
    if not images:
        return

    processed = 0
    skipped = 0
    with torch.no_grad():
        for b in _iter_image_batches(
            images=images,
            in_root=in_root,
            size=int(args.size),
            num_workers=int(num_workers),
            batch_size=int(args.batch_size),
        ):
            for p, msg in b.get("errors", []) or []:
                if p:
                    print(f"[SKIP] open/preprocess fail: {p} ({msg})")
                    skipped += 1

            xs = b.get("xs")
            rels = b.get("rels") or []
            if xs is None or len(rels) == 0:
                continue

            x = xs.to(device)
            logits = model(x)
            if not isinstance(logits, torch.Tensor):
                raise RuntimeError("Model forward() did not return a Tensor")
            logits_np = logits.detach().float().cpu().numpy()  # B,C,H,W or B,1,H,W

            if logits_np.ndim != 4:
                raise RuntimeError(f"Unexpected output shape: {logits_np.shape}")
            c = int(logits_np.shape[1])

            if c == 1:
                matte = logits_np[:, 0]
                hair01s = (matte > 0.0).astype("uint8")
            elif bool(args.use_threshold) and c >= 3:
                hair_list = []
                for j in range(int(logits_np.shape[0])):
                    prob = softmax_c(logits_np[j], axis=0)
                    p_hair = prob[1]
                    p_skin = prob[2]
                    hair_list.append(((p_hair > float(args.th_hair)) & (p_skin < float(args.th_skin))).astype("uint8"))
                hair01s = np.stack(hair_list, axis=0).astype("uint8")
            else:
                pred = np.argmax(logits_np, axis=1)
                hair01s = (pred == 1).astype("uint8")

            for j, rel_s in enumerate(rels):
                rel_p = Path(str(rel_s))
                out_mask_path = out_root / rel_p.parent / f"{rel_p.stem}_hair.png"
                hair01 = hair01s[j]
                save_mask_u8(hair01, out_mask_path)
                processed += 1

            if processed == 1 or processed % 100 == 0 or processed == len(images):
                print(f"Progress: {processed}/{len(images)} (skipped={skipped})")

    print("Done.")
    print(f"Saved masks -> {out_root}")


if __name__ == "__main__":
    main()
