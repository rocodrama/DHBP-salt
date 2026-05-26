from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hairseg_utils import (
    load_ckpt_any,
    model_params_from_cfg_or_state,
    build_smp_model,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export best.pt -> ONNX")
    ap.add_argument("--ckpt", required=True, help="checkpoint path (.pt)")
    ap.add_argument("--out", required=True, help="output onnx path (.onnx)")
    ap.add_argument("--size", type=int, default=512, help="fixed input size (default: 512)")
    ap.add_argument("--opset", type=int, default=17, help="onnx opset (default: 17)")

    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    onnx_path = Path(args.out)

    if not ckpt_path.is_file():
        raise SystemExit(f"--ckpt not found: {ckpt_path}")

    state_dict, cfg = load_ckpt_any(ckpt_path)
    arch, encoder, num_classes = model_params_from_cfg_or_state(cfg, state_dict)

    model = build_smp_model(
        arch=arch,
        encoder=encoder,
        num_classes=num_classes,
        encoder_weights=None,
    )
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    dummy = torch.randn(1, 3, int(args.size), int(args.size), dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=int(args.opset),
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    print("Done.")
    print(f"Saved ONNX -> {onnx_path}")


if __name__ == "__main__":
    main()
