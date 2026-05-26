#!/usr/bin/env bash
# ONNX 런타임 기반 폴더 추론
# PyTorch 없이 ONNXRuntime 만으로 실행할 수 있습니다.

CKPT="app/assets/03-47-00/checkpoints/best.onnx"
INPUT="<input_image_dir>"
OUTPUT="<output_dir>"

python -m src.app.run_onnx_folder \
  --input "$INPUT" \
  --out   "$OUTPUT" \
  --ckpt  "$CKPT" \
  --size  512
