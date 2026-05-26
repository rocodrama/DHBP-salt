#!/usr/bin/env bash
# 앱 스타일 전체 산출물 생성 (ONNX 추론)
# image / roi / mask / overlay / scalp / scalp_overlay 폴더를 모두 생성합니다.

CKPT="app/assets/03-47-00/checkpoints/best.onnx"
INPUT="<input_image_dir>"
OUTPUT="<output_dir>"

python -m src.app.run_onnx_app \
  --input "$INPUT" \
  --out   "$OUTPUT" \
  --ckpt  "$CKPT" \
  --size  512
