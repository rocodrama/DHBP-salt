#!/usr/bin/env bash
# PyTorch 체크포인트 기반 폴더 추론
# 입력 폴더의 이미지 전체에 대해 mask / overlay 를 생성합니다.

CKPT="app/assets/03-47-00/checkpoints/best.pt"
INPUT="<input_image_dir>"
OUTPUT="<output_dir>"

python -m src.app.run_pt_folder \
  --image  "$INPUT" \
  --out    "$OUTPUT" \
  --ckpt   "$CKPT" \
  --size   512 \
  --device auto
