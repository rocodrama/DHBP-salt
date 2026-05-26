#!/usr/bin/env bash
# PyTorch checkpoint(best.pt) → ONNX 변환
# CKPT_PATH 를 실제 체크포인트 경로로 변경하세요.

CKPT_PATH="outputs/$(ls outputs/ | tail -1)/checkpoints/best.pt"
OUT_PATH="${CKPT_PATH/best.pt/best.onnx}"

python src/app/export_onnx.py \
  --ckpt "$CKPT_PATH" \
  --out  "$OUT_PATH" \
  --size 512

echo "ONNX saved → $OUT_PATH"

# 앱에 반영하려면 생성된 best.onnx (및 best.onnx.data) 를
# app/assets/<run_dir>/checkpoints/ 에 복사하세요.
