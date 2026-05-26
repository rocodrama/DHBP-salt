#!/usr/bin/env bash
# 데이터 전처리 전체 파이프라인
# 실행 전 DATASET_ROOT 를 실제 경로로 변경하세요.

DATASET_ROOT="C:/Users/user/dataset"

# 이미지 512×512 리사이즈 + 파일명 00000.png 형태로 정규화
python src/dataset/image.py --input "$DATASET_ROOT/raw_images" --output "$DATASET_ROOT/images"

# _hair.png / _skin.png 마스크를 hair/ skin/ 폴더로 분리
python src/dataset/mask.py --input "$DATASET_ROOT/raw_masks" --output "$DATASET_ROOT"

# 이미지와 hair 마스크 파일명 정합 검사 → mismatch.json 출력
python src/dataset/check_match.py \
  --input_images "$DATASET_ROOT/images" \
  --mask_hair "$DATASET_ROOT/hair" \
  --out_json mismatch.json

# hair 마스크가 없는 이미지에 빈(검정) 마스크 자동 생성
python src/dataset/hair.py --images "$DATASET_ROOT/images" --masks "$DATASET_ROOT/hair"

# 이미지·마스크를 9:1 비율로 train/val 폴더에 복사
python src/dataset/dataset.py --root "$DATASET_ROOT"

# (선택) 마스크를 빨간색 overlay로 시각화해 라벨 품질 확인
# python src/dataset/overlay.py \
#   --image "$DATASET_ROOT/images/00001.png" \
#   --mask  "$DATASET_ROOT/hair/00001.png" \
#   --out   "$DATASET_ROOT/overlay/00001_overlay.png"

# (선택) SegFormer 기반 pseudo label 생성
# python src/dataset/pseudo.py --input "$DATASET_ROOT/images" --output "$DATASET_ROOT/pseudo"
