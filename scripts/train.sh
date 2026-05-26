#!/usr/bin/env bash
# UNet++ 모델 학습
# data.root 를 실제 데이터셋 경로로 변경하세요.
# 마스크 폴더명이 mask_hair 라면 data.hair_dir=mask_hair 로 덮어쓰세요.

python -m src.train.train \
  data.root="C:/Users/user/dataset" \
  data.hair_dir=masks \
  wandb.enabled=false

# W&B 실험 추적을 사용할 경우:
# python -m src.train.train \
#   data.root="C:/Users/user/dataset" \
#   wandb.enabled=true \
#   wandb.project=haironly \
#   wandb.name=unetpp_resnet50
