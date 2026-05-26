# SALT — Scalp Analysis & Hair Loss Tool

두피 사진에서 모발 영역을 자동 분할하고, 사용자가 지정한 ROI 기반 노출 두피 면적을 산출해 SALT(Severity of Alopecia Tool) 가중 점수를 계산하는 시스템입니다.

전체 파이프라인: **데이터 전처리 → UNet++ 학습 → ONNX 변환 → Electron 데스크톱 앱**

---

## 폴더 구조

```
.
├── src/
│   ├── dataset/          # 데이터 전처리 및 pseudo label 생성
│   ├── train/            # UNet++ 학습 파이프라인 (Hydra + W&B)
│   └── app/              # ONNX 추론, PyTorch 추론, ONNX export
├── app/                  # Electron + React 데스크톱 앱
│   ├── src/              # React UI (Brutalism 스타일)
│   ├── scripts/          # Python ONNX inference runner
│   ├── assets/           # 배포 모델 (best.onnx)
│   └── package.json
├── requirements-train.txt
├── sweep.yaml
└── salt.png
```

---

## 환경 구성

**학습 환경**

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-train.txt
```

CUDA용 PyTorch는 공식 인덱스에 맞춰 `torch`, `torchvision`을 먼저 설치하세요.

**앱 개발 환경**

```bash
cd app
npm install
npm run dev
```

---

## 데이터 준비

학습 데이터 구조:

```
dataset/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
```

전처리 스크립트 (`src/dataset/`):

| 스크립트 | 역할 |
|---|---|
| `image.py` | 이미지 512×512 리사이즈 및 파일명 정규화 |
| `mask.py` | `_hair.png` / `_skin.png` 마스크 분리 |
| `check_match.py` | 이미지-마스크 파일명 정합 검사 |
| `hair.py` | 마스크 없는 이미지에 빈 마스크 생성 |
| `dataset.py` | 9:1 train/val 분할 |
| `overlay.py` | 마스크 시각화 overlay 생성 |
| `pseudo.py` | SegFormer 기반 pseudo label 생성 |

---

## 모델 학습

모델은 **UNet++ + ResNet50** 단일 아키텍처로 고정되어 있습니다.

| 항목 | 값 |
|---|---|
| 아키텍처 | UNet++ (segmentation-models-pytorch) |
| 인코더 | ResNet50 (ImageNet pretrained) |
| 클래스 | 2 (background, hair) |
| 입력 크기 | 512×512 |
| Loss | Cross Entropy + Focal Tversky |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Early stopping | validation hair IoU 기준 |

설정 파일: `src/train/conf/config.yaml`

```bash
python -m src.train.train data.root=C:/path/to/dataset wandb.enabled=false
```

마스크 폴더명이 다를 경우:

```bash
python -m src.train.train data.root=C:/path/to/dataset data.hair_dir=mask_hair wandb.enabled=false
```

학습 결과는 `outputs/<date>/<time>/` 아래에 저장됩니다.

---

## W&B Sweep

`sweep.yaml`은 learning rate, encoder(ResNet34/50), loss weight를 Bayesian 최적화로 탐색합니다.

```bash
wandb sweep sweep.yaml
wandb agent <entity>/<project>/<sweep_id>
```

---

## ONNX 변환

```bash
python src/app/export_onnx.py \
  --ckpt outputs/<date>/<time>/checkpoints/best.pt \
  --out app/assets/<time>/checkpoints/best.onnx \
  --size 512
```

---

## 추론

**PyTorch 기반 폴더 추론**

```bash
python -m src.app.run_pt_folder \
  --image <input_dir> \
  --out <output_dir> \
  --ckpt outputs/.../checkpoints/best.pt \
  --size 512 --device auto
```

**ONNX 기반 폴더 추론**

```bash
python -m src.app.run_onnx_folder \
  --input <input_dir> \
  --out <output_dir> \
  --ckpt app/assets/.../checkpoints/best.onnx \
  --size 512
```

**앱 스타일 추론** (image / roi / mask / overlay / scalp / scalp_overlay 전체 생성)

```bash
python -m src.app.run_onnx_app \
  --input <input_dir> \
  --out <output_dir> \
  --ckpt app/assets/.../checkpoints/best.onnx \
  --size 512
```

---

## SALT 점수 계산

| 시점 | 가중치 |
|---|---|
| top | 0.40 |
| back | 0.24 |
| left | 0.18 |
| right | 0.18 |

```
hair_mask  = UNet++(image)
scalp_mask = ROI − hair_mask
scalp_pct  = scalp_area / ROI_area × 100
view_score = scalp_pct × view_weight
SALT       = Σ view_score
```

저장 결과:

- `image/` — 512×512 추론 입력
- `image_raw/` — 원본 업로드 이미지
- `roi/` — 사용자 ROI 마스크
- `mask/` — hair segmentation 마스크
- `overlay/` — hair overlay
- `scalp/` — 노출 두피 마스크
- `scalp_overlay/` — 두피 영역 시각화

---

## Electron 앱 빌드

**개발 실행**

```bash
cd app
npm run dev
```

**Windows 배포 빌드**

```bash
cd app
npm run dist
```

`dist/SALT Setup 0.1.0.exe` 생성 (NSIS installer).

---

## 주의사항

- `src/train/conf/config.yaml`의 `data.root`는 로컬 절대경로이므로 새 환경에서 반드시 override하세요.
- 데이터셋 마스크 폴더명(`masks` 또는 `mask_hair`)을 확인하고 `data.hair_dir`를 맞춰 설정하세요.
- `app/node_modules`, `app/python`, `app/dist`, `.venv`, `__pycache__`, `outputs/`는 버전 관리 대상에서 제외됩니다.
