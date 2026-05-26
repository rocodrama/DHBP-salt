# SALT Electron 앱

간단한 설명
- 이 저장소의 `app/` 폴더는 Electron + Vite + React 기반의 데스크탑 UI입니다.
- UI는 로컬에 포함된 ONNX 모델(`checkpoints/hair_matte.onnx`)과 Python 러너(`scripts/run_model.py`)를 사용해 단일 이미지의 hair matte(마스크)를 생성합니다.

핵심 구조
- `main.js`: Electron 메인 프로세스. 런타임 자산을 해석하고(`checkpoints/`, `scripts/`) Python 스크립트를 실행합니다.
- `preload.js`: 안전한 IPC 브리지(`window.electronAPI`)를 노출합니다.
- `src/`: React UI 소스 (`App.jsx`, `main.jsx`, `index.css`).
- `checkpoints/hair_matte.onnx`: ONNX 추론 모델(앱에서 필요).
- `scripts/run_model.py`: Electron에서 호출되는 Python 단일 이미지 추론 스크립트.

빠른 시작 (개발)
1. Node 의존성 설치
```bash
cd app
npm install
```
2. 개발 서버 실행 (Vite + Electron 동시 실행)
```bash
npm run dev
```
- Vite dev server: http://localhost:5173
- Electron은 dev 모드에서 위 URL을 로드합니다.

프로덕션(간단한 빌드)
```bash
cd app
npm run build   # renderer 번들 생성
# 이후 Electron 패키징 도구(electron-builder 등)를 사용해 패키징 가능
```

오프라인 배포(권장: Python 포함)
- 이 앱은 추론을 위해 Python을 실행합니다. 배포 PC에 Python이 없어도 동작하도록 `app/python`(venv)을 생성해 함께 패키징합니다.

1) 런타임 Python(venv) 생성
```bash
cd app
npm run setup:py
```

2) 설치파일 생성 (Windows)
```bash
cd app
npm run dist
```
- 결과물(설치파일): `app/dist/SALT Setup <version>.exe`
- 아이콘: 루트의 `salt.png`를 `app/build/icon.ico`로 변환해 Windows 아이콘으로 사용합니다.

Windows 빌드 트러블슈팅
- 만약 `Cannot create symbolic link ... libcrypto.dylib/libssl.dylib`로 빌드가 실패하면, Windows에서 심볼릭 링크 권한(관리자/개발자 모드)이 없어서 electron-builder 캐시 추출이 실패한 케이스입니다.
- 해결(자동):
```bash
cd app
npm run setup:wincodesign
npm run dist
```
- 해결(수동): PowerShell을 관리자 권한으로 열어 `npm run dist`를 실행하거나, Windows 개발자 모드를 켠 뒤 다시 빌드하세요.

환경변수 오버라이드
- `SALT_PYTHON`: 번들된 Python 대신 특정 Python 경로를 강제로 사용합니다.

Python(추론) 요구사항
- 앱은 내부적으로 Python을 호출해 `scripts/run_model.py`를 실행합니다. Windows에서는 기본적으로 `python` 명령이 사용됩니다.
- Python 패키지(예시): `opencv-python`, `numpy`, `onnxruntime` (CPU or CUDA)

`scripts/run_model.py` 사용 예
```bash
python scripts/run_model.py --input path/to/input.jpg --ckpt checkpoints/hair_matte.onnx --size 1024 --pred out/pred.png --overlay out/overlay.png
```

앱이 생성/저장하는 디렉터리 구조
- 업로드된 원본: `img/{view}{ext}` (view: top/back/left/right)
- ROI 마스크: `roi/{view}.png` (PNG, UI에서 생성)
- 추론 결과: `pred/{view}.png`
- 오버레이: `overlay/{view}.png`

Electron 런타임 자산 처리
- `main.js`의 `resolveRuntimeAsset()`는 개발환경(`app/` 직접 파일)과 패키징 환경(asar 내부)을 모두 지원합니다.
- 패키징된 경우 필요한 파일을 `app.getPath('userData')/runtime/`으로 복사하여 Python이 접근 가능한 실제 파일로 만듭니다.

주의 / 트러블슈팅
- Python이 시스템 PATH에 있어야 합니다(Windows: `python`).
- 배포 앱에서 `No Python at "C:\\Python\\Python310\\python.exe"`가 뜨면, 이전 venv 기반 런타임이 포함된 상태입니다. `npm run setup:py`를 다시 실행해 `app/python`을 재생성한 뒤 `npm run dist`로 설치파일을 다시 만드세요.
- ONNX 모델이 없거나 경로가 잘못되면 Electron 시작 시 오류가 납니다.
- `onnxruntime-node`는 Electron에서 사용되므로 native 바이너리 호환성에 유의하세요(버전/플랫폼).
- 패키징 시 asar 내부에 Python이 직접 실행 불가한 파일이 포함되지 않도록 `resolveRuntimeAsset` 방식에 맞게 처리하세요.

더 필요한 정보나 다른 언어(영문) 버전 원하시면 알려주세요.
SALT Electron (Vite + React + Tailwind)

Usage:

```bash
cd app
npm install
npm run dev
```

Notes:
- 개발시 Vite dev server가 `http://localhost:5173`에서 실행되고 Electron은 해당 주소를 로드합니다.
- Tailwind가 포함되어 있으므로 `npm install` 이후에 스타일이 적용됩니다.
