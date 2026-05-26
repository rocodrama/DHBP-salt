#!/usr/bin/env bash
# Windows 배포용 NSIS installer 빌드
# 실행 순서: 코드 서명 캐시 → 아이콘 변환 → Python 런타임 번들 → Vite 빌드 → electron-builder
# 결과물: app/dist/SALT Setup 0.1.0.exe

cd app
npm run install
npm run dist
