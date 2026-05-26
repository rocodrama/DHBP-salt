#!/usr/bin/env bash
# Electron 앱 개발 서버 실행
# Vite dev server(localhost:5173) + Electron 을 동시에 시작합니다.

cd app
npm install   # 첫 실행 시 또는 패키지 변경 후에만 필요
npm run dev
