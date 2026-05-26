const { app, BrowserWindow, ipcMain, dialog } = require('electron')
const path = require('path')
const fs = require('fs').promises
const fssync = require('fs')
const { spawn } = require('child_process')

let runtime = {
  modelPath: null,
  scriptPath: null
}

function resolvePythonBin() {
  // 1) allow explicit override
  if (process.env.SALT_PYTHON && String(process.env.SALT_PYTHON).trim()) {
    return String(process.env.SALT_PYTHON).trim()
  }

  // 2) prefer bundled runtime python (offline distribution)
  const bundledCandidates = []
  // packaged portable runtime (python/python.exe)
  bundledCandidates.push(path.join(process.resourcesPath || '', 'python', 'python.exe'))
  // dev portable runtime (app/python/python.exe)
  bundledCandidates.push(path.join(__dirname, 'python', 'python.exe'))
  // packaged (electron-builder extraResources -> process.resourcesPath/python)
  bundledCandidates.push(path.join(process.resourcesPath || '', 'python', 'Scripts', 'python.exe'))
  // dev (app/python)
  bundledCandidates.push(path.join(__dirname, 'python', 'Scripts', 'python.exe'))

  for (const p of bundledCandidates) {
    try {
      if (p && fssync.existsSync(p)) return p
    } catch (_) {
      // ignore
    }
  }

  // 3) try workspace-local venv (dev)
  const candidates = []
  // If launched from repo root
  candidates.push(path.join(process.cwd(), '.venv', 'Scripts', 'python.exe'))
  // If launched with cwd=app
  candidates.push(path.join(__dirname, '..', '.venv', 'Scripts', 'python.exe'))

  for (const p of candidates) {
    try {
      if (fssync.existsSync(p)) return p
    } catch (_) {
      // ignore
    }
  }

  // 4) fallback
  return process.platform === 'win32' ? 'python' : 'python3'
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1500,
    height: 1080,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false
    }
  })

  if (process.env.NODE_ENV === 'development') {
    win.loadURL('http://localhost:5173')
  } else {
    win.loadFile(path.join(__dirname, 'dist', 'index.html'))
  }

  win.webContents.on('will-navigate', (e) => { e.preventDefault() })
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
}

/**
 * dev: __dirname 밑에 파일이 존재
 * packaged: app.asar 내부일 수 있으니 userData/runtime로 복사해 "실제 파일"로 만든 뒤 사용
 */
async function resolveRuntimeAsset(relPath) {
  // 1) dev: app 폴더 바로 밑
  const devPath = path.join(__dirname, relPath)
  if (fssync.existsSync(devPath)) return devPath

  // 2) packaged(as a file path Node can read, but Python can't execute from asar) -> copy out
  const appPath = app.getAppPath() // may be .../app.asar
  const inAsarPath = path.join(appPath, relPath)
  if (fssync.existsSync(inAsarPath)) {
    const outPath = path.join(app.getPath('userData'), 'runtime', relPath)
    await fs.mkdir(path.dirname(outPath), { recursive: true })
    const buf = await fs.readFile(inAsarPath)
    await fs.writeFile(outPath, buf)
    return outPath
  }

  // 3) resourcesPath fallback
  const resPath = path.join(process.resourcesPath || '', relPath)
  if (fssync.existsSync(resPath)) return resPath

  throw new Error(`Missing asset: ${relPath}`)
}

async function prepareRuntime() {
  runtime.modelPath = await resolveRuntimeAsset(path.join('assets', '03-47-00', 'checkpoints', 'best.onnx'))
  runtime.scriptPath = await resolveRuntimeAsset(path.join('scripts', 'run_model.py'))
  console.log('[Runtime] model:', runtime.modelPath)
  console.log('[Runtime] script:', runtime.scriptPath)
}

app.whenReady().then(async () => {
  await prepareRuntime()
  createWindow()

  app.on('activate', function () {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', function () {
  if (process.platform !== 'darwin') app.quit()
})

// renderer에서 받은 dataURL들을 파일로 저장
ipcMain.handle('save-files', async (event, { outputDir, files }) => {
  try {
    if (!outputDir) throw new Error('No outputDir provided')
    const root = path.resolve(outputDir)

    const subdirs = ['image', 'image_raw', 'roi', 'mask', 'overlay', 'scalp', 'scalp_overlay']
    for (const d of subdirs) await fs.mkdir(path.join(root, d), { recursive: true })

    for (const f of files) {
      const target = path.join(root, f.relativePath)
      const m = /^data:(.+);base64,(.+)$/.exec(f.dataUrl)
      if (!m) continue
      const buf = Buffer.from(m[2], 'base64')
      await fs.mkdir(path.dirname(target), { recursive: true })
      await fs.writeFile(target, buf)
    }
    return { ok: true }
  } catch (err) {
    console.error('save-files error', err)
    return { ok: false, error: err.message }
  }
})

ipcMain.handle('select-output-dir', async () => {
  try {
    const res = await dialog.showOpenDialog({ properties: ['openDirectory'] })
    if (res.canceled || !res.filePaths || res.filePaths.length === 0) return null
    return res.filePaths[0]
  } catch (err) {
    console.error('select-output-dir error', err)
    return null
  }
})

// ✅ 항상 Python 단일 이미지 추론 (run_model.py, --size 512)
ipcMain.handle('run-hair-matte', async (event, { inputPath, predPath, overlayPath, roiPath, scalpPath, scalpOverlayPath }) => {
  try {
    if (!runtime.modelPath || !runtime.scriptPath) {
      return { ok: false, error: 'runtime-not-ready' }
    }

    const pythonBin = resolvePythonBin()
    const args = [
      runtime.scriptPath,
      '--input', inputPath,
      '--ckpt', runtime.modelPath,
      '--size', '512',
      '--pred', predPath,
      '--mode', 'auto',
      '--th_hair', '0.45',
      '--th_skin', '0.30',
      '--disable_postprocess'
    ]
    if (overlayPath) args.push('--overlay', overlayPath)
    if (roiPath) args.push('--roi', roiPath)
    if (scalpPath) args.push('--scalp', scalpPath)
    if (scalpOverlayPath) args.push('--scalp_overlay', scalpOverlayPath)

    console.log('[run-hair-matte] python:', pythonBin)
    console.log('[run-hair-matte] args:', args)

    const proc = spawn(pythonBin, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' }
    })

    let stdout = ''
    let stderr = ''
    proc.stdout.on('data', (d) => { stdout += d.toString() })
    proc.stderr.on('data', (d) => { stderr += d.toString() })

    const exitCode = await new Promise((resolve) => proc.on('close', resolve))
    if (exitCode !== 0) {
      return { ok: false, error: stderr || stdout || `python exit ${exitCode}` }
    }
    let scalpOverlayDataUrl = null
    if (scalpOverlayPath) {
      try {
        if (fssync.existsSync(scalpOverlayPath)) {
          const buf = await fs.readFile(scalpOverlayPath)
          scalpOverlayDataUrl = `data:image/png;base64,${buf.toString('base64')}`
        }
      } catch (e) {
        console.warn('failed to read scalp_overlay', e)
      }
    }
    return { ok: true, stdout, scalpOverlayDataUrl, scriptPath: runtime.scriptPath, pythonBin }
  } catch (err) {
    console.error('run-hair-matte error', err)
    return { ok: false, error: err.message }
  }
})
