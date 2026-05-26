import React, { useState, useRef, useEffect } from 'react'

const VIEW_KEYS = ['top', 'back', 'left', 'right']
const PREVIEW_SIZE = 512
const SALT_WEIGHTS = { top: 0.4, back: 0.24, left: 0.18, right: 0.18 }

function getExtFromFile(file) {
  const name = (file?.name || '').trim()
  const dot = name.lastIndexOf('.')
  if (dot > -1 && dot < name.length - 1) {
    const ext = name.slice(dot).toLowerCase()
    if (['.jpg', '.jpeg', '.png', '.bmp', '.webp'].includes(ext)) return ext === '.jpeg' ? '.jpg' : ext
  }
  const t = file?.type || ''
  if (t === 'image/jpeg') return '.jpg'
  if (t === 'image/png') return '.png'
  if (t === 'image/webp') return '.webp'
  if (t === 'image/bmp') return '.bmp'
  return '.png'
}

const App = () => {
  const [images, setImages] = useState({ top: null, back: null, left: null, right: null })
  const [imageExt, setImageExt] = useState({ top: '.png', back: '.png', left: '.png', right: '.png' })
  const [rawImages, setRawImages] = useState({ top: null, back: null, left: null, right: null })
  const [rawImageExt, setRawImageExt] = useState({ top: '.png', back: '.png', left: '.png', right: '.png' })
  const [points, setPoints] = useState({ top: [], back: [], left: [], right: [] })
  const [isLocked, setIsLocked] = useState({ top: false, back: false, left: false, right: false })
  const [activeTab, setActiveTab] = useState('top')
  const [results, setResults] = useState({ top: null, back: null, left: null, right: null })
  const [scalpOverlays, setScalpOverlays] = useState({ top: null, back: null, left: null, right: null })
  const [isProcessing, setIsProcessing] = useState(false)
  const [modelStatus, setModelStatus] = useState('READY')
  const [outputDir, setOutputDir] = useState(null)
  const [dragActiveView, setDragActiveView] = useState(null)
  const [hoverPoint, setHoverPoint] = useState(null)

  const imageRef = useRef(null)

  const fileToDataUrl = (file) => new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result)
    reader.onerror = reject
    reader.readAsDataURL(file)
  })

  const resizeDataUrlToPng = (dataUrl, size) => new Promise((resolve, reject) => {
    const img = new window.Image()
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas')
        canvas.width = size; canvas.height = size
        const ctx = canvas.getContext('2d')
        ctx.clearRect(0, 0, size, size)
        ctx.drawImage(img, 0, 0, size, size)
        resolve(canvas.toDataURL('image/png'))
      } catch (e) { reject(e) }
    }
    img.onerror = reject
    img.src = dataUrl
  })

  const pathToFileUrl = (p) => {
    const normalized = String(p || '').replace(/\\/g, '/')
    return `file:///${encodeURI(normalized)}`
  }

  const loadFile = async (view, file) => {
    if (!file || !(file.type && file.type.startsWith('image/'))) return
    try {
      const dataUrl = await fileToDataUrl(file)
      const ext = getExtFromFile(file)
      setRawImages((prev) => ({ ...prev, [view]: dataUrl }))
      setRawImageExt((prev) => ({ ...prev, [view]: ext }))
      const resizedPng = await resizeDataUrlToPng(dataUrl, PREVIEW_SIZE)
      setImages((prev) => ({ ...prev, [view]: resizedPng }))
      setImageExt((prev) => ({ ...prev, [view]: '.png' }))
      setPoints((prev) => ({ ...prev, [view]: [] }))
      setIsLocked((prev) => ({ ...prev, [view]: false }))
      setResults((prev) => ({ ...prev, [view]: null }))
      setScalpOverlays((prev) => ({ ...prev, [view]: null }))
    } catch (err) {
      console.error('Image load failed', err)
    }
  }

  const handleDrag = (e, view) => {
    e.preventDefault(); e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActiveView(view)
    else if (e.type === 'dragleave') setDragActiveView(null)
  }

  const handleDrop = (e, view) => {
    e.preventDefault(); e.stopPropagation()
    setDragActiveView(null)
    if (e.dataTransfer?.files?.[0]) loadFile(view, e.dataTransfer.files[0])
  }

  const handleImageClick = (e) => {
    if (!images[activeTab] || isProcessing || isLocked[activeTab]) return
    const rect = imageRef.current.getBoundingClientRect()
    const x = ((e.clientX - rect.left) / rect.width) * 100
    const y = ((e.clientY - rect.top) / rect.height) * 100
    setPoints(prev => ({ ...prev, [activeTab]: [...prev[activeTab], { x, y }] }))
  }

  const handleMouseMove = (e) => {
    if (!images[activeTab] || isProcessing || isLocked[activeTab]) return
    const rect = imageRef.current.getBoundingClientRect()
    const x = ((e.clientX - rect.left) / rect.width) * 100
    const y = ((e.clientY - rect.top) / rect.height) * 100
    setHoverPoint({ x, y })
  }

  useEffect(() => { setHoverPoint(null) }, [activeTab])

  const handleRightClick = (e) => {
    e.preventDefault()
    if (points[activeTab].length >= 3 && !isLocked[activeTab])
      setIsLocked(prev => ({ ...prev, [activeTab]: true }))
  }

  const undoLastPoint = () => {
    if (isLocked[activeTab]) { setIsLocked(prev => ({ ...prev, [activeTab]: false })); return }
    setPoints(prev => {
      const current = prev[activeTab]
      if (!current?.length) return prev
      return { ...prev, [activeTab]: current.slice(0, -1) }
    })
  }

  const resetPoints = (view) => {
    setPoints(prev => ({ ...prev, [view]: [] }))
    setIsLocked(prev => ({ ...prev, [view]: false }))
    setResults(prev => ({ ...prev, [view]: null }))
  }

  const handleSetOutputDir = async () => {
    try {
      if (window.electronAPI?.selectOutputDir) {
        const selected = await window.electronAPI.selectOutputDir()
        if (selected) setOutputDir(selected)
        return
      }
      const mockPath = prompt('결과 저장 폴더 경로:', 'C:\\Results')
      if (mockPath) setOutputDir(mockPath)
    } catch (err) {
      console.error('Folder selection failed:', err)
      alert('폴더 선택 오류')
    }
  }

  const runAnalysis = () => {
    if (!images[activeTab]) return
    if (!outputDir) { alert('결과 저장 폴더를 먼저 설정하세요.'); return }
    setIsProcessing(true); setModelStatus('RUNNING')
    ;(async () => {
      try {
        const size = 512
        const files = []
        for (const view of VIEW_KEYS) {
          if (images[view]) files.push({ relativePath: `image/${view}.png`, dataUrl: images[view] })
          if (rawImages[view]) {
            const ext = rawImageExt[view] || '.png'
            files.push({ relativePath: `image_raw/${view}${ext}`, dataUrl: rawImages[view] })
          }
          if (images[view]) {
            const pts = points[view]
            const maskDataUrl = (() => {
              const canvas = document.createElement('canvas')
              canvas.width = size; canvas.height = size
              const ctx = canvas.getContext('2d')
              ctx.clearRect(0, 0, size, size)
              ctx.fillStyle = 'white'
              if (pts?.length >= 3) {
                ctx.beginPath()
                pts.forEach((p, i) => {
                  const x = (p.x / 100) * size, y = (p.y / 100) * size
                  if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                })
                ctx.closePath(); ctx.fill()
              } else {
                ctx.fillRect(0, 0, size, size)
              }
              return canvas.toDataURL('image/png')
            })()
            files.push({ relativePath: `roi/${view}.png`, dataUrl: maskDataUrl })
          }
        }

        if (files.length > 0 && window.electronAPI?.saveFiles) {
          const resp = await window.electronAPI.saveFiles({ outputDir, files })
          if (!resp?.ok) {
            alert(`파일 저장 실패: ${resp?.error ?? 'unknown'}`)
            return
          }
          for (const view of VIEW_KEYS) {
            if (!images[view]) continue
            const inExt = rawImageExt[view] || '.png'
            const base = outputDir.replace(/\\/g, '/')
            const r = await window.electronAPI.runHairMatte({
              inputPath: `${base}/image_raw/${view}${inExt}`,
              predPath: `${base}/mask/${view}_hair.png`,
              overlayPath: `${base}/overlay/${view}_overlay.png`,
              roiPath: `${base}/roi/${view}.png`,
              scalpPath: `${base}/scalp/${view}_scalp.png`,
              scalpOverlayPath: `${base}/scalp_overlay/${view}_scalp_overlay.png`,
            })
            if (!r?.ok) throw new Error((r?.error) ? String(r.error) : 'unknown error')
            if (r.scalpOverlayDataUrl) {
              setScalpOverlays(prev => ({ ...prev, [view]: r.scalpOverlayDataUrl }))
            } else {
              setScalpOverlays(prev => ({ ...prev, [view]: `${pathToFileUrl(`${base}/scalp_overlay/${view}_scalp_overlay.png`)}?t=${Date.now()}` }))
            }
            let scalpPct = 0
            try {
              const lines = (r.stdout || '').trim().split(/\r?\n/).filter(Boolean)
              const obj = JSON.parse(lines[lines.length - 1])
              scalpPct = typeof obj.scalp_pct === 'number' ? obj.scalp_pct : 0
            } catch { /* ignore parse errors */ }
            const viewScore = scalpPct * (SALT_WEIGHTS[view] ?? 0)
            setResults(prev => ({ ...prev, [view]: { score: viewScore.toFixed(2), scalpPct: scalpPct.toFixed(2) } }))
          }
        }
      } catch (err) {
        console.error('runAnalysis failed', err)
        alert(`분석 오류: ${err?.message ?? String(err)}`)
      } finally {
        setIsProcessing(false); setModelStatus('READY')
      }
    })()
  }

  const totalScore = VIEW_KEYS.reduce((sum, key) => sum + (results[key]?.score ? parseFloat(results[key].score) : 0), 0).toFixed(2)
  const getSvgPoints = (pts) => pts.map(p => `${p.x},${p.y}`).join(' ')

  return (
    <div className="brut-root">
      {/* ── HEADER ── */}
      <header className="brut-header">
        <div className="brut-title-block">
          <span className="brut-logo">S</span>
          <div>
            <h1 className="brut-title">SALT ANALYZER</h1>
            <p className="brut-subtitle">SCALP ANALYSIS &amp; HAIR LOSS TOOL</p>
          </div>
        </div>
        <div className="brut-status-bar">
          <div className={`brut-status-dot ${isProcessing ? 'brut-status-dot--run' : 'brut-status-dot--ready'}`} />
          <span className="brut-status-label">MODEL: {modelStatus}</span>
          <button className="brut-btn-sm" onClick={handleSetOutputDir}>
            {outputDir ? `📁 ${outputDir.slice(-24)}` : '📁 SET OUTPUT DIR'}
          </button>
        </div>
      </header>

      {/* ── MAIN GRID ── */}
      <main className="brut-main">

        {/* ── LEFT COLUMN ── */}
        <div className="brut-left">

          {/* Upload panel */}
          <section className="brut-panel">
            <div className="brut-panel-header">PHOTO UPLOADS</div>
            <div className="brut-upload-grid">
              {VIEW_KEYS.map(view => (
                <div
                  key={view}
                  onDrop={(e) => handleDrop(e, view)}
                  onDragOver={(e) => handleDrag(e, view)}
                  onDragLeave={(e) => handleDrag(e, view)}
                  className="brut-upload-cell-wrap"
                >
                  <label
                    className={`brut-upload-cell ${images[view] ? 'brut-upload-cell--filled' : ''} ${dragActiveView === view ? 'brut-upload-cell--drag' : ''}`}
                  >
                    {images[view] ? (
                      <>
                        <img src={images[view]} alt={view} className="brut-upload-img" />
                        <span className="brut-upload-badge">✓</span>
                      </>
                    ) : (
                      <div className="brut-upload-placeholder">
                        <span className="brut-upload-icon">+</span>
                        <span className="brut-upload-label">{view.toUpperCase()}</span>
                      </div>
                    )}
                    <input type="file" className="brut-file-input" accept="image/*"
                      onChange={(e) => loadFile(view, e.target.files?.[0])} />
                  </label>
                </div>
              ))}
            </div>
          </section>

          {/* Results panel */}
          <section className="brut-panel">
            <div className="brut-panel-header">ANALYSIS RESULTS</div>
            <div className="brut-results">
              {VIEW_KEYS.map(view => (
                <div key={view} className="brut-result-row">
                  <span className="brut-result-view">{view.toUpperCase()}</span>
                  <span className="brut-result-weight">{(SALT_WEIGHTS[view] * 100).toFixed(0)}%</span>
                  <span className={`brut-result-score ${results[view] ? 'brut-result-score--filled' : ''}`}>
                    {results[view] ? `${results[view].score} pt` : '---'}
                  </span>
                </div>
              ))}
            </div>
            <div className="brut-total-block">
              <span className="brut-total-label">TOTAL SALT</span>
              <span className="brut-total-score">{totalScore}</span>
              <span className="brut-total-unit">pt</span>
            </div>
          </section>
        </div>

        {/* ── RIGHT COLUMN ── */}
        <div className="brut-right">
          {/* Tab bar */}
          <div className="brut-tabs">
            {VIEW_KEYS.map(view => (
              <button
                key={view}
                onClick={() => setActiveTab(view)}
                className={`brut-tab ${activeTab === view ? 'brut-tab--active' : ''}`}
              >
                {view.toUpperCase()}
                {images[view] && <span className="brut-tab-dot" />}
              </button>
            ))}
          </div>

          {/* Canvas area */}
          <div className="brut-canvas-wrap">
            <div
              className="brut-canvas"
              style={{ cursor: isLocked[activeTab] ? 'default' : 'crosshair' }}
            >
              {images[activeTab] ? (
                <>
                  <img
                    ref={imageRef}
                    src={images[activeTab]}
                    alt="active-view"
                    draggable={false}
                    onMouseDown={(e) => e.preventDefault()}
                    onMouseMove={handleMouseMove}
                    onMouseLeave={() => setHoverPoint(null)}
                    className="brut-canvas-img"
                    onClick={handleImageClick}
                    onContextMenu={handleRightClick}
                  />
                  {scalpOverlays[activeTab] && (
                    <img
                      src={scalpOverlays[activeTab]}
                      alt="scalp-overlay"
                      draggable={false}
                      className="brut-canvas-overlay"
                    />
                  )}
                  <svg className="brut-canvas-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
                    {points[activeTab].length >= 2 && hoverPoint && !isLocked[activeTab] && (
                      <polygon points={getSvgPoints([...points[activeTab], hoverPoint])}
                        fill="rgba(255,220,0,0.15)" stroke="#ffdc00" strokeWidth="0.5" strokeDasharray="3 2" />
                    )}
                    {points[activeTab].length >= 2 && !isLocked[activeTab] && (
                      <polyline points={getSvgPoints(points[activeTab])}
                        fill="none" stroke="#ffdc00" strokeWidth="0.6" strokeDasharray="3 2" />
                    )}
                    {isLocked[activeTab] && points[activeTab].length >= 3 && (
                      <polygon points={getSvgPoints(points[activeTab])}
                        fill="rgba(255,220,0,0.20)" stroke="#ffdc00" strokeWidth="0.7" />
                    )}
                    {points[activeTab].map((p, i) => (
                      <circle key={i} cx={p.x} cy={p.y} r="1.1" fill="#ffdc00" stroke="#000" strokeWidth="0.3" />
                    ))}
                    {hoverPoint && !isLocked[activeTab] && (
                      <circle cx={hoverPoint.x} cy={hoverPoint.y} r="0.9" fill="#ffdc00" opacity="0.85" />
                    )}
                  </svg>
                </>
              ) : (
                <div className="brut-canvas-empty">
                  <span className="brut-canvas-empty-icon">+</span>
                  <span className="brut-canvas-empty-text">UPLOAD IMAGE</span>
                </div>
              )}

              {isProcessing && (
                <div className="brut-loading">
                  <div className="brut-spinner" />
                  <span className="brut-loading-text">PROCESSING...</span>
                </div>
              )}
            </div>
          </div>

          {/* Controls bar */}
          <div className="brut-controls">
            <div className="brut-controls-info">
              <span className="brut-pts-label">PTS: {points[activeTab].length}</span>
              {isLocked[activeTab] && <span className="brut-locked-badge">LOCKED</span>}
            </div>
            <div className="brut-controls-btns">
              <button
                className="brut-btn"
                onClick={undoLastPoint}
                disabled={!images[activeTab] || (points[activeTab].length === 0 && !isLocked[activeTab])}
              >
                UNDO
              </button>
              <button
                className="brut-btn"
                onClick={() => resetPoints(activeTab)}
              >
                RESET
              </button>
              <button
                className={`brut-btn brut-btn--primary ${(!images[activeTab] || points[activeTab].length < 3 || isProcessing) ? 'brut-btn--disabled' : ''}`}
                disabled={!images[activeTab] || points[activeTab].length < 3 || isProcessing}
                onClick={runAnalysis}
              >
                ▶ RUN
              </button>
            </div>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
