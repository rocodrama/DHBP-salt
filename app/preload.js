const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('electronAPI', {
  ping: () => 'pong',
  saveFiles: (payload) => ipcRenderer.invoke('save-files', payload),
  selectOutputDir: () => ipcRenderer.invoke('select-output-dir'),
  runHairMatte: (args) => ipcRenderer.invoke('run-hair-matte', args)
})

window.addEventListener('dragover', (e) => {
  e.preventDefault()
})
window.addEventListener('drop', (e) => {
  e.preventDefault()
})
