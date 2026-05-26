const fs = require('fs')
const path = require('path')

async function main() {
  const projectRoot = path.resolve(__dirname, '..', '..')
  const appDir = path.resolve(__dirname, '..')

  const srcPng = path.join(projectRoot, 'salt.png')
  const outDir = path.join(appDir, 'build')
  const outIco = path.join(outDir, 'icon.ico')

  if (!fs.existsSync(srcPng)) {
    console.error(`[gen_icon] missing source png: ${srcPng}`)
    process.exit(1)
  }

  fs.mkdirSync(outDir, { recursive: true })

  const srcStat = fs.statSync(srcPng)
  const outExists = fs.existsSync(outIco)
  const outStat = outExists ? fs.statSync(outIco) : null

  if (outExists && outStat && outStat.mtimeMs >= srcStat.mtimeMs) {
    console.log(`[gen_icon] up-to-date: ${outIco}`)
    return
  }

  const pngToIco = require('png-to-ico')
  const buf = await pngToIco(srcPng)
  fs.writeFileSync(outIco, buf)
  console.log(`[gen_icon] wrote: ${outIco}`)
}

main().catch((err) => {
  console.error('[gen_icon] failed', err)
  process.exit(1)
})
