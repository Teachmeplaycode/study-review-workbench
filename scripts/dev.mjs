import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'

const windows = process.platform === 'win32'
const localPython = path.resolve('.venv', windows ? 'Scripts/python.exe' : 'bin/python')
const python = process.env.PYTHON || (existsSync(localPython) ? localPython : windows ? 'python' : 'python3')
const apiOnly = process.argv.includes('--server-only')
const children = [spawn(python, ['-m', 'uvicorn', 'server.main:app', '--host', '127.0.0.1', '--port', '8787'], { stdio: 'inherit' })]
if (!apiOnly) children.push(spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1'], { stdio: 'inherit' }))

let stopping = false
function stop(code = 0) {
  if (stopping) return
  stopping = true
  for (const child of children) child.kill('SIGTERM')
  process.exitCode = code
}
for (const child of children) {
  child.on('error', (error) => { console.error(error.message); stop(1) })
  child.on('exit', (code) => stop(code ?? 0))
}
process.on('SIGINT', () => stop())
process.on('SIGTERM', () => stop())
