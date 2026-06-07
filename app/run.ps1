# Convenience launcher (Windows). Uses the citydna4 conda env.
# Usage:
#   .\run.ps1 server   # start the dashboard at http://127.0.0.1:8000
#   .\run.ps1 eval     # run the evaluation -> figures + results.json
#   .\run.ps1 demo     # run the auditability demo

param([string]$cmd = "server")

$py = "C:\Users\12462\.conda\envs\citydna4\python.exe"
if (-not (Test-Path $py)) { $py = "python" }   # fall back to PATH python

Set-Location $PSScriptRoot

switch ($cmd) {
    "server"       { & $py run_server.py }
    "eval"         { & $py -m eval.run_eval_pro }
    "eval-basic"   { & $py -m eval.run_eval }
    "eval-locomo"  { & $py -m eval.run_locomo }
    "eval-wikihow" { & $py -m eval.run_eval_wikihow }
    "demo"         { & $py demo_audit.py }
    default        { Write-Output "unknown command: $cmd (use server|eval|eval-locomo|demo)" }
}
