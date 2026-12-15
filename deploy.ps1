$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) {
    & python.exe -m venv (Join-Path $root '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the backend virtual environment.' }
}
& $python -X utf8 -m pip install -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install backend dependencies.' }

$previousNodePath = $env:NODE_PATH
Push-Location (Join-Path $root 'apps/ai-frontend')
try {
    & pnpm.cmd install --frozen-lockfile
    if ($LASTEXITCODE -ne 0) { throw 'Could not install frontend dependencies.' }
    & (Join-Path $root 'start.ps1') -Check
    & (Join-Path $root 'stop.ps1')
    $env:NODE_PATH = (Join-Path $PWD 'node_modules/.pnpm/node_modules')
    & npm.cmd exec --yes --package=node@22 -- node node_modules/next/dist/bin/next build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    & (Join-Path $root 'start.ps1') -Production
} finally {
    $env:NODE_PATH = $previousNodePath
    Pop-Location
}
