[CmdletBinding()]
param([switch]$Check, [switch]$Production)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$web = Join-Path $root 'apps/ai-frontend'
$python = Join-Path $root '.venv/Scripts/python.exe'
$next = Join-Path $web 'node_modules/next/dist/bin/next'
$runtime = Join-Path $root 'logs/windows-studio'
$state = Join-Path $runtime 'processes.json'
$envFile = Join-Path $root '.env'

if (!(Test-Path -LiteralPath $envFile)) { throw 'Missing .env in the repository root.' }
$config = @{}
foreach ($line in Get-Content -LiteralPath $envFile) {
    if ($line -match '^\s*(STUDIO_DB_PATH|STUDIO_DATA_ROOT|STUDIO_ASSETS_ROOT|ACCESS_DB_PATH|REVIEW_DB_PATH|STUDIO_ISAAC_PYTHON|STUDIO_TRAIN_PYTHON|STUDIO_LOCAL_API_PORT|STUDIO_LOCAL_WEB_PORT|STUDIO_GROOT_REPO|STUDIO_GROOT_PYTHON|STUDIO_GROOT_HF_OFFLINE)\s*=\s*(.*?)\s*$') {
        $config[$Matches[1]] = $Matches[2].Trim('"', "'")
    }
}
# Resolve local paths before changing the working directory for the web build or child jobs.
foreach ($key in @('STUDIO_DB_PATH', 'STUDIO_DATA_ROOT', 'STUDIO_ASSETS_ROOT', 'ACCESS_DB_PATH', 'REVIEW_DB_PATH',
                   'STUDIO_ISAAC_PYTHON', 'STUDIO_TRAIN_PYTHON', 'STUDIO_GROOT_REPO')) {
    if ($config[$key] -and ![IO.Path]::IsPathRooted($config[$key])) {
        $config[$key] = [IO.Path]::GetFullPath((Join-Path $root $config[$key]))
    }
}
foreach ($key in @('STUDIO_DB_PATH', 'STUDIO_DATA_ROOT')) {
    if (!$config[$key] -or !(Test-Path -LiteralPath $config[$key])) { throw "$key must point to an existing path in .env." }
}
if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath $next)) {
    throw 'Backend or frontend dependencies are missing. Run .\deploy.ps1 first.'
}
& $python -c 'import fastapi, uvicorn, dotenv'
if ($LASTEXITCODE -ne 0) { throw 'Backend dependencies failed to import. Run .\deploy.ps1.' }
$node = (& npm.cmd exec --yes --package=node@22 -- node -p 'process.execPath' | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or !$node -or !(Test-Path -LiteralPath $node)) { throw 'Could not resolve Node 22 via npm.' }
$apiPort = if ($config.STUDIO_LOCAL_API_PORT) { [int]$config.STUDIO_LOCAL_API_PORT } else { 8000 }
$webPort = if ($config.STUDIO_LOCAL_WEB_PORT) { [int]$config.STUDIO_LOCAL_WEB_PORT } else { 8700 }
if ($apiPort -notin (1..65535) -or $webPort -notin (1..65535) -or $apiPort -eq $webPort) {
    throw 'Set distinct API and web ports between 1 and 65535 in .env.'
}
foreach ($key in @('STUDIO_ISAAC_PYTHON', 'STUDIO_TRAIN_PYTHON')) {
    if (!$config[$key] -or !(Test-Path -LiteralPath $config[$key])) {
        Write-Warning "$key is missing or invalid. Some evaluation or training jobs may be unavailable."
    }
}
$apiUrl = "http://127.0.0.1:$apiPort"
$webUrl = "http://127.0.0.1:$webPort"
$env:BACKEND_URL = $apiUrl
Write-Output "Environment ready. API $apiUrl, web $webUrl"
if ($Check) { return }

function Wait-ForHttp($url, $process) {
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        $process.Refresh()
        if ($process.HasExited) { throw "Process exited while starting $url. See $runtime." }
        try {
            $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5
            if ($response.StatusCode -eq 200) { return }
        } catch {}
        Start-Sleep -Seconds 1
    }
    throw "Timed out waiting for $url. See $runtime."
}

if (Test-Path -LiteralPath $state) {
    $previous = @(Get-Content -LiteralPath $state -Raw | ConvertFrom-Json | ForEach-Object { $_ })
    $active = @($previous | Where-Object {
        $process = Get-Process -Id $_.pid -ErrorAction SilentlyContinue
        $process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $_.started
    })
    if ($active.Count -eq 2) {
        Wait-ForHttp "$apiUrl/health" (Get-Process -Id $active[0].pid)
        Wait-ForHttp $webUrl (Get-Process -Id $active[1].pid)
        Write-Output "Training Studio is running at $webUrl"
        return
    }
    & (Join-Path $root 'stop.ps1')
}
if (Get-NetTCPConnection -State Listen -LocalPort $apiPort,$webPort -ErrorAction SilentlyContinue) {
    throw "Port $apiPort or $webPort is already in use."
}
New-Item -ItemType Directory -Path $runtime -Force | Out-Null
$records = @()
try {
    foreach ($key in @('STUDIO_DB_PATH', 'STUDIO_DATA_ROOT', 'STUDIO_ASSETS_ROOT', 'ACCESS_DB_PATH', 'REVIEW_DB_PATH',
            'STUDIO_ISAAC_PYTHON', 'STUDIO_TRAIN_PYTHON', 'STUDIO_GROOT_REPO',
            'STUDIO_GROOT_PYTHON', 'STUDIO_GROOT_HF_OFFLINE')) {
        if ($config[$key]) { [Environment]::SetEnvironmentVariable($key, $config[$key], 'Process') }
    }
    $backend = Start-Process -FilePath $python -ArgumentList "-m uvicorn src.main:app --host 127.0.0.1 --port $apiPort" `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$runtime/backend.log" -RedirectStandardError "$runtime/backend.err.log"
    $records += @{ pid = $backend.Id; started = $backend.StartTime.ToUniversalTime().Ticks.ToString() }
    ConvertTo-Json -InputObject $records | Set-Content -LiteralPath $state
    Wait-ForHttp "$apiUrl/health" $backend

    $mode = if ($Production) { 'start' } else { 'dev' }
    $frontend = Start-Process -FilePath $node -ArgumentList "node_modules/next/dist/bin/next $mode --hostname 127.0.0.1 --port $webPort" `
        -WorkingDirectory $web -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$runtime/frontend.log" -RedirectStandardError "$runtime/frontend.err.log"
    $records += @{ pid = $frontend.Id; started = $frontend.StartTime.ToUniversalTime().Ticks.ToString() }
    ConvertTo-Json -InputObject $records | Set-Content -LiteralPath $state
    Wait-ForHttp $webUrl $frontend
    Write-Output "Training Studio is running at $webUrl"
} catch {
    & (Join-Path $root 'stop.ps1')
    throw
}
