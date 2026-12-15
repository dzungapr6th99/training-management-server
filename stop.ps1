$ErrorActionPreference = 'Stop'
$state = Join-Path $PSScriptRoot 'logs/windows-studio/processes.json'
if (!(Test-Path -LiteralPath $state)) {
    Write-Output 'Training Studio has no managed processes.'
    return
}

foreach ($record in @(Get-Content -LiteralPath $state -Raw | ConvertFrom-Json | ForEach-Object { $_ })) {
    $process = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $record.started) {
        & taskkill.exe /PID $record.pid /T /F | Out-Null
        if ($LASTEXITCODE -ne 0 -and (Get-Process -Id $record.pid -ErrorAction SilentlyContinue)) {
            throw "Could not stop Training Studio process $($record.pid)."
        }
    }
}
Remove-Item -LiteralPath $state
Write-Output 'Training Studio stopped.'
