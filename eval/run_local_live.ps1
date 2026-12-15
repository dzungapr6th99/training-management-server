param(
    [string]$BaseUrl = 'http://127.0.0.1:8000',
    [string[]]$CaseId = @(),
    [ValidateSet('now', 'after_train', 'all')][string]$Phase = 'now',
    [ValidateRange(1, 40)][int]$MaxCases = 1,
    [string]$Checkpoint = 'run-001/020000'
)

# Existing app endpoint only. No TestClient, mocks, local function calls,
# direct Ollama requests, worker creation, server restart, or approval calls.
$ErrorActionPreference = 'Stop'
$CaseId = @($CaseId | ForEach-Object { $_ -split ',' })
$utf8 = [System.Text.UTF8Encoding]::new($false)
$suite = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'datasets/local_live_app.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$root = Split-Path $PSScriptRoot -Parent
$output = Join-Path $root ('logs/local-agent/live-benchmark/' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'))
$mutex = [System.Threading.Mutex]::new($false, 'P005LocalLiveBenchmark')
if (-not $mutex.WaitOne(0)) { throw 'Another live benchmark is running. Run cases sequentially.' }

function Decode-Json($Response) {
    $Response.RawContentStream.Position = 0
    $reader = [System.IO.StreamReader]::new($Response.RawContentStream, [System.Text.Encoding]::UTF8)
    try { $data = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
    return $data
}

function Read-App([string]$Path) {
    $response = Invoke-WebRequest -UseBasicParsing -Uri ($BaseUrl.TrimEnd('/') + $Path) -Method Get -TimeoutSec 30
    return Decode-Json $response
}

function Job-Snapshot($Job) {
    if ($null -eq $Job) { return $null }
    $detail = Read-App ('/api/jobs/' + $Job.id)
    $log = Read-App ('/api/jobs/' + $Job.id + '/log?tail=150')
    # Store only metrics, never raw training logs or arbitrary job parameters.
    $metrics = @($log.lines | Where-Object { $_ -match 'step:|\d+\s*/\s*\d+\s*\[' } | ForEach-Object {
        [regex]::Matches($_, 'step:\s*\d+(?:\.\d+)?[KM]?|\d+\s*/\s*\d+(?=\s*\[)') | ForEach-Object { $_.Value }
    } | Select-Object -Last 5)
    @{
        captured_at = [DateTime]::UtcNow.ToString('o'); id = $detail.id
        type = $detail.type; status = $detail.status; pid = $detail.pid
        params = @{ run = $detail.params.run; dataset = $detail.params.dataset; steps = $detail.params.steps; lr = $detail.params.lr }
        output_checkpoints = $detail.result.checkpoints; metrics = $metrics
    }
}

try {
    $jobs = @(Read-App '/api/jobs')
    if ($Phase -in @('after_train', 'all') -and @($jobs | Where-Object { $_.type -eq 'train' -and $_.status -in @('running', 'queued') }).Count) {
        throw 'Training is still active; deferred benchmarks must wait.'
    }
    $cases = @($suite.cases | Where-Object { ($Phase -eq 'all' -or $_.phase -eq $Phase) -and (-not $CaseId.Count -or $_.id -in $CaseId) } | Select-Object -First $MaxCases)
    if (-not $cases.Count) { throw 'No matching cases.' }
    New-Item -ItemType Directory -Force $output | Out-Null
    $sources = @{ captured_at = [DateTime]::UtcNow.ToString('o'); jobs = $jobs }
    foreach ($entry in @(
        @{ key='models'; path='/api/models' },
        @{ key='runs'; path='/api/runs' },
        @{ key='checkpoint_evidence'; path=('/api/reviews/evidence?model_id=' + [Uri]::EscapeDataString($Checkpoint)) },
        @{ key='checkpoint_results'; path=('/api/shelf-local/results?version=v2&model_id=' + [Uri]::EscapeDataString($Checkpoint)) },
        @{ key='checkpoint_failures'; path=('/api/shelf-local/failures?version=v2&model_id=' + [Uri]::EscapeDataString($Checkpoint)) }
    )) {
        try { $sources[$entry.key] = Read-App $entry.path } catch { $sources[$entry.key] = @{ unavailable = $_.Exception.Message } }
    }
    [System.IO.File]::WriteAllText((Join-Path $output 'sources.json'), ($sources | ConvertTo-Json -Depth 40), $utf8)
    foreach ($case in $cases) {
        $job = $null
        $page = '/'
        if ($case.binding -eq 'latest_train') {
            $job = $jobs | Where-Object { $_.type -eq 'train' } | Sort-Object id -Descending | Select-Object -First 1
        } elseif ($case.binding -eq 'latest_eval') {
            $job = $jobs | Where-Object { $_.type -eq 'shelflocal' -and $_.params.kind -in @('screening','extend','final') } | Sort-Object id -Descending | Select-Object -First 1
        } elseif ($case.binding -eq 'active_train') {
            $job = $jobs | Where-Object { $_.type -eq 'train' -and $_.status -eq 'running' } | Sort-Object id -Descending | Select-Object -First 1
        } elseif ($case.binding -eq 'completed_train') {
            $job = $jobs | Where-Object { $_.type -eq 'train' -and $_.status -eq 'succeeded' } | Sort-Object id -Descending | Select-Object -First 1
        } elseif ($case.binding -eq 'checkpoint') {
            $page = '/checkpoints/' + $Checkpoint
        }
        $record = @{ id = $case.id; question = $case.question; expected = $case.expected; grading = 'not_run'; source = 'live_app_http'; endpoint = $BaseUrl }
        if ($case.binding -in @('active_train', 'completed_train','latest_train','latest_eval') -and $null -eq $job) {
            $record.grading = 'blocked_no_real_job'
        } else {
            if ($null -ne $job) { $page = '/jobs/' + $job.id }
            $record.before = Job-Snapshot $job
            $record.page = $page
            $body = @{
                message = "[Ngữ cảnh Form Copilot]`nTrang hiện tại user đang xem: $page`n`nTin nhắn mới của User: $($case.question)"
                raw_input = $case.question; session_id = ('live-bench-' + $case.id + '-' + [guid]::NewGuid().ToString('N'))
                copilot_mode = 'other'
            } | ConvertTo-Json
            try {
                $response = Invoke-WebRequest -UseBasicParsing -Uri ($BaseUrl.TrimEnd('/') + '/api/v1/chat') -Method Post -ContentType 'application/json; charset=utf-8' -Body $utf8.GetBytes($body) -TimeoutSec 120
                $reply = Decode-Json $response
                $record.reply = $reply
                $trace = $null
                try { $trace = $reply.analysis | ConvertFrom-Json } catch { }
                if ($trace.route -eq 'local_fallback' -and $trace.used_local_model -eq $true -and $trace.local_model -like 'qwen*') {
                    $record.grading = 'needs_manual_review'
                } else {
                    $record.grading = 'fail_no_qwen_evidence'
                }
            } catch {
                $record.grading = 'error'; $record.error = $_.Exception.Message
            }
            $record.after = Job-Snapshot $job
        }
        [System.IO.File]::WriteAllText((Join-Path $output ($case.id + '.json')), ($record | ConvertTo-Json -Depth 25), $utf8)
        Write-Output ($case.id + ': ' + $record.grading)
        if ($record.reply) { Write-Output $record.reply.response }
        # One synchronous request at a time. Never retries a failed model call.
    }
    Write-Output ('Artifacts: ' + $output)
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
