# Forward --bundle, --host, --user and optional flags to the shared deployment script.
& python (Join-Path $PSScriptRoot 'deploy_jetson.py') @args
exit $LASTEXITCODE
