$ErrorActionPreference = 'Stop'
$taskRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-release-20261211'
$repoRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\TensorRtSharp4.0'
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -ne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
$officialRoot = Join-Path $taskRoot 'post-publish-official'
$evidenceRoot = Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish'
if (Test-Path -LiteralPath $officialRoot) { throw 'Official asset root must be new' }
New-Item -ItemType Directory -Path $officialRoot,$evidenceRoot -Force | Out-Null
Set-Content -LiteralPath (Join-Path $officialRoot 'owner.txt') -Value 'TensorRtSharp4.0-v401-public-consumer-assets-20261211'
$env:TEMP = Join-Path $officialRoot 'temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
$env:UV_CACHE_DIR = Join-Path $officialRoot 'uv-cache'
$env:UV_NATIVE_TLS = 'true'
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:UV_LINK_MODE = 'copy'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:YOLO_CONFIG_DIR = Join-Path $officialRoot 'ultralytics-config'
$env:MPLCONFIGDIR = Join-Path $officialRoot 'matplotlib'
$env:TORCH_HOME = Join-Path $officialRoot 'torch-cache'
$env:HF_HOME = Join-Path $officialRoot 'huggingface-cache'
$env:YOLO_AUTOINSTALL = 'false'
$uv = 'C:\Users\guoji\.local\bin\uv.exe'
$basePython = 'C:\Users\guoji\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe'
& $basePython -c 'import sys; assert sys.version_info[:3] == (3,12,13)' *> (Join-Path $officialRoot 'python-version.log')
if ($LASTEXITCODE -ne 0) { throw 'Pinned Python version unavailable' }
& $uv venv --python $basePython (Join-Path $officialRoot 'venv') *> (Join-Path $officialRoot 'venv.log')
if ($LASTEXITCODE -ne 0) { throw 'Venv creation failed' }
$python = Join-Path $officialRoot 'venv/Scripts/python.exe'
$lock = Join-Path $repoRoot 'eng/yolo26/requirements-win-x64-py312.lock'
& $uv pip sync --python $python --require-hashes --no-cache --no-build --index-url 'https://pypi.org/simple' $lock *> (Join-Path $officialRoot 'install.log')
if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $officialRoot 'install.log') -Tail 16; throw 'Pinned export dependencies failed' }
& $python (Join-Path $repoRoot 'eng/yolo26/acquire.py') --temporary $officialRoot --manifest (Join-Path $repoRoot 'docs/validation/v4.0.1/yolo26-upstream-preflight.json') *> (Join-Path $officialRoot 'acquire.log')
if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $officialRoot 'acquire.log') -Tail 16; throw 'Pinned asset acquisition failed' }
& $python (Join-Path $repoRoot 'eng/yolo26/export.py') --temporary $officialRoot --evidence (Join-Path $evidenceRoot 'exports') --manifest (Join-Path $repoRoot 'docs/validation/v4.0.1/yolo26-upstream-preflight.json') *> (Join-Path $officialRoot 'export.log')
$exportExit = $LASTEXITCODE
Get-Content -LiteralPath (Join-Path $officialRoot 'export.log') -Tail 12
if ($exportExit -eq 0) {
    & $python (Join-Path $repoRoot 'eng/yolo26/pytorch_raw_reference.py') --source $officialRoot --fixtures (Join-Path $officialRoot 'cases.raw') --baseline-evidence (Join-Path $evidenceRoot 'exports') --output (Join-Path $evidenceRoot 'direct-pytorch-reference.json') *> (Join-Path $officialRoot 'direct-pytorch-reference.log')
    $exportExit = $LASTEXITCODE
    Get-Content -LiteralPath (Join-Path $officialRoot 'direct-pytorch-reference.log') -Tail 8
}
[ordered]@{ schemaVersion=1; version='4.0.1'; status=$(if($exportExit -eq 0){'official-assets-prepared'}else{'failed-export'}); recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o'); temporaryRoot=$officialRoot; requirementsLockSha256=(Get-FileHash -LiteralPath $lock).Hash.ToLowerInvariant(); packageInstallRequiredHashes=$true; newDataDrive='E'; gpuRunExecuted=$false; postPublishValidated=$false } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $evidenceRoot 'asset-preparation.json') -Encoding utf8
exit $exportExit
