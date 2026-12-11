[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PythonPath,
    [Parameter(Mandatory = $true)][string]$UvPath,
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [switch]$ParseOnly
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be a new task-owned directory.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Evidence must be outside TemporaryRoot.'
}
if (-not $IsWindows) { throw 'This frozen exporter environment currently targets Windows x64 Python 3.12.' }
New-Item -ItemType Directory -Path $temporary, $evidence -Force | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$protected = @(Get-ChildItem -LiteralPath (Join-Path $repository 'docs/articles/zh-cn/02-samples') -File | Where-Object Name -Like '*副本.md' |
    ForEach-Object { @{ path = $_.FullName; sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash } })
$saved = @{}
foreach ($name in @('TEMP','TMP','UV_CACHE_DIR','UV_NATIVE_TLS','PYTHONDONTWRITEBYTECODE','YOLO_CONFIG_DIR','MPLCONFIGDIR','YOLO_AUTOINSTALL')) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$report = [ordered]@{ schemaVersion = 1; recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o'); status = 'failed';
    temporaryRoot = $temporary; protectedCopyCount = $protected.Count; canCreateReleaseTag = $false }
$failure = $null
function Invoke-ExportChecked {
    param([string]$Executable, [string[]]$Arguments, [string]$Log)
    & $Executable @Arguments *> (Join-Path $temporary $Log)
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary $Log) -Tail 20 | Write-Host; throw "$Executable failed (exit $LASTEXITCODE), $Log." }
}
try {
    $env:TEMP = $temporary
    $env:TMP = $temporary
    $env:UV_CACHE_DIR = Join-Path $temporary 'uv-cache'
    $env:UV_NATIVE_TLS = 'true'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:YOLO_CONFIG_DIR = Join-Path $temporary 'ultralytics-config'
    $env:MPLCONFIGDIR = Join-Path $temporary 'matplotlib'
    $env:YOLO_AUTOINSTALL = 'false'
    New-Item -ItemType Directory -Path (Join-Path $env:YOLO_CONFIG_DIR 'Ultralytics'), $env:MPLCONFIGDIR -Force | Out-Null
    Invoke-ExportChecked $PythonPath @('-c','import sys; assert sys.version_info[:3] == (3,12,13)') 'python-version.log'
    Invoke-ExportChecked $UvPath @('venv','--python',$PythonPath,(Join-Path $temporary 'venv')) 'venv.log'
    $python = Join-Path $temporary 'venv/Scripts/python.exe'
    Invoke-ExportChecked $UvPath @('pip','sync','--python',$python,'--require-hashes','--index-url','https://pypi.org/simple',
        (Join-Path $PSScriptRoot 'yolo26/requirements-win-x64-py312.lock')) 'install.log'
    $wheel = Join-Path $TensorRtRoot 'python/tensorrt-10.11.0.33-cp312-none-win_amd64.whl'
    Invoke-ExportChecked $UvPath @('pip','install','--python',$python,'--no-deps',$wheel) 'install-trt.log'
    Invoke-ExportChecked $python @((Join-Path $PSScriptRoot 'yolo26/acquire.py'),'--temporary',$temporary,'--manifest',
        (Join-Path $repository 'docs/validation/v4.0.1/yolo26-upstream-preflight.json')) 'acquire.log'
    Invoke-ExportChecked $python @('-m','unittest','discover','-s',(Join-Path $PSScriptRoot 'yolo26'),'-p','test_*.py','-v') 'python-tests.log'
    Copy-Item -LiteralPath (Join-Path $temporary 'python-tests.log') -Destination (Join-Path $evidence 'python-tests.txt')
    Invoke-ExportChecked $python @((Join-Path $PSScriptRoot 'yolo26/export.py'),'--temporary',$temporary,'--evidence',$evidence,
        '--manifest',(Join-Path $repository 'docs/validation/v4.0.1/yolo26-upstream-preflight.json')) 'export.log'
    $trtArguments = @((Join-Path $PSScriptRoot 'yolo26/trt_preflight.py'),'--temporary',$temporary,'--evidence',$evidence,
        '--tensorrt-root',$TensorRtRoot,'--cuda-root',$CudaRoot)
    if ($ParseOnly) { $trtArguments += '--parse-only' }
    Invoke-ExportChecked $python $trtArguments 'tensorrt.log'
    Invoke-ExportChecked $python @((Join-Path $PSScriptRoot 'yolo26/matrix.py'),'--evidence',$evidence) 'matrix.log'
    $report.status = if ($ParseOnly) { 'parser-only' } else { 'passed' }
    $report.tensorRtWheelSha256 = (Get-FileHash -LiteralPath $wheel).Hash.ToLowerInvariant()
} catch {
    $failure = $_.Exception.Message
    $report.failure = $failure
} finally {
    foreach ($file in $protected) {
        if ((Get-FileHash -LiteralPath $file.path).Hash -ne $file.sha256) { throw "Protected file changed: $($file.path)" }
    }
    $report.protectedCopiesUnchanged = $true
    if ((Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Temporary ownership marker changed; refusing cleanup.' }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType) {
        throw 'Unexpected absolute temporary path; refusing cleanup.'
    }
    $report.temporaryFileCount = @(Get-ChildItem -LiteralPath $temporary -Recurse -File -Force).Count
    Remove-Item -LiteralPath $temporary -Recurse
    $report.temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
    foreach ($entry in $saved.GetEnumerator()) { [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value) }
    $report.gitStatus = @(git -C $repository status --short)
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $evidence 'validation-and-cleanup.json') -Encoding utf8
}
if ($failure) { throw $failure }
Write-Output "YOLO26 export preflight: $($report.status); owned temporary directory removed. Release gates remain pending."
