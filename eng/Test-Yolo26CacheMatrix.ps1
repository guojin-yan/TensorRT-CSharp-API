[CmdletBinding(DefaultParameterSetName = 'FullMatrix')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'FullMatrix')][string]$OnnxDirectory,
    [Parameter(Mandatory = $true, ParameterSetName = 'InitializationOnly')][switch]$InitializationOrderOnly,
    [Parameter(Mandatory = $true)][string]$BridgePath,
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be new.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Evidence must remain outside TemporaryRoot.'
}
$model = $null
if (-not $InitializationOrderOnly) {
    $model = (Resolve-Path -LiteralPath $OnnxDirectory).Path
    if (-not (Test-Path -LiteralPath (Join-Path $model 'detect.e2e.onnx')) -or
        -not (Test-Path -LiteralPath (Join-Path (Split-Path $model -Parent) 'cases.raw'))) {
        throw 'Exported Detect and its raw reference fixtures are required.'
    }
}
New-Item -ItemType Directory -Path $temporary,$evidence -Force | Out-Null
$owner = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $owner
$saved = @{}
foreach ($name in @('TEMP','TMP','NUGET_PACKAGES','NUGET_HTTP_CACHE_PATH','NUGET_PLUGINS_CACHE_PATH','NUGET_SCRATCH',
    'DOTNET_CLI_HOME','JYPPX_NATIVE_BRIDGE_PATH','JYPPX_TENSORRT_ROOT','JYPPX_CUDA_ROOT','JYPPX_ENABLE_DEVELOPMENT_PROBING')) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$failure = $null
$cleanupFailure = $null
try {
    $env:TEMP = $temporary
    $env:TMP = $temporary
    $env:NUGET_PACKAGES = Join-Path $temporary 'packages'
    $env:NUGET_HTTP_CACHE_PATH = Join-Path $temporary 'nuget-http'
    $env:NUGET_PLUGINS_CACHE_PATH = Join-Path $temporary 'nuget-plugins'
    $env:NUGET_SCRATCH = Join-Path $temporary 'nuget-scratch'
    $env:DOTNET_CLI_HOME = Join-Path $temporary 'dotnet-home'
    $env:JYPPX_NATIVE_BRIDGE_PATH = (Resolve-Path -LiteralPath $BridgePath).Path
    $env:JYPPX_TENSORRT_ROOT = (Resolve-Path -LiteralPath $TensorRtRoot).Path
    $env:JYPPX_CUDA_ROOT = (Resolve-Path -LiteralPath $CudaRoot).Path
    $env:JYPPX_ENABLE_DEVELOPMENT_PROBING = '0'
    $config = Join-Path $temporary 'NuGet.Config'
    '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>' |
        Set-Content -LiteralPath $config -Encoding utf8
    $managed = Join-Path $temporary 'managed'
    & dotnet build (Join-Path $repository 'smoke/Yolo26BuildSmokeRunner/Yolo26BuildSmokeRunner.csproj') -c Release `
        --artifacts-path $managed --disable-build-servers -p:UseSharedCompilation=false -nr:false `
        -p:JYPPXManagedTargetFrameworks=net8.0 -p:NuGetAudit=false `
        "-p:RestoreConfigFile=$config" *> (Join-Path $temporary 'build.log')
    if ($LASTEXITCODE -ne 0) { throw 'Cache matrix build failed.' }
    $runtimeArguments = if ($InitializationOrderOnly) {
        @('--cache-initialization', (Join-Path $temporary 'matrix'), (Join-Path $evidence 'cache-initialization.json'))
    } else {
        @('--cache-matrix', $model, (Join-Path $temporary 'matrix'), (Join-Path $evidence 'real-cache-matrix.json'))
    }
    & dotnet (Join-Path $managed 'bin/Yolo26BuildSmokeRunner/release/Yolo26BuildSmokeRunner.dll') `
        @runtimeArguments *> (Join-Path $temporary 'runtime.log')
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath (Join-Path $temporary 'runtime.log') -Tail 25 | Write-Host
        throw 'Real cache matrix failed; retained JSON identifies the last completed check.'
    }
} catch { $failure = $_.Exception.Message }
finally {
    foreach ($entry in $saved.GetEnumerator()) { [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value) }
    $files = @()
    $bytes = 0
    try {
        if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or
            (Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $owner -or
            (Get-Item -LiteralPath $temporary).LinkType -or
            @((Get-ChildItem -LiteralPath $temporary -Recurse -Force) | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) {
            throw 'Temporary absolute path/ownership/link check failed; refusing cleanup.'
        }
        $files = @(Get-ChildItem -LiteralPath $temporary -Recurse -File -Force)
        $bytes = ($files | Measure-Object Length -Sum).Sum
        # Keep the ownership marker available if removing any child fails.
        foreach ($child in Get-ChildItem -LiteralPath $temporary -Force | Where-Object Name -NE 'owner.txt') {
            Remove-Item -LiteralPath $child.FullName -Recurse
        }
        Remove-Item -LiteralPath (Join-Path $temporary 'owner.txt')
        Remove-Item -LiteralPath $temporary
    }
    catch { $cleanupFailure = $_.Exception.Message }
    $cleanupName = if ($InitializationOrderOnly) { 'cache-initialization-cleanup.json' } else { 'cache-matrix-cleanup.json' }
    [ordered]@{ recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o'); temporary = $temporary;
        mode = $PSCmdlet.ParameterSetName;
        fileCount = $files.Count; bytes = $bytes; removed = -not (Test-Path -LiteralPath $temporary);
        status = $(if ($failure -or $cleanupFailure) { 'failed' } else { 'passed' }); failure = $failure;
        cleanupFailure = $cleanupFailure; releaseGatesPromoted = $false } |
        ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $evidence $cleanupName) -Encoding utf8
}
if ($failure) { throw $failure }
if ($cleanupFailure) { throw $cleanupFailure }
