[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ExportTemporaryRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [string]$NativeGenerator = 'Visual Studio 18 2026'
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$exportRoot = (Resolve-Path -LiteralPath $ExportTemporaryRoot).Path
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be a new owned directory.' }
if (-not (Test-Path -LiteralPath (Join-Path $exportRoot 'owner.txt'))) { throw 'Export temporary inputs require an owner marker.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must be outside runtime temporary root.' }
New-Item -ItemType Directory -Path $temporary, $evidence -Force | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$saved = @{}
foreach ($name in @('JYPPX_NATIVE_BRIDGE_PATH','JYPPX_TENSORRT_ROOT','JYPPX_CUDA_ROOT','JYPPX_TEST_REPOSITORY_ROOT','TEMP','TMP')) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$failure = $null
$report = [ordered]@{ schemaVersion = 1; recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o'); status = 'failed'; canPromoteReleaseGate = $false }
function Invoke-ToolsChecked {
    param([string]$Executable, [string[]]$Arguments, [string]$Log)
    & $Executable @Arguments *> (Join-Path $temporary $Log)
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary $Log) -Tail 25 | Write-Host; throw "$Executable failed (exit $LASTEXITCODE); $Log." }
}
try {
    $env:TEMP = $temporary
    $env:TMP = $temporary
    $env:JYPPX_TEST_REPOSITORY_ROOT = $repository
    $config = Join-Path $temporary 'NuGet.Config'
    '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>' | Set-Content -LiteralPath $config -Encoding utf8
    $native = Join-Path $temporary 'native'
    Invoke-ToolsChecked 'cmake' @('-S',$repository,'-B',$native,'-G',$NativeGenerator,'-A','x64',
        '-DJYPPX_ENABLE_TENSORRT_BINDINGS=ON','-DJYPPX_ENABLE_CUDA_BINDINGS=ON','-DJYPPX_TENSORRT_LINE=10','-DJYPPX_CUDA_VERSION=12.9',
        "-DTensorRT_ROOT=$TensorRtRoot","-DCUDAToolkit_ROOT=$CudaRoot") 'configure.log'
    Invoke-ToolsChecked 'cmake' @('--build',$native,'--config','Release','--target','jyppxtrtbridge','--parallel','4') 'native.log'
    $env:JYPPX_NATIVE_BRIDGE_PATH = Join-Path $native 'bin/Release/jyppxtrtbridge.dll'
    $env:JYPPX_TENSORRT_ROOT = $TensorRtRoot
    $env:JYPPX_CUDA_ROOT = $CudaRoot
    $managed = Join-Path $temporary 'managed'
    $root = Join-Path $exportRoot 'onnx'
    Invoke-ToolsChecked 'dotnet' @('run','--project',(Join-Path $repository 'smoke/Yolo26ContractSmokeRunner/Yolo26ContractSmokeRunner.csproj'),
        '-c','Release','--artifacts-path',$managed,"-p:RestoreConfigFile=$config",'--',$root,(Join-Path $evidence 'real-onnx-inspection.json')) 'inspection.log'
    Invoke-ToolsChecked 'dotnet' @('test',(Join-Path $repository 'tests/JYPPX.ProjectQuality.Tests/JYPPX.ProjectQuality.Tests.csproj'),
        '-c','Release','--artifacts-path',$managed,"-p:RestoreConfigFile=$config",'--filter',
        'FullyQualifiedName~EngineArtifactCacheTests|FullyQualifiedName~Yolo26OnnxInspectorTests',
        '--results-directory',$evidence,'--logger','trx;LogFileName=inspector-cache-tests.trx') 'tests.log'
    Invoke-ToolsChecked 'dotnet' @('run','--project',(Join-Path $repository 'smoke/EngineCacheSmokeRunner/EngineCacheSmokeRunner.csproj'),
        '-c','Release','--artifacts-path',$managed,"-p:RestoreConfigFile=$config",'--',(Join-Path $temporary 'process-cache'),
        (Join-Path $evidence 'cache-cross-process.json')) 'cache-processes.log'
    Invoke-ToolsChecked 'dotnet' @('run','--project',(Join-Path $repository 'smoke/Yolo26BuildSmokeRunner/Yolo26BuildSmokeRunner.csproj'),
        '-c','Release','--artifacts-path',$managed,"-p:RestoreConfigFile=$config",'--',$root,(Join-Path $temporary 'engines'),
        (Join-Path $evidence 'managed-seven-runtime.json')) 'runtime.log'
    $runtime = Get-Content -LiteralPath (Join-Path $evidence 'managed-seven-runtime.json') -Raw | ConvertFrom-Json
    if ($runtime.status -ne 'passed' -or @($runtime.tasks).Count -ne 7 -or @($runtime.tasks | Where-Object accuracyValidated -NE $true).Count) { throw 'Seven-task Tools runtime did not pass.' }
    $report.status = 'passed'
    $report.nativeBridgeSha256 = (Get-FileHash -LiteralPath $env:JYPPX_NATIVE_BRIDGE_PATH).Hash.ToLowerInvariant()
} catch {
    $failure = $_.Exception.Message
    $report.failure = $failure
} finally {
    foreach ($entry in $saved.GetEnumerator()) { [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value) }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType -or
        (Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Temporary path/ownership changed; refusing cleanup.' }
    Remove-Item -LiteralPath $temporary -Recurse
    $report.temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
    $report.exportInputsPreservedForNextStage = $true
    $report | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $evidence 'tools-runtime-and-cleanup.json') -Encoding utf8
}
if ($failure) { throw $failure }
