[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [string]$NativeGenerator,
    [string]$RepositoryRoot = (Split-Path $PSScriptRoot -Parent)
)

$ErrorActionPreference = 'Stop'
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be new.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must be outside TemporaryRoot.' }
New-Item -ItemType Directory -Path $temporary | Out-Null
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$saved = @{}
foreach ($name in @('JYPPX_NATIVE_BRIDGE_PATH','JYPPX_TENSORRT_ROOT','JYPPX_CUDA_ROOT','JYPPX_TEST_REPOSITORY_ROOT','JYPPX_RUN_DYNAMIC_OUTPUT_GPU_TESTS','JYPPX_RUN_DYNAMIC_OUTPUT_FAULT_TESTS')) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$report = [ordered]@{ schemaVersion = 1; recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o'); status = 'failed'; injectionKind = 'owner-scoped-native-cuda-call-boundary-test-build' }
$failure = $null
function Invoke-FaultChecked {
    param([string]$Executable, [string[]]$Arguments, [string]$Log)
    & $Executable @Arguments *> (Join-Path $temporary $Log)
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary $Log) -Tail 24 | Write-Host; throw "$Executable failed (exit $LASTEXITCODE)." }
}
try {
    $native = Join-Path $temporary 'native'
    $config = Join-Path $temporary 'NuGet.Config'
    '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>' | Set-Content -LiteralPath $config -Encoding utf8
    $configure = @('-S',$RepositoryRoot,'-B',$native,'-DJYPPX_ENABLE_TENSORRT_BINDINGS=ON','-DJYPPX_ENABLE_CUDA_BINDINGS=ON',
        '-DJYPPX_DYNAMIC_OUTPUT_TEST_HOOKS=ON','-DJYPPX_TENSORRT_LINE=10','-DJYPPX_CUDA_VERSION=12.9',"-DTensorRT_ROOT=$TensorRtRoot","-DCUDAToolkit_ROOT=$CudaRoot")
    if ($NativeGenerator) { $configure += @('-G',$NativeGenerator) }
    if ($IsWindows) { $configure += @('-A','x64') }
    Invoke-FaultChecked 'cmake' $configure 'configure.log'
    Invoke-FaultChecked 'cmake' @('--build',$native,'--config','Release','--target','jyppxtrtbridge','--parallel','4') 'native-build.log'
    $library = if ($IsWindows) { 'jyppxtrtbridge.dll' } else { 'libjyppxtrtbridge.so' }
    $bridges = @(Get-ChildItem -LiteralPath $native -File -Recurse -Filter $library)
    if ($bridges.Count -ne 1) { throw 'Expected one test Bridge.' }
    $env:JYPPX_NATIVE_BRIDGE_PATH = $bridges[0].FullName
    $env:JYPPX_TENSORRT_ROOT = (Resolve-Path -LiteralPath $TensorRtRoot).Path
    $env:JYPPX_CUDA_ROOT = (Resolve-Path -LiteralPath $CudaRoot).Path
    $env:JYPPX_TEST_REPOSITORY_ROOT = $RepositoryRoot
    $env:JYPPX_RUN_DYNAMIC_OUTPUT_GPU_TESTS = '1'
    $env:JYPPX_RUN_DYNAMIC_OUTPUT_FAULT_TESTS = '1'
    $report.testBridgeSha256 = (Get-FileHash -LiteralPath $bridges[0].FullName).Hash.ToLowerInvariant()
    $filter = 'FullyQualifiedName~DynamicOutput|FullyQualifiedName~TypedTensorIoValidationTests|FullyQualifiedName~OutputAllocatorRealRuntimeOwnerTests|FullyQualifiedName~ManagedParserRefitterInferenceFeatureLayoutTests|FullyQualifiedName~PublicApiHandleExposureAuditTests'
    Invoke-FaultChecked 'dotnet' @('test',(Join-Path $RepositoryRoot 'tests/JYPPX.ProjectQuality.Tests/JYPPX.ProjectQuality.Tests.csproj'),
        '-c','Release','--artifacts-path',(Join-Path $temporary 'managed'),"-p:RestoreConfigFile=$config",'--filter',$filter,
        '--logger','trx;LogFileName=dynamic-output-faults.trx','--results-directory',$evidence,'-v','minimal') 'tests.log'
    [xml]$trx = Get-Content -LiteralPath (Join-Path $evidence 'dynamic-output-faults.trx') -Raw
    $counts = $trx.TestRun.ResultSummary.Counters
    if ([int]$counts.failed -ne 0 -or [int]$counts.notExecuted -ne 0) { throw 'Fault/GPU tests failed or were skipped.' }
    $report.passed = [int]$counts.passed
    $report.failed = [int]$counts.failed
    $report.skipped = [int]$counts.notExecuted
    $report.faultCases = @('cudaMalloc-return-code','D2H-return-code','completion-sync-retry-and-caller-lease-retention','detach-sync-retry-and-output-ledger-retention')
    $report.hardwareFaultsTriggered = $false
    $report.status = 'passed'
} catch {
    $failure = $_.Exception.Message
    $report.failure = $failure
} finally {
    foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name,$saved[$name]) }
    if ((Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Ownership marker changed; refusing cleanup.' }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType) { throw 'Unexpected temporary path; refusing cleanup.' }
    Remove-Item -LiteralPath $temporary -Recurse
}
$report.temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $evidence 'dynamic-output-faults.json') -Encoding utf8
if ($failure) { throw $failure }
Write-Output 'Dynamic output CUDA-boundary fault tests passed; test Bridge and intermediate files removed.'
