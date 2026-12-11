[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [string]$NativeGenerator,
    [switch]$IncludePackageConsumer,
    [string]$CandidateVersion = '4.0.1-dev.20261207.2',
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
foreach ($name in @('JYPPX_NATIVE_BRIDGE_PATH','JYPPX_TENSORRT_ROOT','JYPPX_CUDA_ROOT')) { $saved[$name] = [Environment]::GetEnvironmentVariable($name) }
$report = [ordered]@{ schemaVersion = 1; recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o'); status = 'failed' }
$failure = $null
function Invoke-DynamicChecked {
    param([string]$Executable, [string[]]$Arguments, [string]$Log)
    & $Executable @Arguments *> (Join-Path $temporary $Log)
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary $Log) -Tail 20 | Write-Host; throw "$Executable failed (exit $LASTEXITCODE)." }
}
try {
    $native = Join-Path $temporary 'native'
    $config = Join-Path $temporary 'NuGet.Config'
    '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>' | Set-Content -LiteralPath $config -Encoding utf8
    $configure = @('-S', $RepositoryRoot, '-B', $native, '-DJYPPX_ENABLE_TENSORRT_BINDINGS=ON', '-DJYPPX_ENABLE_CUDA_BINDINGS=ON', '-DJYPPX_TENSORRT_LINE=10', '-DJYPPX_CUDA_VERSION=12.9', "-DTensorRT_ROOT=$TensorRtRoot", "-DCUDAToolkit_ROOT=$CudaRoot")
    if ($NativeGenerator) { $configure += @('-G', $NativeGenerator) }
    if ($IsWindows) { $configure += @('-A','x64') }
    Invoke-DynamicChecked 'cmake' $configure 'native-configure.log'
    Invoke-DynamicChecked 'cmake' @('--build', $native, '--config', 'Release', '--target', 'jyppxtrtbridge', '--parallel', '4') 'native-build.log'
    $libraryName = if ($IsWindows) { 'jyppxtrtbridge.dll' } else { 'libjyppxtrtbridge.so' }
    $bridge = @(Get-ChildItem -LiteralPath $native -File -Recurse -Filter $libraryName)
    if ($bridge.Count -ne 1) { throw 'Expected one compiled Bridge library.' }
    $bridge = $bridge[0].FullName
    $env:JYPPX_NATIVE_BRIDGE_PATH = $bridge
    $env:JYPPX_TENSORRT_ROOT = (Resolve-Path -LiteralPath $TensorRtRoot).Path
    $env:JYPPX_CUDA_ROOT = (Resolve-Path -LiteralPath $CudaRoot).Path
    $inspectionHandle = [Runtime.InteropServices.NativeLibrary]::Load($bridge)
    try {
        $testExport = [IntPtr]::Zero
        if ([Runtime.InteropServices.NativeLibrary]::TryGetExport($inspectionHandle, 'jyppx_trt10_output_allocator_owner_set_readback_test_fault', [ref]$testExport)) {
            throw 'Production validation refuses a Bridge containing dynamic-output fault injection exports.'
        }
        $report.testHooksAbsent = $true
    } finally { [Runtime.InteropServices.NativeLibrary]::Free($inspectionHandle) }
    $project = Join-Path $RepositoryRoot 'smoke/TensorIoSmokeRunner/TensorIoSmokeRunner.csproj'
    Invoke-DynamicChecked 'dotnet' @('run','--project',$project,'-c','Release','--artifacts-path',(Join-Path $temporary 'managed'),
        "-p:RestoreConfigFile=$config",'--','--dynamic','--report',(Join-Path $evidence 'dynamic-output-runtime.json')) 'runtime.log'
    $runtime = Get-Content -LiteralPath (Join-Path $evidence 'dynamic-output-runtime.json') -Raw | ConvertFrom-Json
    if ($runtime.status -ne 'passed' -or -not $runtime.nativeOwnedReadbackPassed) { throw 'Dynamic output runtime did not pass.' }
    if ($runtime.callbackCounts.Asynchronous -le 0 -or $runtime.callbackCounts.NondefaultAsyncStreams -le 0) {
        throw 'The runtime did not exercise a real reallocateOutputAsync callback with a nondefault CUDA stream.'
    }
    $report.actualAsyncAllocationCallbacks = $runtime.callbackCounts
    $report.nativeBridge = @{ sha256 = (Get-FileHash -LiteralPath $bridge).Hash.ToLowerInvariant(); sizeBytes = (Get-Item -LiteralPath $bridge).Length }
    $report.nativeCompilerWarningCount = @(Select-String -LiteralPath (Join-Path $temporary 'native-build.log') -Pattern 'warning C[0-9]+:').Count
    $report.runtimeStatus = 'passed'
    if ($IncludePackageConsumer) {
        if (-not $IsWindows) { throw 'This package fixture currently targets the Windows x64 TRT10/CUDA12.9 Bridge.' }
        $assets = Join-Path $temporary 'bridge-assets'
        $assetNative = Join-Path $assets 'runtimes/win-x64/native'
        New-Item -ItemType Directory -Path $assetNative -Force | Out-Null
        Copy-Item -LiteralPath $bridge -Destination $assetNative
        $feed = Join-Path $temporary 'bridge-feed'
        $bridgeProject = Join-Path $RepositoryRoot 'pack/runtime-split/win-x64-trt10.11-cuda12.9-cudnn9.22-bridge/JYPPX.TensorRT.CSharp.API.Runtime.win-x64.trt10.11.cuda12.9.cudnn9.22.Bridge.csproj'
        Invoke-DynamicChecked 'dotnet' @('pack',$bridgeProject,'-c','Release','-o',$feed,'--artifacts-path',(Join-Path $temporary 'bridge-pack'),
            '-p:ArtifactsProjectName=Bridge',"-p:JYPPXPackageVersion=$CandidateVersion","-p:JYPPXRuntimeAssetsDir=$assets","-p:RestoreConfigFile=$config") 'bridge-pack.log'
        $package = Get-ChildItem -LiteralPath $feed -Filter '*.nupkg' -File
        if (@($package).Count -ne 1) { throw 'Expected one local candidate Bridge package.' }
        & (Join-Path $RepositoryRoot 'eng/Test-TensorIoPackageConsumer.ps1') -BridgePackagePath $package.FullName `
            -BridgePackageVersion $CandidateVersion -CorePackageVersion $CandidateVersion -TensorRtRoot $TensorRtRoot -CudaRoot $CudaRoot `
            -TemporaryRoot (Join-Path $temporary 'package-consumer') -OutputPath (Join-Path $evidence 'dynamic-output-package-consumer.json') -IncludeDynamicOutputs
        if ($LASTEXITCODE -ne 0) { throw 'Dynamic output package consumer failed.' }
        $report.packageConsumerStatus = 'passed'
    }
    $report.status = 'passed'
    $report.fullOwnershipGatePassed = $false
} catch {
    $failure = $_.Exception.Message
    $report.failure = $failure
} finally {
    foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) }
    if ((Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Temporary ownership marker changed; refusing cleanup.' }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType) { throw 'Unexpected temporary path; refusing cleanup.' }
    Remove-Item -LiteralPath $temporary -Recurse
}
$report.temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $evidence 'dynamic-output-build.json') -Encoding utf8
if ($failure) { throw $failure }
Write-Output 'Dynamic output source/package validation passed; temporary native, managed, feed, cache and log files removed.'
