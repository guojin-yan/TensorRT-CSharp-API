[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BridgePath,
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [string]$RepositoryRoot = (Split-Path $PSScriptRoot -Parent)
)

$ErrorActionPreference = 'Stop'
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be a new task-owned directory.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must be outside TemporaryRoot.' }
New-Item -ItemType Directory -Path $temporary | Out-Null
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$savedEnvironment = @{}
foreach ($name in @('JYPPX_NATIVE_BRIDGE_PATH', 'JYPPX_TENSORRT_ROOT', 'JYPPX_CUDA_ROOT')) { $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name) }
try {
    $env:JYPPX_NATIVE_BRIDGE_PATH = (Resolve-Path -LiteralPath $BridgePath).Path
    $env:JYPPX_TENSORRT_ROOT = (Resolve-Path -LiteralPath $TensorRtRoot).Path
    $env:JYPPX_CUDA_ROOT = (Resolve-Path -LiteralPath $CudaRoot).Path
    $config = Join-Path $temporary 'NuGet.Config'
    '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>' |
        Set-Content -LiteralPath $config -Encoding utf8
    $project = Join-Path $RepositoryRoot 'smoke/TensorIoSmokeRunner/TensorIoSmokeRunner.csproj'
    $artifacts = Join-Path $temporary 'managed'
    $numericPath = Join-Path $evidence 'tensor-io-reuse.json'
    & dotnet run --project $project -c Release --artifacts-path $artifacts "-p:RestoreConfigFile=$config" -- --numeric --report $numericPath *> (Join-Path $temporary 'numeric.log')
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary 'numeric.log') -Tail 20 | Write-Host; throw 'Tensor I/O numeric GPU regression failed.' }
    $allocatorPath = Join-Path $evidence 'dynamic-output-preflight.json'
    & dotnet run --project $project -c Release --no-build --no-restore --artifacts-path $artifacts -- --allocator-preflight --report $allocatorPath *> (Join-Path $temporary 'allocator.log')
    if ($LASTEXITCODE -ne 0 -or (Get-Content -LiteralPath $allocatorPath -Raw | ConvertFrom-Json).status -eq 'blocked') {
        Get-Content -LiteralPath (Join-Path $temporary 'allocator.log') -Tail 20 | Write-Host
        throw 'Data-dependent output callback preflight failed.'
    }
} finally {
    foreach ($name in $savedEnvironment.Keys) { [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name]) }
    if ((Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Ownership marker changed; refusing cleanup.' }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType) { throw 'Unexpected temporary path; refusing cleanup.' }
    Remove-Item -LiteralPath $temporary -Recurse
}
Write-Output 'Pinned and numeric GPU regressions passed; allocator callbacks exercised with readback gate pending. Temporary build files removed.'
