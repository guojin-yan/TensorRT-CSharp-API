[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BridgePackagePath,
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$OutputPath,
    [string]$CorePackageVersion = '4.0.1-dev.20261207.1',
    [string]$BridgePackageVersion = '4.0.0',
    [switch]$IncludeDynamicOutputs,
    [string]$RepositoryRoot = (Split-Path $PSScriptRoot -Parent)
)

$ErrorActionPreference = 'Stop'
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$output = [IO.Path]::GetFullPath($OutputPath)
$repository = (Resolve-Path -LiteralPath $RepositoryRoot).Path
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be a new task-owned directory.' }
if ($output.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must be outside TemporaryRoot.' }
$bridgePackage = (Resolve-Path -LiteralPath $BridgePackagePath).Path
New-Item -ItemType Directory -Path $temporary | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$savedEnvironment = @{}
foreach ($name in @('NUGET_PACKAGES', 'JYPPX_NATIVE_BRIDGE_PATH', 'JYPPX_ENABLE_DEVELOPMENT_PROBING', 'JYPPX_TENSORRT_ROOT', 'JYPPX_CUDA_ROOT')) {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
}
$failure = $null
$report = [ordered]@{ schemaVersion = 1; recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o'); status = 'failed' }
function Invoke-CheckedDotnet {
    param([string[]]$Arguments, [string]$LogName)
    $log = Join-Path $temporary $LogName
    & dotnet @Arguments *> $log
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath $log -Tail 20 | Write-Host; throw "dotnet $($Arguments[0]) failed (exit $LASTEXITCODE)." }
}
try {
    $snapshot = Join-Path $temporary 'source'
    $feed = Join-Path $temporary 'feed'
    $consumer = Join-Path $temporary 'consumer'
    $cache = Join-Path $temporary 'packages'
    New-Item -ItemType Directory -Path $snapshot,$feed,$consumer,$cache | Out-Null
    $paths = @('src/JYPPX.Shared', 'src/JYPPX.CudaSharp', 'src/JYPPX.TensorRtSharp',
        'pack/JYPPX.TensorRT.CSharp.API', 'Directory.Build.props', 'Directory.Build.targets', 'global.json', 'README.md', 'nuget/logo.jpg')
    $files = @(& git -C $repository ls-files -- @paths) + @(& git -C $repository ls-files --others --exclude-standard -- @paths)
    foreach ($relative in ($files | Sort-Object -Unique)) {
        $source = [IO.Path]::GetFullPath((Join-Path $repository $relative))
        if (-not $source.StartsWith($repository + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Source snapshot path escaped the repository.' }
        $destination = Join-Path $snapshot $relative
        New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($destination)) -Force | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination
    }
    $packConfig = Join-Path $temporary 'pack.NuGet.Config'
    '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>' |
        Set-Content -LiteralPath $packConfig -Encoding utf8
    Copy-Item -LiteralPath $packConfig -Destination (Join-Path $snapshot 'NuGet.Config')
    Invoke-CheckedDotnet -Arguments @('pack', (Join-Path $snapshot 'pack/JYPPX.TensorRT.CSharp.API/JYPPX.TensorRT.CSharp.API.csproj'),
        '-c', 'Release', '-o', $feed, "-p:JYPPXPackageVersion=$CorePackageVersion", "-p:RestoreConfigFile=$packConfig") -LogName 'pack.log'
    $core = Get-Item -LiteralPath (Join-Path $feed "JYPPX.TensorRT.CSharp.API.$CorePackageVersion.nupkg")
    & (Join-Path $repository 'eng/Test-ManagedPackageContent.ps1') -PackagePath $core.FullName -RepositoryRoot $snapshot *> (Join-Path $temporary 'package-content.log')
    if ($LASTEXITCODE -ne 0) { throw 'Managed package content gate failed.' }
    & (Join-Path $repository 'eng/Test-PublicApiDocumentation.ps1') -RepositoryRoot $snapshot *> (Join-Path $temporary 'api-documentation.log')
    if ($LASTEXITCODE -ne 0) { throw 'Public API compiler documentation gate failed.' }
    & (Join-Path $repository 'eng/Test-PublicApiBilingualDocumentation.ps1') -RepositoryRoot $snapshot -SkipBuild *> (Join-Path $temporary 'api-bilingual.log')
    if ($LASTEXITCODE -ne 0) { throw 'Public API bilingual documentation gate failed.' }
    Copy-Item -LiteralPath $bridgePackage -Destination $feed
    Copy-Item -LiteralPath (Join-Path $repository 'tests/fixtures/package-consumers/TensorIo.PackageConsumer/TensorIo.PackageConsumer.csproj') -Destination $consumer
    Get-ChildItem -LiteralPath (Join-Path $repository 'smoke/TensorIoSmokeRunner') -Filter '*.cs' -File | Copy-Item -Destination $consumer
    $config = Join-Path $consumer 'NuGet.Config'
    $escapedFeed = [Security.SecurityElement]::Escape($feed)
    "<configuration><packageSources><clear/><add key=`"local`" value=`"$escapedFeed`"/></packageSources></configuration>" | Set-Content -LiteralPath $config -Encoding utf8
    $project = Join-Path $consumer 'TensorIo.PackageConsumer.csproj'
    $env:NUGET_PACKAGES = $cache
    $env:JYPPX_NATIVE_BRIDGE_PATH = $null
    $env:JYPPX_ENABLE_DEVELOPMENT_PROBING = '0'
    $env:JYPPX_TENSORRT_ROOT = (Resolve-Path -LiteralPath $TensorRtRoot).Path
    $env:JYPPX_CUDA_ROOT = (Resolve-Path -LiteralPath $CudaRoot).Path
    Invoke-CheckedDotnet -Arguments @('restore', $project, '--configfile', $config, '--packages', $cache,
        "-p:CorePackageVersion=$CorePackageVersion", "-p:BridgePackageVersion=$BridgePackageVersion") -LogName 'restore.log'
    $assets = Get-Content -LiteralPath (Join-Path $consumer 'obj/project.assets.json') -Raw | ConvertFrom-Json
    $libraries = @($assets.libraries.PSObject.Properties)
    if ($libraries.Count -ne 2 -or @($libraries | Where-Object { $_.Value.type -ne 'package' }).Count -ne 0 -or
        @($libraries | Where-Object Name -Match 'Tools').Count -ne 0 -or @($assets.project.restore.sources.PSObject.Properties).Count -ne 1) {
        throw 'Consumer dependencies are not isolated to the core and Bridge packages from one local feed.'
    }
    $runtimeReport = Join-Path $temporary 'runtime.json'
    Invoke-CheckedDotnet -Arguments @('run', '--project', $project, '-c', 'Release', '--no-restore',
        "-p:CorePackageVersion=$CorePackageVersion", "-p:BridgePackageVersion=$BridgePackageVersion", '--', '--numeric', '--report', $runtimeReport) -LogName 'runtime.log'
    $runtime = Get-Content -LiteralPath $runtimeReport -Raw | ConvertFrom-Json
    if ($runtime.status -ne 'passed' -or $runtime.numeric.status -ne 'passed' -or $runtime.numeric.gpuSkipped) { throw 'GPU numeric consumer did not pass.' }
    if ($IncludeDynamicOutputs) {
        $dynamicReport = Join-Path $temporary 'dynamic-runtime.json'
        Invoke-CheckedDotnet -Arguments @('run', '--project', $project, '-c', 'Release', '--no-build', '--no-restore',
            "-p:CorePackageVersion=$CorePackageVersion", "-p:BridgePackageVersion=$BridgePackageVersion", '--', '--dynamic', '--report', $dynamicReport) -LogName 'dynamic-runtime.log'
        $dynamic = Get-Content -LiteralPath $dynamicReport -Raw | ConvertFrom-Json
        if ($dynamic.status -ne 'passed' -or -not $dynamic.nativeOwnedReadbackPassed) { throw 'Native-owned dynamic output package consumer failed.' }
        $report.dynamicOutputs = $dynamic
    }
    $report.status = 'passed'
    $report.corePackage = @{ id = 'JYPPX.TensorRT.CSharp.API'; version = $CorePackageVersion; sha256 = (Get-FileHash -LiteralPath $core.FullName).Hash.ToLowerInvariant() }
    $report.managedPackageContentGate = 'passed-all-15-frameworks'
    $report.compilerDocumentation = Get-Content -LiteralPath (Join-Path $snapshot 'artifacts/api-doc-audit/public-api-documentation-audit.json') -Raw | ConvertFrom-Json
    $report.bilingualDocumentation = Get-Content -LiteralPath (Join-Path $snapshot 'artifacts/api-doc-audit/public-api-bilingual-documentation-audit.json') -Raw | ConvertFrom-Json
    $report.bridgePackage = @{ version = $BridgePackageVersion; sha256 = (Get-FileHash -LiteralPath $bridgePackage).Hash.ToLowerInvariant() }
    $report.dependencies = @($libraries.Name)
    $report.emptyPackageCache = $true
    $report.onlyLocalFeed = $true
    $report.projectReferences = $false
    $report.toolsRequired = $false
    $report.numeric = $runtime.numeric
    $report.pinnedMeasurements = $runtime.measurements
    $report.evidenceBoundary = 'Local candidate core-and-Bridge consumer only; not post-publish or Tools/seven-task evidence.'
} catch {
    $failure = $_.Exception.Message
    $report.failure = $failure
} finally {
    foreach ($name in $savedEnvironment.Keys) { [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name]) }
    if ((Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Ownership marker changed; refusing cleanup.' }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType) { throw 'Unexpected temporary path; refusing cleanup.' }
    Remove-Item -LiteralPath $temporary -Recurse
}
$report.temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($output)) -Force | Out-Null
$report | ConvertTo-Json -Depth 15 | Set-Content -LiteralPath $output -Encoding utf8
if ($failure) { throw $failure }
Write-Output 'Core package numeric GPU consumer passed; isolated feed, Engine data, logs and build intermediates removed.'
