[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$TemporaryRoot,
    [Parameter(Mandatory=$true)][string]$Version,
    [Parameter(Mandatory=$true)][string]$WindowsBridgeAssets,
    [Parameter(Mandatory=$true)][string]$ReferencePackageCache,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory,
    [switch]$StableReleaseValidation
)
$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'Candidate temporary directory must be new.' }
if ($Version -notmatch '^4\.0\.1-dev\.\d{8}\.\d+$' -and -not ($StableReleaseValidation -and $Version -ceq '4.0.1')) {
    throw 'Use a local development candidate version, or explicitly request stable 4.0.1 package validation.'
}
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must survive candidate cleanup.' }
$bridgeAssets=[IO.Path]::GetFullPath($WindowsBridgeAssets)
if (-not (Test-Path -LiteralPath (Join-Path $bridgeAssets 'runtimes/win-x64/native/jyppxtrtbridge.dll'))) {
    throw 'WindowsBridgeAssets must contain runtimes/win-x64/native/jyppxtrtbridge.dll; a flat native directory is not a NuGet runtime layout.'
}
New-Item -ItemType Directory -Path $temporary,$evidence -Force | Out-Null
$owner = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $owner
$snapshot = Join-Path $temporary 'source'
$feed = Join-Path $temporary 'feed'
$sdkFeed = Join-Path $temporary 'sdk-feed'
New-Item -ItemType Directory -Path $snapshot,$feed,$sdkFeed | Out-Null
$paths = @('src/JYPPX.Shared','src/JYPPX.CudaSharp','src/JYPPX.TensorRtSharp','src/JYPPX.TensorRtSharp.Tools',
    'pack/JYPPX.TensorRT.CSharp.API','pack/JYPPX.TensorRT.CSharp.API.Tools','pack/runtime-split/Directory.Build.props',
    'pack/runtime-split/Directory.Build.targets','pack/runtime-split/win-x64-trt10.11-cuda12.9-cudnn9.22-bridge',
    'Directory.Build.props','Directory.Build.targets','global.json','README.md','nuget/logo.jpg')
$files = @(& git -C $repository ls-files -- @paths) + @(& git -C $repository ls-files --others --exclude-standard -- @paths)
$sources = @()
foreach ($relative in ($files | Sort-Object -Unique)) {
    $source = [IO.Path]::GetFullPath((Join-Path $repository $relative))
    if (-not $source.StartsWith($repository + '\', [StringComparison]::OrdinalIgnoreCase) -or (Get-Item -LiteralPath $source).LinkType) { throw 'Source snapshot path/link mismatch.' }
    $destination = Join-Path $snapshot $relative
    New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($destination)) -Force | Out-Null
    Copy-Item -LiteralPath $source -Destination $destination
    # Copied sources retain historical timestamps; keep this live task snapshot
    # current so host temporary-file maintenance does not remove its inputs.
    [IO.File]::SetLastWriteTimeUtc($destination,[DateTime]::UtcNow)
    $sources += [ordered]@{ path=$relative; sha256=(Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant() }
}
foreach ($directory in Get-ChildItem -LiteralPath $ReferencePackageCache -Directory | Where-Object {
    $_.Name -like 'microsoft.netframework.referenceassemblies*' -or $_.Name -in @('microsoft.netcore.app.ref','microsoft.aspnetcore.app.ref') }) {
    foreach ($package in Get-ChildItem -LiteralPath $directory.FullName -Recurse -File -Filter '*.nupkg') {
        Copy-Item -LiteralPath $package.FullName -Destination $sdkFeed
    }
}
$configuration = Join-Path $temporary 'CandidateFeeds.Config'
$escapedFeed = [Security.SecurityElement]::Escape($feed)
$escapedSdkFeed = [Security.SecurityElement]::Escape($sdkFeed)
"<configuration><packageSources><clear/><add key='candidate' value='$escapedFeed'/><add key='sdk' value='$escapedSdkFeed'/></packageSources></configuration>" |
    Set-Content -LiteralPath $configuration -Encoding utf8
$saved = @{}
foreach ($name in @('TEMP','TMP','NUGET_PACKAGES')) { $saved[$name]=[Environment]::GetEnvironmentVariable($name) }
$report = [ordered]@{ schemaVersion=1; version=$Version; status='pending'; temporary=$temporary; owner=$owner;
    sourceCommit=(& git -C $repository rev-parse HEAD); sourceFiles=$sources; published=$false; releaseGatesPromoted=$false }
function Invoke-CandidatePack([string]$Project, [string]$Name, [string[]]$ExtraArguments = @()) {
    & dotnet pack (Join-Path $snapshot $Project) -c Release -o $feed "-p:JYPPXPackageVersion=$Version" "-p:RestoreConfigFile=$configuration" `
        -p:UseSharedCompilation=false @ExtraArguments *> (Join-Path $temporary ($Name + '.log'))
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary ($Name + '.log')) -Tail 20 | Write-Host; throw "Candidate $Name failed." }
}
try {
    $env:TEMP=$temporary; $env:TMP=$temporary; $env:NUGET_PACKAGES=Join-Path $temporary 'packages'
    Invoke-CandidatePack 'pack/JYPPX.TensorRT.CSharp.API/JYPPX.TensorRT.CSharp.API.csproj' 'core-pack'
    Invoke-CandidatePack 'pack/JYPPX.TensorRT.CSharp.API.Tools/JYPPX.TensorRT.CSharp.API.Tools.csproj' 'tools-pack' @('-p:JYPPXSuppressMissingXmlDocs=false','-p:TreatWarningsAsErrors=true')
    Invoke-CandidatePack 'pack/runtime-split/win-x64-trt10.11-cuda12.9-cudnn9.22-bridge/JYPPX.TensorRT.CSharp.API.Runtime.win-x64.trt10.11.cuda12.9.cudnn9.22.Bridge.csproj' 'windows-bridge-pack' @("-p:JYPPXRuntimeAssetsDir=$([IO.Path]::GetFullPath($WindowsBridgeAssets))")
    & (Join-Path $PSScriptRoot 'Test-ToolsPackageContent.ps1') -PackagePath (Join-Path $feed "JYPPX.TensorRT.CSharp.API.Tools.$Version.nupkg") -ExpectedVersion $Version
    $report.status='passed'
    $report.packages=@(Get-ChildItem -LiteralPath $feed -File | ForEach-Object { [ordered]@{name=$_.Name;sizeBytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()} })
} catch { $report.status='failed'; $report.failure=$_.Exception.Message; throw }
finally {
    foreach ($entry in $saved.GetEnumerator()) { [Environment]::SetEnvironmentVariable($entry.Key,$entry.Value) }
    $report.recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o')
    $report.retainedForIsolatedConsumers=$true
    $report | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $evidence 'candidate-build.json') -Encoding utf8
}
