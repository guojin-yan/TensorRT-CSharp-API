[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ManagedArtifactsPath,
    [Parameter(Mandatory=$true)][string]$TemporaryRoot,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory,
    [string]$DocfxPath = 'docfx'
)
$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $temporary) { throw 'Documentation temporary directory must be new.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must survive cleanup.' }
$assemblies = @()
foreach ($name in @('JYPPX.Shared','JYPPX.CudaSharp','JYPPX.TensorRtSharp','JYPPX.TensorRtSharp.Tools')) {
    $configuration = if ($name -eq 'JYPPX.TensorRtSharp.Tools') { 'release' } else { 'release_net8.0' }
    $directory = Join-Path ([IO.Path]::GetFullPath($ManagedArtifactsPath)) "bin/$name/$configuration"
    $dll = Join-Path $directory ($name + '.dll')
    $xml = Join-Path $directory ($name + '.xml')
    if (-not (Test-Path -LiteralPath $dll) -or -not (Test-Path -LiteralPath $xml)) { throw "Missing compiled API documentation: $name" }
    [xml]$document = Get-Content -LiteralPath $xml -Raw
    $members = @($document.doc.members.member)
    if (@($members | Where-Object { [string]::IsNullOrWhiteSpace([string]$_.summary) -and -not $_.SelectSingleNode('inheritdoc') }).Count) { throw "An XML summary is empty: $name" }
    $assemblies += [ordered]@{ name=$name; directory=$directory; dllSha256=(Get-FileHash -LiteralPath $dll).Hash.ToLowerInvariant();
        xmlSha256=(Get-FileHash -LiteralPath $xml).Hash.ToLowerInvariant(); documentedMembers=$members.Count }
}
New-Item -ItemType Directory -Path $temporary,$evidence -Force | Out-Null
$owner = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $owner
$failure = $null
$report = [ordered]@{ schemaVersion=1; status='pending'; scope='Compiled net8 Core/CUDA/Shared/Tools XML and local DocFX site';
    assemblies=$assemblies; published=$false; releaseGatesPromoted=$false }
try {
    $configuration = Get-Content -LiteralPath (Join-Path $repository 'docs/docfx.json') -Raw | ConvertFrom-Json -AsHashtable
    # Assembly metadata consumes the audited DLL/XML pairs without creating source-tree obj/bin.
    $apiInputs = Join-Path $temporary 'assemblies'
    New-Item -ItemType Directory -Path $apiInputs | Out-Null
    foreach ($assembly in $assemblies) {
        foreach ($extension in @('.dll','.xml')) { Copy-Item -LiteralPath (Join-Path $assembly.directory ($assembly.name + $extension)) -Destination $apiInputs }
    }
    $configuration.metadata = @(@{ src=@(@{src=$apiInputs; files=@('*.dll')}); dest='api'; disableGitFeatures=$true })
    # DocFX resolves article links relative to the config directory. Stage source
    # documents alongside generated API YAML; original docs/api remains untouched.
    # Preserve docs/../eng link geometry inside the owned temporary root.
    $documentSource = Join-Path $temporary 'docs'
    $engineeringSource = Join-Path $temporary 'eng'
    New-Item -ItemType Directory -Path $documentSource,$engineeringSource | Out-Null
    foreach ($name in @('index.md','toc.yml','nuget-trusted-publishing.md','releases','articles','images','validation')) {
        Copy-Item -LiteralPath (Join-Path $repository ('docs/' + $name)) -Destination $documentSource -Recurse
    }
    Copy-Item -LiteralPath (Join-Path $repository 'eng/Test-V401PublicApiCompatibility.ps1') -Destination $engineeringSource
    foreach ($entry in $configuration.build.content) { $entry.exclude=@('**/*副本.md') }
    $configuration.build.output = Join-Path $temporary 'site'
    $configuration.build.disableGitFeatures = $true
    $config = Join-Path $documentSource 'docfx.json'
    $configuration | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $config -Encoding utf8
    & $DocfxPath metadata $config --warningsAsErrors --log (Join-Path $temporary 'metadata.json') *> (Join-Path $temporary 'metadata.log')
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary 'metadata.log') -Tail 25 | Write-Host; throw 'DocFX metadata failed.' }
    & $DocfxPath build $config --warningsAsErrors --maxParallelism 4 --log (Join-Path $temporary 'build.json') *> (Join-Path $temporary 'build.log')
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary 'build.log') -Tail 35 | Write-Host; throw 'DocFX site validation failed.' }
    $report.siteFileCount = @(Get-ChildItem -LiteralPath (Join-Path $temporary 'site') -Recurse -File).Count
    foreach ($relative in @('api/JYPPX.TensorRtSharp.Tools.Models.Yolo26.Yolo26Session.html',
        'articles/zh-cn/04-api/api-008-v401-tensors-and-yolo26.html',
        'articles/en/04-api/api-008-v401-tensors-and-yolo26.html','releases/4.0.1.html','releases/4.0.1-unreleased.html')) {
        if (-not (Test-Path -LiteralPath (Join-Path $temporary ('site/' + $relative)))) { throw "Expected documentation page missing: $relative" }
    }
    $report.status = 'passed'
} catch { $failure=$_.Exception.Message; $report.status='failed'; $report.failure=$failure }
finally {
    foreach ($name in @('metadata.json','build.json')) {
        $path=Join-Path $temporary $name
        if (Test-Path -LiteralPath $path) { Copy-Item -LiteralPath $path -Destination (Join-Path $evidence ('docfx-' + $name)) }
    }
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType -or
        (Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $owner -or
        @(Get-ChildItem -LiteralPath $temporary -Recurse -Force | Where-Object LinkType).Count) { throw 'Documentation cleanup ownership/path mismatch.' }
    foreach ($entry in Get-ChildItem -LiteralPath $temporary -Force | Where-Object Name -NE 'owner.txt') { Remove-Item -LiteralPath $entry.FullName -Recurse }
    Remove-Item -LiteralPath (Join-Path $temporary 'owner.txt')
    Remove-Item -LiteralPath $temporary
    $report.temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
    $report.recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
    $report | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $evidence 'documentation-and-cleanup.json') -Encoding utf8
}
if ($failure) { throw $failure }
