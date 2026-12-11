[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PackagePath,
    [Parameter(Mandatory = $true)][string]$ExpectedVersion
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $PackagePath).Path)
try {
    $names = @($archive.Entries.FullName)
    $nuspec = @($archive.Entries | Where-Object FullName -Like '*.nuspec')
    if ($nuspec.Count -ne 1) { throw 'Tools package must contain exactly one nuspec.' }
    $reader = [IO.StreamReader]::new($nuspec[0].Open())
    try { [xml]$metadata = $reader.ReadToEnd() } finally { $reader.Dispose() }
    if ($metadata.package.metadata.id -ne 'JYPPX.TensorRT.CSharp.API.Tools' -or $metadata.package.metadata.version -ne $ExpectedVersion) {
        throw 'Tools package ID/version mismatch.'
    }
    $dependencies = @($metadata.package.metadata.dependencies.group.dependency)
    if ($dependencies.Count -ne 1 -or $dependencies[0].id -ne 'JYPPX.TensorRT.CSharp.API' -or $dependencies[0].version -ne "[$ExpectedVersion]") {
        throw 'Tools must depend only on the exact matching managed core package.'
    }
    foreach ($required in @('README.md','lib/net8.0/JYPPX.TensorRtSharp.Tools.dll','lib/net8.0/JYPPX.TensorRtSharp.Tools.xml')) {
        if ($names -notcontains $required) { throw "Missing Tools asset: $required" }
    }
    foreach ($entry in $names) {
        if ($entry -match '(?i)\.(pt|onnx|engine|plan|jpg|jpeg|png|py|so|exe)$' -or
            ($entry.EndsWith('.dll') -and $entry -ne 'lib/net8.0/JYPPX.TensorRtSharp.Tools.dll')) {
            throw "Unexpected model, image, Python, native or extra assembly in Tools package: $entry"
        }
    }
} finally { $archive.Dispose() }
$symbols = [IO.Path]::ChangeExtension((Resolve-Path -LiteralPath $PackagePath).Path, '.snupkg')
if (-not (Test-Path -LiteralPath $symbols)) { throw 'Tools symbol package is missing.' }
$symbolArchive = [IO.Compression.ZipFile]::OpenRead($symbols)
try {
    if (@($symbolArchive.Entries.FullName) -notcontains 'lib/net8.0/JYPPX.TensorRtSharp.Tools.pdb') { throw 'Tools snupkg has no portable PDB.' }
} finally { $symbolArchive.Dispose() }
Write-Output 'Tools package identity, exact core dependency, XML/README and symbols passed.'
