[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$CandidateVersion,
    [Parameter(Mandatory = $true)][string]$ExpectedCommit,
    [string]$RepositoryRoot = (Split-Path $PSScriptRoot -Parent),
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
if ($CandidateVersion -cne '4.0.1' -or $ExpectedCommit -cnotmatch '^[0-9a-f]{40}$') {
    throw 'Expected the stable 4.0.1 version and a full lowercase source commit.'
}

$repository = (Resolve-Path -LiteralPath $RepositoryRoot).Path.TrimEnd([IO.Path]::DirectorySeparatorChar)
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $repository 'artifacts/v401-release-readiness'
}
$output = [IO.Path]::GetFullPath($OutputDirectory)
if ($output -eq $repository -or
    -not $output.StartsWith($repository + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
    (Test-Path -LiteralPath $output)) {
    throw 'The readiness output directory must be a new directory inside the repository.'
}

$gateRelativePath = 'docs/validation/v4.0.1/completion-audit/yolo26-release-gate-summary.json'
$gatePath = Join-Path $repository $gateRelativePath
$record = Get-Content -LiteralPath $gatePath -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable -Depth 100
if ($record.schemaVersion -ne 1 -or $record.planId -cne 'tensorrt-csharp-api-4.0.1-yolo26-tools' -or
    $record.implementationAndScopedPreReleaseValidationComplete -ne $true) {
    throw 'The current 4.0.1 release-gate summary is not complete for the recorded pre-release scope.'
}

function Resolve-RepositoryFile([string]$RelativePath) {
    if ([string]::IsNullOrWhiteSpace($RelativePath) -or [IO.Path]::IsPathRooted($RelativePath)) {
        throw "Evidence paths must be nonempty and repository-relative: $RelativePath"
    }
    $path = [IO.Path]::GetFullPath((Join-Path $repository $RelativePath.Replace('/', [IO.Path]::DirectorySeparatorChar)))
    if (-not $path.StartsWith($repository + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Evidence path escapes the repository: $RelativePath"
    }
    $current = $path
    while ($current -ne $repository) {
        $item = Get-Item -LiteralPath $current
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Evidence paths must not traverse links: $RelativePath"
        }
        $current = Split-Path $current -Parent
    }
    $file = Get-Item -LiteralPath $path
    if ($file.PSIsContainer -or $file.Length -le 0 -or $file.Length -gt 16777216) {
        throw "Evidence must be a bounded nonempty file: $RelativePath"
    }
    return $file
}

$manifestRelativePath = [string]$record.productSourceManifest
$manifest = Resolve-RepositoryFile $manifestRelativePath
if ((Get-FileHash -LiteralPath $manifest.FullName -Algorithm SHA256).Hash.ToLowerInvariant() -cne $record.sourceManifestSha256) {
    throw 'The frozen candidate product-source manifest hash changed.'
}
$manifestRecord = Get-Content -LiteralPath $manifest.FullName -Raw -Encoding utf8 | ConvertFrom-Json -Depth 100
$sourceFiles = @($manifestRecord.sourceFiles)
if ($sourceFiles.Count -ne 942) {
    throw "Expected 942 frozen product source files; found $($sourceFiles.Count)."
}
$allowedReleaseSourceChanges = [Collections.Generic.HashSet[string]]::new(
    [string[]]@('README.md', 'pack/JYPPX.TensorRT.CSharp.API.Tools/README.md'),
    [StringComparer]::Ordinal)
$continuityRelativePath = 'docs/validation/v4.0.1/stable-release/source-continuity.json'
$continuityFile = Resolve-RepositoryFile $continuityRelativePath
$continuity = Get-Content -LiteralPath $continuityFile.FullName -Raw -Encoding utf8 | ConvertFrom-Json -Depth 100
if ($continuity.schemaVersion -ne 1 -or $continuity.version -cne $CandidateVersion -or $continuity.status -cne 'passed' -or
    $continuity.productSourceManifest.path -cne $manifestRelativePath -or
    $continuity.productSourceManifest.sha256 -cne $record.sourceManifestSha256) {
    throw 'The stable source-continuity record does not match the frozen product candidate.'
}
$nativeManifestRelativePath = [string]$continuity.nativeSourceManifest.path
$nativeManifest = Resolve-RepositoryFile $nativeManifestRelativePath
if ((Get-FileHash -LiteralPath $nativeManifest.FullName -Algorithm SHA256).Hash.ToLowerInvariant() -cne $continuity.nativeSourceManifest.sha256) {
    throw 'The frozen native source manifest changed.'
}
$nativeRecord = Get-Content -LiteralPath $nativeManifest.FullName -Raw -Encoding utf8 | ConvertFrom-Json -Depth 100
$nativeSourceFiles = @($nativeRecord.sourceFiles)
if ($nativeRecord.status -cne 'passed' -or $nativeSourceFiles.Count -ne 425 -or
    $continuity.productSourceFiles -ne 942 -or $continuity.nativeSourceFiles -ne 425) {
    throw 'Expected the recorded 942 product and 425 native source inputs.'
}
$continuityByPath = [Collections.Generic.Dictionary[string,object]]::new([StringComparer]::Ordinal)
foreach ($entry in @($continuity.sourceFiles)) {
    if (-not $continuityByPath.TryAdd([string]$entry.path, $entry)) {
        throw "Duplicate stable source path: $($entry.path)"
    }
}
if ($continuityByPath.Count -ne $sourceFiles.Count + $nativeSourceFiles.Count) {
    throw 'Stable source-continuity inventory differs from the frozen manifests.'
}
$releaseSourceChanges = [Collections.Generic.List[object]]::new()
foreach ($source in @($sourceFiles) + @($nativeSourceFiles)) {
    $file = Resolve-RepositoryFile ([string]$source.path)
    $entry = $continuityByPath[[string]$source.path]
    if ($null -eq $entry -or $entry.candidateSha256 -cne $source.sha256 -or
        $entry.releaseRawSha256 -cnotmatch '^[0-9a-f]{64}$' -or $entry.gitCheckoutSha256 -cnotmatch '^[0-9a-f]{64}$') {
        throw "Invalid stable source-continuity entry: $($source.path)"
    }
    if ($entry.releaseRawSha256 -cne $source.sha256 -and -not $allowedReleaseSourceChanges.Contains([string]$source.path)) {
        throw "A non-README product source changed after qualification: $($source.path)"
    }
    $bytes = [IO.File]::ReadAllBytes($file.FullName)
    if ([string]$source.path -ceq 'nuget/logo.jpg') {
        if ($entry.normalization -cne 'binary') { throw 'The logo must retain binary hashing.' }
    } else {
        if ($entry.normalization -cne 'utf8-crlf-to-lf') { throw 'Unexpected source normalization.' }
        $bytes = [Text.Encoding]::UTF8.GetBytes([Text.Encoding]::UTF8.GetString($bytes).Replace("`r`n", "`n"))
    }
    $actualHash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
    if ($actualHash -cne $entry.gitCheckoutSha256) {
        throw "The checkout differs from the recorded stable source: $($source.path)"
    }
    if ($entry.releaseRawSha256 -cne $source.sha256) {
        $releaseSourceChanges.Add([ordered]@{
            path = [string]$source.path
            candidateSha256 = [string]$source.sha256
            releaseRawSha256 = [string]$entry.releaseRawSha256
            gitCheckoutSha256 = $actualHash
            reason = 'Stable release documentation/package README update after the technical candidate freeze.'
        }) | Out-Null
    }
}

$requiredGates = @($record.releaseGates | Where-Object { $_.phase -ceq 'pre-release' -and $_.required -eq $true })
if ($requiredGates.Count -ne 22) {
    throw "Expected 22 required pre-release gates; found $($requiredGates.Count)."
}

$evidenceByPath = [Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
foreach ($sourceProof in @($manifest, $nativeManifest, $continuityFile)) {
    $relativePath = [IO.Path]::GetRelativePath($repository, $sourceProof.FullName).Replace('\', '/')
    $evidenceByPath[$relativePath] = (Get-FileHash -LiteralPath $sourceProof.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
}
foreach ($gate in $requiredGates) {
    foreach ($proof in @($gate.evidence)) {
        $relativePath = [string]$proof.path
        if ($proof.sha256 -cnotmatch '^[0-9a-f]{64}$') {
            throw "Evidence SHA256 must be lowercase hexadecimal: $relativePath"
        }
        if ($evidenceByPath.ContainsKey($relativePath) -and $evidenceByPath[$relativePath] -cne $proof.sha256) {
            throw "Conflicting SHA256 references for evidence: $relativePath"
        }
        $evidenceByPath[$relativePath] = [string]$proof.sha256
    }
}

New-Item -ItemType Directory -Path $output | Out-Null
$copiedEvidence = [Collections.Generic.List[object]]::new()
$totalEvidenceBytes = 0L
foreach ($relativePath in @($evidenceByPath.Keys | Sort-Object)) {
    $file = Resolve-RepositoryFile $relativePath
    $actualHash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -cne $evidenceByPath[$relativePath]) {
        throw "Release evidence changed: $relativePath"
    }
    $destination = Join-Path $output $relativePath.Replace('/', [IO.Path]::DirectorySeparatorChar)
    New-Item -ItemType Directory -Path (Split-Path $destination -Parent) -Force | Out-Null
    Copy-Item -LiteralPath $file.FullName -Destination $destination
    $copiedHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($copiedHash -cne $actualHash) {
        throw "Copied release evidence failed hash verification: $relativePath"
    }
    $copiedEvidence.Add([ordered]@{ path = $relativePath; sha256 = $copiedHash; bytes = $file.Length }) | Out-Null
    $totalEvidenceBytes += $file.Length
}

$originalVersion = [string]$record.version
$originalCommit = [string]$record.sourceCommit
$record.version = $CandidateVersion
$record.sourceCommit = $ExpectedCommit
$record.recordedAtUtc = [DateTime]::UtcNow.ToString('o')
$record.readinessArtifactProvenance = [ordered]@{
    schemaVersion = 1
    sourceCandidateVersion = $originalVersion
    sourceCandidateCommit = $originalCommit
    productSourceManifest = $manifestRelativePath
    productSourceFilesVerified = $sourceFiles.Count
    nativeSourceManifest = $nativeManifestRelativePath
    nativeSourceFilesVerified = $nativeSourceFiles.Count
    stableSourceContinuity = $continuityRelativePath
    allowedReleaseSourceChanges = @($allowedReleaseSourceChanges | Sort-Object)
    releaseSourceChanges = @($releaseSourceChanges.ToArray())
    evidenceFilesCopied = $copiedEvidence.Count
    evidence = @($copiedEvidence.ToArray())
}

$readinessPath = Join-Path $output 'release-readiness.json'
$json = $record | ConvertTo-Json -Depth 100
[IO.File]::WriteAllText($readinessPath, $json + "`n", [Text.UTF8Encoding]::new($false))

[pscustomobject]@{
    status = 'prepared'
    version = $CandidateVersion
    sourceCommit = $ExpectedCommit
    sourceCandidateVersion = $originalVersion
    productSourceFilesVerified = $sourceFiles.Count
    preReleaseGates = $requiredGates.Count
    uniqueEvidenceFiles = $copiedEvidence.Count
    evidenceBytes = $totalEvidenceBytes
    readinessFile = $readinessPath
    outputDirectory = $output
} | ConvertTo-Json -Depth 5
