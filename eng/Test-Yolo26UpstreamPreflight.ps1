[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PlanPath,
    [Parameter(Mandatory = $true)][string]$OutputPath,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot
)

$ErrorActionPreference = 'Stop'
$plan = Get-Content -LiteralPath $PlanPath -Raw | ConvertFrom-Json
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$output = [IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be a new task-owned directory.' }
if ($output.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Evidence must be outside the temporary download directory.'
}
New-Item -ItemType Directory -Path $temporary | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$headers = @{ 'User-Agent' = 'TensorRtSharp-4.0.1-preflight' }
$models = @()
$failure = $null
try {
    $tag = Invoke-RestMethod -Uri "https://api.github.com/repos/ultralytics/ultralytics/git/ref/tags/v$($plan.upstreamBaseline.version)" -Headers $headers -TimeoutSec 60
    if ($tag.object.type -ne 'tag' -or $tag.object.sha -ne $plan.upstreamBaseline.tagObject) { throw 'Annotated tag object differs from the approved plan.' }
    $annotation = Invoke-RestMethod -Uri $tag.object.url -Headers $headers -TimeoutSec 60
    if ($annotation.object.type -ne 'commit' -or $annotation.object.sha -ne $plan.upstreamBaseline.commit) { throw 'Tag commit differs from the approved plan.' }
    $package = Invoke-RestMethod -Uri "https://pypi.org/pypi/ultralytics/$($plan.upstreamBaseline.version)/json" -TimeoutSec 60
    if ($package.info.version -ne $plan.upstreamBaseline.version) { throw 'PyPI version mismatch.' }
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0' -Headers $headers -TimeoutSec 60
    foreach ($task in $plan.requiredTasks) {
        $asset = @($release.assets | Where-Object name -EQ $task.referenceModel)
        if ($asset.Count -ne 1 -or $asset[0].digest -notmatch '^sha256:[0-9a-f]{64}$') { throw "Missing or unpinned official asset: $($task.referenceModel)" }
        $asset = $asset[0]
        $download = Join-Path $temporary $asset.name
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $download -TimeoutSec 60
        $sha256 = (Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($sha256 -ne $asset.digest.Substring(7) -or (Get-Item -LiteralPath $download).Length -ne $asset.size) { throw "Official asset hash/size mismatch: $($asset.name)" }
        $models += [ordered]@{
            task = $task.id; model = $asset.name; releaseUrl = $release.html_url
            downloadUrl = $asset.browser_download_url; sizeBytes = $asset.size
            sha256 = $sha256; githubAdvertisedSha256 = $asset.digest.Substring(7)
            downloadVerified = $true; runtimeStatus = 'pending'; onnxContractStatus = 'pending'
        }
        Remove-Item -LiteralPath $download
    }
} catch {
    $failure = $_.Exception.Message
} finally {
    if ((Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $marker) { throw 'Temporary ownership marker changed; refusing cleanup.' }
    $cleanupPath = (Resolve-Path -LiteralPath $temporary).Path
    if ($cleanupPath -ne $temporary -or (Get-Item -LiteralPath $temporary).LinkType) { throw 'Unexpected temporary path; refusing cleanup.' }
    Remove-Item -LiteralPath $temporary -Recurse
}
$report = [ordered]@{
    schemaVersion = 1; recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
    status = $(if ($failure) { 'failed' } else { 'assets-verified-contracts-pending' })
    upstream = $plan.upstreamBaseline; officialAssetsRelease = 'v8.4.0'
    packageArtifacts = @($package.urls | Select-Object filename, url, @{Name='sha256';Expression={$_.digests.sha256}})
    models = $models; failure = $failure; temporaryDirectoryRemoved = -not (Test-Path -LiteralPath $temporary)
    license = @{ codeAndModelTerms = 'AGPL-3.0 / Ultralytics commercial licensing; review pending'; redistributionPerformed = $false }
    pending = @('python-torch-onnx-onnxruntime-environment-lock', 'seven-uint8-nhwc-end-to-end-export-wrappers',
        'onnx-checker-and-onnxruntime-reference', 'tensorrt-10.11-parser-build-reload', 'license-review')
    canPromoteSevenTaskGate = $false
}
New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($output)) -Force | Out-Null
$report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $output -Encoding utf8
if ($failure) { throw $failure }
Write-Output "Verified $($models.Count) official model downloads; temporary files removed. E2E/runtime gates remain pending."
