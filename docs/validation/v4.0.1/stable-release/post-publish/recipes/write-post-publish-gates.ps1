$ErrorActionPreference = 'Stop'
$repoRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\TensorRtSharp4.0'
$base = Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish'
$core = Get-Content -LiteralPath (Join-Path $base 'core-2/public-consumer.json') -Raw | ConvertFrom-Json
$tools = Get-Content -LiteralPath (Join-Path $base 'tools-1/public-consumer.json') -Raw | ConvertFrom-Json
$summary = Get-Content -LiteralPath (Join-Path $base 'tools-1/public-tools-summary.json') -Raw | ConvertFrom-Json
$inventory = Get-Content -LiteralPath (Join-Path $base 'publication-inventory/public-package-inventory.json') -Raw | ConvertFrom-Json
$prePath = Join-Path $base '../../completion-audit/yolo26-release-gate-summary.json'
$pre = Get-Content -LiteralPath $prePath -Raw | ConvertFrom-Json
$source = Get-Content -LiteralPath (Join-Path $base 'source-preservation-after-publication.json') -Raw | ConvertFrom-Json
$commit = '84085a308b08e9810874411d7fce407c94679de8'
if ($core.status -cne 'passed' -or $tools.status -cne 'passed' -or $summary.status -cne 'passed' -or $source.status -cne 'passed') { throw 'Consumer/source preservation evidence is incomplete' }
if ($inventory.status -cne 'all-packages-public' -or $inventory.publicPackageCount -ne 20 -or $inventory.tag.commit -cne $commit) { throw 'Public package/Tag evidence is incomplete' }
if ($core.sourceCommit -cne $commit -or $tools.sourceCommit -cne $commit -or $summary.sourceCommit -cne $commit) { throw 'Consumer source commit mismatch' }
foreach ($gate in @($pre.releaseGates | Where-Object phase -CEQ 'pre-release')) {
    if ($gate.status -notin @('passed','waived-by-user')) { throw 'Historical pre-release gate is not qualified' }
}
function Evidence([string]$Path) {
    $full = [IO.Path]::GetFullPath((Join-Path $base $Path))
    [ordered]@{path=$Path;sha256=(Get-FileHash -LiteralPath $full).Hash.ToLowerInvariant()}
}
$gates = @(
    [ordered]@{id='GATE-POST-PUBLISH-CONSUMER';phase='post-publish';required=$true;status='passed';assessment='Independent empty-cache Core-only and Tools/Core/Bridge NuGet.org graphs completed real GPU numeric roundtrips, dynamic outputs, named mixed Host/Device Add/Sub and Host Shape checks.';evidence=@((Evidence 'core-2/public-consumer.json'),(Evidence 'tools-1/public-consumer.json'),(Evidence 'tools-1/numeric-numeric.json'),(Evidence 'tools-1/numeric-dynamic.json'),(Evidence 'tools-1/numeric-mixed.json'),(Evidence 'tools-1/numeric-host-shapes.json'))},
    [ordered]@{id='GATE-POST-PUBLISH-ALL-TASK-SMOKE';phase='post-publish';required=$true;status='passed';assessment='Public Tools consumer built/reloaded seven fresh official n-task E2E models in FP32-no-TF32 and explicit mixed FP16, validated 26 case/precision pairs against direct PyTorch and ONNX Runtime references, checked 78 Host/Device/padded-RGB image paths and 104 negative-contract cases.';evidence=@((Evidence 'tools-1/public-tools-summary.json'),(Evidence 'tools-1/seven-fp32.json'),(Evidence 'tools-1/seven-fp16.json'),(Evidence 'direct-pytorch-reference.json'),(Evidence 'official-input-provenance.json'))}
)
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');version='4.0.1';sourceCommit=$commit;status='both-post-publication-gates-passed';publicationAuthorized=$true;preReleaseSummary=Evidence '../../completion-audit/yolo26-release-gate-summary.json';preReleasePassed=21;preReleaseWaived=1;historicalPreReleaseSummaryModified=$false;historicalPostPublishPendingRecordsPreserved=$true;sourceContinuity=Evidence 'source-preservation-after-publication.json';publicInventory=Evidence 'publication-inventory/public-package-inventory.json';releaseGates=$gates;postReleaseWindowsGpuOnly=$true;linuxPreReleaseMatrix=Evidence '../../official-matrix-15/precision-matrix-summary.json';secondPhysicalGpuWaiver=Evidence '../../completion-audit/second-device-user-waiver.json';licenseReviewWaiver=Evidence '../../tf32-audit-10/upstream-asset-owner-review.json';bareWindowsStartupQualified=$false;explicitInstalledVendorDllDirectories=$true;tf32Qualified=$false;runtimeRunnerDoesNotSelfAuthorizeGatePromotion=$true}|ConvertTo-Json -Depth 14|Set-Content -LiteralPath (Join-Path $base 'post-publish-gates.json') -Encoding utf8
$statusPath = Join-Path $base 'publication-status.json'
$status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
$status.recordedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
$status.status = 'all-packages-public-both-post-gates-passed-docs-pending'
$status.publication.toolsPublished = $true
$status.publication.toolsBlocker = $null
$status.publication | Add-Member -NotePropertyName allPackagesPublic -NotePropertyValue 20 -Force
$status.postPublishGates = $gates
$status | Add-Member -NotePropertyName currentPostPublishGateEvidence -NotePropertyValue 'post-publish-gates.json' -Force
$status | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath $statusPath -Encoding utf8
'Both required post-publication gates passed; API docs deployment and final consolidation remain.'
