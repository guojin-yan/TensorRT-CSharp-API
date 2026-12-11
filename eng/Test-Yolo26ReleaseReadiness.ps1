[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$EvidencePath,
    [Parameter(Mandatory = $true)][string]$ExpectedVersion,
    [Parameter(Mandatory = $true)][string]$ExpectedCommit,
    [string]$RepositoryRoot = (Split-Path $PSScriptRoot -Parent)
)
$ErrorActionPreference = 'Stop'
$repository = (Resolve-Path -LiteralPath $RepositoryRoot).Path
if ($ExpectedVersion -notmatch '^4\.0\.1(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$' -or $ExpectedCommit -cnotmatch '^[0-9a-f]{40}$') {
    throw 'Expected a 4.0.1 version and full lowercase source commit.'
}
function Resolve-EvidenceFile([string]$RelativePath) {
    if ([IO.Path]::IsPathRooted($RelativePath)) { throw 'Evidence paths must be repository relative.' }
    $path = [IO.Path]::GetFullPath((Join-Path $repository $RelativePath))
    if (-not $path.StartsWith($repository + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Evidence path escapes the repository.'
    }
    $current = $path
    while ($current -ne $repository) {
        $item = Get-Item -LiteralPath $current
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Evidence paths must not traverse links.' }
        $current = Split-Path $current -Parent
    }
    $file = Get-Item -LiteralPath $path
    if ($file.PSIsContainer -or $file.Length -le 0 -or $file.Length -gt 16777216) { throw 'Evidence must be a bounded nonempty file.' }
    return $path
}
$path = Resolve-EvidenceFile $EvidencePath
$record = Get-Content -LiteralPath $path -Raw -Encoding utf8 | ConvertFrom-Json -Depth 32
if ($record.schemaVersion -ne 1 -or $record.planId -cne 'tensorrt-csharp-api-4.0.1-yolo26-tools' -or
    $record.version -cne $ExpectedVersion -or $record.sourceCommit -cne $ExpectedCommit) {
    throw 'Readiness schema, plan, version or source commit mismatch.'
}
$required = @(
    'GATE-UPSTREAM-PIN','GATE-M0-OPEN-DECISIONS-CLOSED','GATE-SEVEN-E2E-ONNX-CONTRACTS',
    'GATE-TENSORRT-1011-PARSE-BUILD-RELOAD','GATE-TYPED-UINT8-INT32-FLOAT32-IO','GATE-DYNAMIC-OUTPUT-OWNERSHIP',
    'GATE-CONTRACT-CANONICALIZATION-RESOURCE-LIMITS','GATE-EXECUTION-COMPLETION-DEVICE-AFFINITY','GATE-OUTPUT-MEMORY-BUDGETS',
    'GATE-ENGINE-CACHE-INTEGRITY-CONCURRENCY','GATE-PRECISION-INSPECTOR-EVIDENCE','GATE-MODEL-TRUST-ABI-FINGERPRINT',
    'GATE-NO-CPU-MODEL-SEMANTIC-POSTPROCESS','GATE-WINDOWS-FP32-FP16-ALL-TASKS','GATE-LINUX-FP32-FP16-ALL-TASKS',
    'GATE-N-X-SCALE-COVERAGE','GATE-YOLOVISION-TOOLS-MIGRATION','GATE-TOOLS-NUGET-PACK','GATE-LOCAL-FEED-PACKAGE-CONSUMER',
    'GATE-LICENSE-AND-REDISTRIBUTION-REVIEW','GATE-DOCUMENTATION','GATE-NO-OPEN-P0-P1'
)
$allowed = $required + @('GATE-POST-PUBLISH-CONSUMER','GATE-POST-PUBLISH-ALL-TASK-SMOKE')
$seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$proofCount = 0
$waivedGateCount = 0
foreach ($gate in @($record.releaseGates)) {
    if ($allowed -cnotcontains $gate.id -or -not $seen.Add($gate.id)) { throw 'Unexpected or duplicate release gate.' }
    if ($required -cnotcontains $gate.id) { continue }
    $licenseUserWaiver = $gate.id -ceq 'GATE-LICENSE-AND-REDISTRIBUTION-REVIEW' -and $gate.status -ceq 'waived-by-user'
    if ($gate.phase -cne 'pre-release' -or $gate.required -isnot [bool] -or -not $gate.required -or
        ($gate.status -cne 'passed' -and -not $licenseUserWaiver) -or
        $null -eq $gate.evidence -or @($gate.evidence).Count -eq 0) {
        throw "Required gate is pending, failed or lacks evidence: $($gate.id)"
    }
    foreach ($proof in $gate.evidence) {
        if ($proof.sha256 -cnotmatch '^[0-9a-f]{64}$') { throw 'Evidence SHA256 must be lowercase hexadecimal.' }
        $proofPath = Resolve-EvidenceFile $proof.path
        if ((Get-FileHash -LiteralPath $proofPath -Algorithm SHA256).Hash.ToLowerInvariant() -cne $proof.sha256) {
            throw "Release evidence changed: $($proof.path)"
        }
        $proofCount++
    }
    if ($licenseUserWaiver) {
        # A recorded human exception is distinct from an executed manual review.
        $waiverProof = $gate.userWaiver
        if ($null -eq $waiverProof -or @($gate.evidence | Where-Object {
            $_.path -ceq $waiverProof.path -and $_.sha256 -ceq $waiverProof.sha256
        }).Count -ne 1) { throw 'The license waiver must have one matching verified evidence reference.' }
        $waiver = Get-Content -LiteralPath (Resolve-EvidenceFile $waiverProof.path) -Raw -Encoding utf8 | ConvertFrom-Json -Depth 32
        if ($waiver.schemaVersion -ne 1 -or $waiver.status -cne 'additional-review-waived-by-user' -or
            $waiver.requiredGate -cne $gate.id -or $waiver.userDecision.instruction -cne '无需评审' -or
            [string]::IsNullOrWhiteSpace($waiver.userDecision.source) -or
            $waiver.userDecision.reviewPerformed -isnot [bool] -or $waiver.userDecision.reviewPerformed -or
            $waiver.userDecision.formalPublicationAuthorized -isnot [bool] -or $waiver.userDecision.formalPublicationAuthorized -or
            $waiver.additionalOwnerReviewRequiredForThisTask -isnot [bool] -or $waiver.additionalOwnerReviewRequiredForThisTask -or
            $waiver.reviewApprovalClaimed -isnot [bool] -or $waiver.reviewApprovalClaimed -or
            $waiver.authorizationForPublicRelease -isnot [bool] -or $waiver.authorizationForPublicRelease) {
            throw 'The recorded license exception must preserve the human instruction, unperformed review and absent publication authorization.'
        }
        $waivedGateCount++
    }
}
foreach ($id in $required) { if (-not $seen.Contains($id)) { throw "Missing required release gate: $id" } }
[pscustomobject]@{ status = $(if ($waivedGateCount) { 'passed-with-recorded-user-waiver' } else { 'passed' });
    version = $ExpectedVersion; sourceCommit = $ExpectedCommit; preReleaseGates = $required.Count;
    passedPreReleaseGates = $required.Count - $waivedGateCount; waivedPreReleaseGates = $waivedGateCount;
    verifiedEvidenceReferences = $proofCount; authorizesPublication = $false }
