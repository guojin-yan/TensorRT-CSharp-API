[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$PythonPath,
    [Parameter(Mandatory=$true)][string]$InspectorAssembly,
    [Parameter(Mandatory=$true)][string]$ExportTemporaryRoot,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory,
    [Parameter(Mandatory=$true)][string]$TensorRtRoot,
    [Parameter(Mandatory=$true)][string]$CudaRoot
)
$ErrorActionPreference = 'Stop'
$temporary = [IO.Path]::GetFullPath($ExportTemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
$progress = Get-Content -LiteralPath (Join-Path $evidence 'scale-export-progress.json') -Raw | ConvertFrom-Json
if ($progress.status -ne 'onnx-checker-passed-parser-build-pending' -or @($progress.records).Count -ne 28) {
    throw 'All 28 exports must finish before the scale runtime/cleanup pass.'
}
if ($progress.temporary -ne $temporary -or $evidence.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Export/evidence identity is invalid.'
}
function Assert-OwnedScalePath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if (($absolute -ne $temporary -and -not $absolute.StartsWith($temporary + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) -or
        (Resolve-Path -LiteralPath $absolute).Path -ne $absolute -or (Get-Item -LiteralPath $absolute).LinkType -or
        (Get-Content -LiteralPath (Join-Path $absolute 'owner.txt') -Raw).Trim() -ne $progress.owner) {
        throw "Scale temporary ownership/path mismatch: $absolute"
    }
}
Assert-OwnedScalePath $temporary
$records = @()
foreach ($item in $progress.records) {
    $root = Join-Path $temporary ($item.scale + '\' + $item.task)
    $reportRoot = Join-Path $evidence ($item.scale + '\' + $item.task)
    Assert-OwnedScalePath $root
    $failure = $null
    $contractPassed = $false
    $nativePassed = $false
    $requiresBuild = $item.scale -eq 'x'
    $cleanupFailure = $null
    try {
        Write-Output "Scale runtime starting $($item.scale)/$($item.task), build=$requiresBuild"
        $contractPath = Join-Path $reportRoot 'contract-inspection.json'
        & dotnet $InspectorAssembly (Join-Path $root 'onnx') $contractPath $item.task *> (Join-Path $root 'inspection.log')
        if ($LASTEXITCODE -ne 0) { throw 'Managed ONNX contract inspection failed.' }
        $contract = Get-Content -LiteralPath $contractPath -Raw | ConvertFrom-Json -AsHashtable
        if ($contract.status -ne 'passed' -or @($contract.tasks).Count -ne 1 -or $contract.tasks[0].task -ne $item.task) {
            throw 'Managed ONNX contract report is incomplete.'
        }
        $contractPassed = $true
        $arguments = @((Join-Path $PSScriptRoot 'yolo26/trt_preflight.py'), '--temporary', $root, '--evidence', $reportRoot,
            '--tensorrt-root', $TensorRtRoot, '--cuda-root', $CudaRoot, '--tasks', $item.task, '--strongly-typed')
        if ($requiresBuild) { $arguments += '--build-only' } else { $arguments += '--parse-only' }
        & $PythonPath @arguments *> (Join-Path $root 'runtime.log')
        if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $root 'runtime.log') -Tail 18 | Write-Host; throw 'TensorRT scale preflight failed; OOM is not support evidence.' }
        $report = Get-Content -LiteralPath (Join-Path $reportRoot ($item.task + '.json')) -Raw | ConvertFrom-Json -AsHashtable
        $expected = if ($requiresBuild) { 'build-reload-passed-reference-not-requested' } else { 'parser-passed-build-not-requested' }
        if ($report.tensorrt.status -ne $expected) { throw 'Native scale report did not reach the required stage.' }
        $nativePassed = $true
    } catch { $failure = $_.Exception.Message }
    finally {
        Assert-OwnedScalePath $root
        if (@(Get-ChildItem -LiteralPath $root -Recurse -Force | Where-Object LinkType).Count) { throw 'Generated scale tree contains a link; refusing cleanup.' }
        # Keep inputs for a retry when an orchestration or native step has failed.
        # A contract-only pass does not make the ONNX disposable before Parser/Build.
        if ($nativePassed) { try {
            foreach ($entry in Get-ChildItem -LiteralPath $root -Force | Where-Object Name -NE 'owner.txt') {
                Remove-Item -LiteralPath $entry.FullName -Recurse
            }
            Remove-Item -LiteralPath (Join-Path $root 'owner.txt')
            Remove-Item -LiteralPath $root
        } catch { $cleanupFailure = $_.Exception.Message } }
    }
    $records += [ordered]@{ scale=$item.scale; task=$item.task; contractPassed=$contractPassed; parserPassed=$nativePassed;
        buildSerializeReloadRequired=$requiresBuild; buildSerializeReloadPassed=($requiresBuild -and $nativePassed);
        status=$(if ($failure) { 'failed' } else { 'passed' }); failure=$failure;
        temporaryRemoved=(-not (Test-Path -LiteralPath $root)); retainedForRetry=(-not $nativePassed); cleanupFailure=$cleanupFailure }
    [ordered]@{ schemaVersion=1; recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o'); status='running'; records=$records;
        releaseGatesPromoted=$false; accuracyRequested=$false } | ConvertTo-Json -Depth 6 |
        Set-Content -LiteralPath (Join-Path $evidence 'scale-runtime-and-cleanup.json') -Encoding utf8
}
$failed = @($records | Where-Object { $_.status -ne 'passed' -or -not $_.temporaryRemoved }).Count
[ordered]@{ schemaVersion=1; recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o'); status=$(if ($failed) { 'failed' } else { 'passed' });
    records=$records; releaseGatesPromoted=$false; accuracyRequested=$false; oomCountsAsSupported=$false } | ConvertTo-Json -Depth 6 |
    Set-Content -LiteralPath (Join-Path $evidence 'scale-runtime-and-cleanup.json') -Encoding utf8
if ($failed) { throw "$failed scale preflight/cleanup items failed." }
