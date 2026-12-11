$ErrorActionPreference = 'Stop'
$taskRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-release-20261211'
$repoRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\TensorRtSharp4.0'
$evidenceRoot = Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish/tools-1'
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -cne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
$consumer = Get-Content -LiteralPath (Join-Path $evidenceRoot 'public-consumer.json') -Raw | ConvertFrom-Json
if ($consumer.status -cne 'passed' -or $consumer.records.Count -ne 2) { throw 'Public Tools consumer is not complete' }
$sourceCommit = '84085a308b08e9810874411d7fce407c94679de8'
foreach ($lane in $consumer.records) {
    if (-not $lane.startedWithEmptyCache -or $lane.packages.Count -ne 3 -or $lane.status -cne 'passed') { throw 'Consumer graph is incomplete' }
    foreach ($package in $lane.packages) {
        if ($package.version -cne '4.0.1' -or $package.source -cne 'https://api.nuget.org/v3/index.json' -or $package.repositoryCommit -cne $sourceCommit) { throw 'Public package provenance mismatch' }
    }
}
$provenance = Get-Content -LiteralPath (Join-Path $evidenceRoot '../official-input-provenance.json') -Raw | ConvertFrom-Json
$records = [Collections.Generic.List[object]]::new()
$caseCount = 0
$negativeCount = 0
foreach ($precision in @('fp32','fp16')) {
    $runtime = Get-Content -LiteralPath (Join-Path $evidenceRoot "seven-$precision.json") -Raw | ConvertFrom-Json
    if ($runtime.status -cne 'passed' -or $runtime.tasks.Count -ne 7) { throw "Seven-task report incomplete: $precision" }
    foreach ($task in $runtime.tasks) {
        if (-not $task.passed -or -not $task.accuracyValidated -or $task.firstHit -or -not $task.secondHit -or $task.runtime.status -cne 'passed') { throw 'Build/reload/runtime result mismatch' }
        $cacheDirectory = Join-Path $taskRoot ("public-tools-1/engines-$precision/" + $task.task + '/' + $task.CacheKey)
        if (-not [IO.Path]::GetFullPath($cacheDirectory).StartsWith($taskRoot+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Cache path boundary mismatch' }
        $identity = Get-Content -LiteralPath (Join-Path $cacheDirectory 'identity.json') -Raw | ConvertFrom-Json
        $official = $provenance.tasks | Where-Object task -CEQ $task.task
        if ($identity.onnxSha256 -cne $official.onnxSha256 -or $identity.environment.tf32) { throw 'Model/precision cache identity mismatch' }
        $expectedPrecision = if ($precision -eq 'fp32') { 'fp32' } else { 'mixed-fp16-explicit-convolution-casts-v1' }
        if ($identity.environment.precision -cne $expectedPrecision) { throw 'Precision identity mismatch' }
        $engine = Join-Path $cacheDirectory 'model.engine'
        $engineHash = (Get-FileHash -LiteralPath $engine).Hash.ToLowerInvariant()
        if ($engineHash -cne $task.EngineSha256) { throw 'Executed engine hash mismatch' }
        $target = Join-Path $evidenceRoot ("cache-metadata/$precision/" + $task.task)
        New-Item -ItemType Directory -Path $target -Force | Out-Null
        $metadataRecords = @(foreach ($name in @('identity.json','build-report.json','engine-manifest.json','contract.snapshot.json','timing-cache.manifest.json','complete.sha256','layer-info.json')) {
            $source = Join-Path $cacheDirectory $name
            if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Cache evidence missing: $name" }
            Copy-Item -LiteralPath $source -Destination (Join-Path $target $name)
            [ordered]@{name=$name;bytes=(Get-Item -LiteralPath $source).Length;sha256=(Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant()}
        })
        foreach ($case in $task.runtime.cases) {
            if (-not $case.hostDeviceExact -or -not $case.paddedRowsExact -or -not $case.validation.directPytorchComparison -or $case.negativeChecks -ne 4) { throw 'Reference/image-path validation incomplete' }
            $caseCount++
            $negativeCount += $case.negativeChecks
        }
        $build = Get-Content -LiteralPath (Join-Path $target 'build-report.json') -Raw | ConvertFrom-Json
        $actualPrecision = $build.precisionEvidence
        if ($actualPrecision.tf32Allowed -ne $false -or $actualPrecision.fp32OutputLayers -le 0) { throw 'FP32/TF32 Inspector evidence mismatch' }
        if ($precision -eq 'fp16' -and $actualPrecision.fp16ConvolutionOutputLayers -le 0) { throw 'No actual FP16 convolution output was recorded' }
        if ($precision -eq 'fp32' -and $actualPrecision.fp16ConvolutionOutputLayers -ne 0) { throw 'Unexpected FP16 convolution in the FP32 baseline' }
        if ((Get-FileHash -LiteralPath (Join-Path $target 'layer-info.json')).Hash.ToLowerInvariant() -cne $actualPrecision.layerInfoSha256) { throw 'Inspector layer-info hash mismatch' }
        $precisionSummary = $actualPrecision | Select-Object fp16ConvolutionOutputLayers,fp32OutputLayers,integerOrOtherOutputLayers,layerInfoSha256,accumulatorPrecisionExposed,tf32Allowed,tf32NamedTacticLayerCount,zeroNamedTf32TacticsProvesNoTf32Execution
        $records.Add([ordered]@{task=$task.task;precision=$precision;cacheKey=$task.CacheKey;onnxSha256=$identity.onnxSha256;engineSha256=$engineHash;engineBytes=(Get-Item -LiteralPath $engine).Length;firstBuildCacheHit=$task.firstHit;secondBuildCacheHit=$task.secondHit;actualPrecisionEvidence=$precisionSummary;fullPrecisionEvidence="cache-metadata/$precision/$($task.task)/build-report.json";metadata=$metadataRecords})
    }
}
if ($caseCount -ne 26 -or $records.Count -ne 14 -or $negativeCount -ne 104) { throw 'Public seven-task coverage mismatch' }
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');version='4.0.1';status='passed';sourceCommit=$sourceCommit;publicPackageSource='https://api.nuget.org/v3/index.json';consumerGraphs=2;packageReferencesPerGraph=3;projectReferences=$false;freshEngineBuilds=14;verifiedCacheReloads=14;referenceCasePrecisionPairs=$caseCount;imageExecutionPaths=$caseCount*3;contractNegativeChecks=$negativeCount;directPyTorchReference=$true;onnxRuntimeReference=$true;previousResultsRemainIndependent=$true;tf32Enabled=$false;platform='Windows x64; TensorRT 10.11; CUDA 12.9';linuxFreshPostPublishExecuted=$false;historicalCrossPlatformMatrix='../../../official-matrix-15/precision-matrix-summary.json';bareWindowsStartupQualified=$false;installedVendorDllDirectoriesExplicit=$true;productNativeOverride=$false;models=$records;engineOrOnnxBinariesCommitted=$false}|ConvertTo-Json -Depth 14|Set-Content -LiteralPath (Join-Path $evidenceRoot 'public-tools-summary.json') -Encoding utf8
[ordered]@{status='passed';freshEngines=14;referenceCasePrecisionPairs=$caseCount;imageExecutionPaths=$caseCount*3;contractNegativeChecks=$negativeCount}|ConvertTo-Json
