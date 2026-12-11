[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$PythonPath,
    [Parameter(Mandatory=$true)][string]$AssetManifest,
    [Parameter(Mandatory=$true)][string]$TemporaryRoot,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory
)
$ErrorActionPreference='Stop'
$repository=Split-Path $PSScriptRoot -Parent
$temporary=[IO.Path]::GetFullPath($TemporaryRoot)
$evidence=[IO.Path]::GetFullPath($EvidenceDirectory)
if(Test-Path -LiteralPath $temporary){throw 'Scale export temporary directory must be new.'}
if($evidence -eq $temporary -or $evidence.StartsWith($temporary+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Evidence must survive temporary cleanup.'}
$manifest=Get-Content -LiteralPath $AssetManifest -Raw|ConvertFrom-Json
if(@($manifest.assets).Count-ne28 -or @($manifest.missing).Count-ne0){throw 'Expected all 28 official scale assets.'}
New-Item -ItemType Directory -Path $temporary,$evidence -Force|Out-Null
$owner=[guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $owner
$records=@()
foreach($asset in $manifest.assets){
    $root=Join-Path $temporary ($asset.scale+'\'+$asset.task)
    $reportRoot=Join-Path $evidence ($asset.scale+'\'+$asset.task)
    New-Item -ItemType Directory -Path (Join-Path $root 'models'),$reportRoot -Force|Out-Null
    Set-Content -LiteralPath (Join-Path $root 'owner.txt') -Value $owner
    $model=Join-Path $root ('models\'+$asset.model)
    $failure=$null
    try{
        Write-Output "Scale export starting $($asset.scale)/$($asset.task)"
        if($asset.sha256 -cnotmatch '^[0-9a-f]{64}$' -or $asset.downloadUrl -notlike 'https://github.com/ultralytics/assets/releases/download/v8.4.0/*'){throw 'Unexpected upstream asset identity.'}
        for($attempt=0;$attempt-lt3;$attempt++){
            try{Invoke-WebRequest -Uri $asset.downloadUrl -OutFile $model -TimeoutSec 180;break}
            catch{if($attempt-eq2){throw}}
        }
        if((Get-FileHash -LiteralPath $model).Hash.ToLowerInvariant()-cne$asset.sha256 -or (Get-Item -LiteralPath $model).Length-ne$asset.sizeBytes){throw 'Downloaded official model hash/length mismatch.'}
        & $PythonPath (Join-Path $PSScriptRoot 'yolo26/export.py') --temporary $root --evidence $reportRoot --manifest $AssetManifest `
            --scale $asset.scale --tasks $asset.task --skip-reference *> (Join-Path $root 'export.log')
        if($LASTEXITCODE-ne0){Get-Content -LiteralPath (Join-Path $root 'export.log') -Tail 16|Write-Host;throw 'Scale export failed.'}
        $report=Get-Content -LiteralPath (Join-Path $reportRoot ($asset.task+'.json')) -Raw|ConvertFrom-Json
        if($report.status-ne'onnx-checked-reference-not-requested'){throw 'Scale ONNX checker did not pass.'}
    }catch{$failure=$_.Exception.Message}
    finally{
        if((Resolve-Path -LiteralPath $root).Path-ne[IO.Path]::GetFullPath($root) -or (Get-Item -LiteralPath $root).LinkType -or
            (Get-Content -LiteralPath (Join-Path $root 'owner.txt') -Raw).Trim()-ne$owner){throw 'Scale cleanup owner/path mismatch.'}
        foreach($path in @($model,(Join-Path $root ('onnx\'+$asset.task+'.native.onnx')),(Join-Path $root 'export.log'))){
            if(Test-Path -LiteralPath $path){if((Get-Item -LiteralPath $path).LinkType){throw 'Unexpected generated link'};Remove-Item -LiteralPath $path}
        }
    }
    $records+=[ordered]@{scale=$asset.scale;task=$asset.task;model=$asset.model;modelSha256=$asset.sha256;status=$(if($failure){'failed'}else{'onnx-checker-passed'});failure=$failure;
        modelDownloadRemoved=(-not(Test-Path -LiteralPath $model));onnxRetainedForParserBuild=(Test-Path -LiteralPath (Join-Path $root ('onnx\'+$asset.task+'.e2e.onnx')))}
    [ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='running';temporary=$temporary;owner=$owner;records=$records;releaseGatesPromoted=$false}|ConvertTo-Json -Depth 6|
        Set-Content -LiteralPath (Join-Path $evidence 'scale-export-progress.json') -Encoding utf8
}
$failed=@($records|Where-Object status -EQ failed).Count
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status=$(if($failed){'failed'}else{'onnx-checker-passed-parser-build-pending'});temporary=$temporary;owner=$owner;records=$records;releaseGatesPromoted=$false}|ConvertTo-Json -Depth 6|
    Set-Content -LiteralPath (Join-Path $evidence 'scale-export-progress.json') -Encoding utf8
if($failed){throw "$failed scale exports failed."}
