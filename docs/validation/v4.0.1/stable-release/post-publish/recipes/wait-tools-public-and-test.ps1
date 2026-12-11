$ErrorActionPreference = 'Stop'
$taskRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-release-20261211'
$repoRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\TensorRtSharp4.0'
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -cne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
$env:TEMP = Join-Path $taskRoot 'temp'
$env:TMP = $env:TEMP
$evidence = Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish/tools-feed-visibility.json'
$base = 'https://api.nuget.org/v3-flatcontainer/jyppx.tensorrt.csharp.api.tools/4.0.1/jyppx.tensorrt.csharp.api.tools'
$observations = [Collections.Generic.List[object]]::new()
$ready = $false
for ($attempt = 1; $attempt -le 30; $attempt++) {
    $metadata = Invoke-WebRequest -Uri ($base + '.nuspec') -SkipHttpErrorCheck -TimeoutSec 40
    $payloadStatus = $null
    if ([int]$metadata.StatusCode -eq 200) {
        [xml]$nuspec = [string]$metadata.Content
        $repository = $nuspec.GetElementsByTagName('repository')[0]
        if ($repository.GetAttribute('commit') -cne '84085a308b08e9810874411d7fce407c94679de8') { throw 'Public Tools source commit mismatch' }
        $payload = Invoke-WebRequest -Method Get -Uri ($base + '.nupkg') -Headers @{Range='bytes=0-0'} -SkipHttpErrorCheck -TimeoutSec 40
        $payloadStatus = [int]$payload.StatusCode
        $ready = $payloadStatus -in @(200,206)
    }
    $observations.Add([ordered]@{attempt=$attempt;checkedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');nuspecStatus=[int]$metadata.StatusCode;packageRangeGetStatus=$payloadStatus})
    [ordered]@{schemaVersion=1;version='4.0.1';status=$(if($ready){'public-feed-ready'}else{'awaiting-nuget-indexing'});metadataUrl=($base+'.nuspec');payloadUrl=($base+'.nupkg');sourceCommit='84085a308b08e9810874411d7fce407c94679de8';observations=$observations}|ConvertTo-Json -Depth 6|Set-Content -LiteralPath $evidence -Encoding utf8
    if ($ready) { break }
    if ($attempt -lt 30) { Start-Sleep -Seconds 30 }
}
if (-not $ready) { throw 'Tools package upload succeeded but the public feed is not visible within this check window.' }
Write-Output 'Tools public feed is ready; starting empty-cache consumers and real GPU verification.'
& (Join-Path $taskRoot 'test-public-consumers.ps1') -Kind tools
exit $LASTEXITCODE
