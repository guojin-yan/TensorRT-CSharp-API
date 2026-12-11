[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$taskRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-release-20261211'
$repoRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\TensorRtSharp4.0'
$commit = '84085a308b08e9810874411d7fce407c94679de8'
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -cne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
$env:TEMP = Join-Path $taskRoot 'temp'
$env:TMP = $env:TEMP
$output = Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish/publication-inventory'
New-Item -ItemType Directory -Path (Join-Path $output 'nuspec') -Force | Out-Null
$releaseText = & gh api repos/guojin-yan/TensorRT-CSharp-API/releases/477840422
if ($LASTEXITCODE -ne 0) { throw 'Release lookup failed' }
$release = $releaseText | ConvertFrom-Json
$tagText = & gh api repos/guojin-yan/TensorRT-CSharp-API/git/ref/tags/v4.0.1
if ($LASTEXITCODE -ne 0) { throw 'Tag lookup failed' }
$tag = $tagText | ConvertFrom-Json
if ($release.draft -or $release.prerelease -or $release.tag_name -cne 'v4.0.1' -or $tag.object.type -cne 'commit' -or $tag.object.sha -cne $commit) { throw 'Unexpected release or tag state' }
$packages = @($release.assets | Where-Object name -Like '*.nupkg')
if ($release.assets.Count -ne 20 -or $packages.Count -ne 19 -or @($packages | Where-Object name -Like '*.Bridge.4.0.1.nupkg').Count -ne 18) { throw 'Unexpected release asset inventory' }
$ids = @($packages | ForEach-Object { $_.name -replace '\.4\.0\.1\.nupkg$', '' }) + 'JYPPX.TensorRT.CSharp.API.Tools'
$records = @($ids | ForEach-Object -Parallel {
    $id = $_
    $url = 'https://api.nuget.org/v3-flatcontainer/' + $id.ToLowerInvariant() + '/4.0.1/' + $id.ToLowerInvariant() + '.nuspec'
    $response = Invoke-WebRequest -Uri $url -SkipHttpErrorCheck -TimeoutSec 60
    $record = [ordered]@{ id=$id; version='4.0.1'; metadataUrl=$url; statusCode=[int]$response.StatusCode; status='unavailable'; repositoryCommit=$null }
    if ([int]$response.StatusCode -eq 200) {
        $content = [string]$response.Content
        [xml]$xml = $content
        $metadata = $xml.GetElementsByTagName('metadata')[0]
        $repository = $xml.GetElementsByTagName('repository')[0]
        if ($metadata.id -cne $id -or $metadata.version -cne '4.0.1' -or $repository.GetAttribute('commit') -cne $using:commit) { throw "Public metadata mismatch: $id" }
        $record.repositoryCommit = $repository.GetAttribute('commit')
        $record.status = 'published'
        $path = Join-Path $using:output ('nuspec/' + $id + '.4.0.1.nuspec')
        [IO.File]::WriteAllText($path,$content,[Text.UTF8Encoding]::new($false))
        $record.savedMetadataSha256 = (Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()
    } elseif ([int]$response.StatusCode -ne 404) { throw "Unexpected public feed status for ${id}: $($response.StatusCode)" }
    [pscustomobject]$record
} -ThrottleLimit 4 | Sort-Object id)
if (@($records | Where-Object { $_.id -ne 'JYPPX.TensorRT.CSharp.API.Tools' -and $_.status -ne 'published' }).Count -ne 0 -or $records.Count -ne 20) { throw 'A required Core/Bridge package is unavailable' }
$tools = $records | Where-Object id -EQ 'JYPPX.TensorRT.CSharp.API.Tools'
$report = [ordered]@{
    schemaVersion=1
    recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o')
    version='4.0.1'
    sourceCommit=$commit
    status=$(if($tools.status -eq 'published'){'all-packages-public'}else{'core-and-bridges-public-tools-pending'})
    release=[ordered]@{id=$release.id; url=$release.html_url; draft=$release.draft; prerelease=$release.prerelease; publishedAtUtc=$release.published_at; assets=@($release.assets | Select-Object name,size,digest,browser_download_url)}
    tag=[ordered]@{name=$release.tag_name; type=$tag.object.type; commit=$tag.object.sha}
    publicPackageCount=@($records | Where-Object status -EQ 'published').Count
    expectedPackageCount=20
    packages=$records
    packagePayloadsDownloaded=$false
    releaseAssetDigestsSource='GitHub API metadata; not a fresh binary download'
    runtimeEvidence='../core-2/public-consumer.json'
}
$report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $output 'public-package-inventory.json') -Encoding utf8
[pscustomobject]$report | Select-Object status,publicPackageCount,expectedPackageCount,sourceCommit | ConvertTo-Json
