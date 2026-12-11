[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$CandidateRoot,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory
)
$ErrorActionPreference='Stop'
$repository=Split-Path $PSScriptRoot -Parent
$candidate=[IO.Path]::GetFullPath($CandidateRoot)
$evidence=[IO.Path]::GetFullPath($EvidenceDirectory)
$manifest=Get-Content -LiteralPath (Join-Path $evidence 'candidate-build.json') -Raw|ConvertFrom-Json
if($manifest.status-ne'passed'-or$manifest.temporary-ne$candidate-or(Get-Content -LiteralPath (Join-Path $candidate 'owner.txt') -Raw).Trim()-ne$manifest.owner){throw 'Candidate path/ownership/state mismatch.'}
$version=$manifest.version
$feed=Join-Path $candidate 'feed'
$records=@()
foreach($kind in @('core','tools')){
    $consumer=Join-Path $candidate ('consumer-'+$kind)
    $packages=Join-Path $candidate ('consumer-packages-'+$kind)
    if((Test-Path -LiteralPath $consumer)-or(Test-Path -LiteralPath $packages)){throw 'Consumer and package cache must start empty.'}
    New-Item -ItemType Directory -Path $consumer|Out-Null
    Set-Content -LiteralPath (Join-Path $consumer 'owner.txt') -Value $manifest.owner
    $source=if($kind-eq'core'){'smoke/TensorIoSmokeRunner'}else{'smoke/Yolo26BuildSmokeRunner'}
    foreach($file in Get-ChildItem -LiteralPath (Join-Path $repository $source) -Filter '*.cs' -File){Copy-Item -LiteralPath $file.FullName -Destination $consumer}
    $ids=@('JYPPX.TensorRT.CSharp.API','JYPPX.TensorRT.CSharp.API.Runtime.win-x64.trt10.11.cuda12.9.cudnn9.22.Bridge')
    if($kind-eq'tools'){$ids+='JYPPX.TensorRT.CSharp.API.Tools'}
    $references=($ids|ForEach-Object{"<PackageReference Include='$_' Version='[$version]'/>"})-join''
    $project=Join-Path $consumer 'V401.PackageConsumer.csproj'
    "<Project Sdk='Microsoft.NET.Sdk'><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable><UseSharedCompilation>false</UseSharedCompilation></PropertyGroup><ItemGroup>$references</ItemGroup></Project>"|
        Set-Content -LiteralPath $project -Encoding utf8
    $configuration=Join-Path $consumer 'NuGet.Config'
    "<configuration><packageSources><clear/><add key='candidate' value='$([Security.SecurityElement]::Escape($feed))'/></packageSources></configuration>"|Set-Content -LiteralPath $configuration -Encoding utf8
    & dotnet restore $project --configfile $configuration --packages $packages *> (Join-Path $candidate ('restore-'+$kind+'.log'))
    if($LASTEXITCODE-ne0){Get-Content -LiteralPath (Join-Path $candidate ('restore-'+$kind+'.log')) -Tail 18|Write-Host;throw 'Isolated consumer restore failed.'}
    foreach($file in Get-ChildItem -LiteralPath $packages -Recurse -File){[IO.File]::SetLastWriteTimeUtc($file.FullName,[DateTime]::UtcNow)}
    & dotnet build $project -c Release --no-restore -p:UseSharedCompilation=false *> (Join-Path $candidate ('build-'+$kind+'.log'))
    if($LASTEXITCODE-ne0){Get-Content -LiteralPath (Join-Path $candidate ('build-'+$kind+'.log')) -Tail 18|Write-Host;throw 'Isolated consumer build failed.'}
    $assets=Get-Content -LiteralPath (Join-Path $consumer 'obj/project.assets.json') -Raw|ConvertFrom-Json
    $libraries=@($assets.libraries.PSObject.Properties)
    if($libraries.Count-ne$ids.Count-or@($libraries|Where-Object {$_.Value.type-ne'package'}).Count-or@($assets.project.restore.sources.PSObject.Properties).Count-ne1){throw 'Consumer dependency isolation mismatch.'}
    $records+=[ordered]@{consumer=$kind;root=$consumer;packageCache=$packages;startedWithEmptyCache=$true;
        packageIds=$ids;libraries=$libraries.Name;packageSources=@($assets.project.restore.sources.PSObject.Properties.Name);
        projectReferences=$false;buildWarnings=0;runtimeValidated=$false}
}
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');version=$version;status='passed';records=$records;releaseGatesPromoted=$false}|
    ConvertTo-Json -Depth 7|Set-Content -LiteralPath (Join-Path $evidence 'windows-consumer-isolation.json') -Encoding utf8
