[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$CandidateRoot,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory,
    [string]$ReferencePackageCache = ''
)
$ErrorActionPreference='Stop'
$repository=Split-Path $PSScriptRoot -Parent
$candidate=[IO.Path]::GetFullPath($CandidateRoot)
$evidence=[IO.Path]::GetFullPath($EvidenceDirectory)
$manifest=Get-Content -LiteralPath (Join-Path $evidence 'candidate-build.json') -Raw|ConvertFrom-Json
if($manifest.status-ne'passed'-or$manifest.temporary-ne$candidate-or(Get-Content -LiteralPath (Join-Path $candidate 'owner.txt') -Raw).Trim()-ne$manifest.owner){throw 'Candidate ownership mismatch.'}
$root=Join-Path $candidate 'yolovision-consumer'
$feed=Join-Path $candidate 'opencv-feed'
$packages=Join-Path $candidate 'yolovision-packages'
if ([string]::IsNullOrWhiteSpace($ReferencePackageCache)) { $ReferencePackageCache=Join-Path $candidate 'quality-packages' }
if((Test-Path -LiteralPath $root)-or(Test-Path -LiteralPath $packages)-or(Test-Path -LiteralPath $feed)){throw 'Application consumer paths must be new.'}
New-Item -ItemType Directory -Path $root,$feed|Out-Null
Set-Content -LiteralPath (Join-Path $root 'owner.txt') -Value $manifest.owner
$sources=@()
foreach($file in Get-ChildItem -LiteralPath (Join-Path $repository 'applications/YoloVision') -Filter '*.cs' -File){
    Copy-Item -LiteralPath $file.FullName -Destination $root
    [IO.File]::SetLastWriteTimeUtc((Join-Path $root $file.Name),[DateTime]::UtcNow)
    $sources+=[ordered]@{file=$file.Name;sha256=(Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant()}
}
foreach($id in @('jyppx.opencv.csharp.api','jyppx.opencv.runtime.win-x64')){
    $path=Join-Path ([IO.Path]::GetFullPath($ReferencePackageCache)) "$id/5.0.0/$id.5.0.0.nupkg"
    if(-not(Test-Path -LiteralPath $path)){throw 'The previously restored exact OpenCV package is unavailable.'}
    Copy-Item -LiteralPath $path -Destination $feed
}
$references=(@('JYPPX.TensorRT.CSharp.API','JYPPX.TensorRT.CSharp.API.Tools',
    'JYPPX.TensorRT.CSharp.API.Runtime.win-x64.trt10.11.cuda12.9.cudnn9.22.Bridge')|
    ForEach-Object{"<PackageReference Include='$_' Version='[$($manifest.version)]'/>"})-join''
$references+="<PackageReference Include='JYPPX.OpenCV.CSharp.API' Version='[5.0.0]'/><PackageReference Include='JYPPX.OpenCV.runtime.win-x64' Version='[5.0.0]'/>"
$support=[Security.SecurityElement]::Escape((Join-Path $repository 'build/JYPPX.SampleSupport.props'))
$project=Join-Path $root 'YoloVision.PackageConsumer.csproj'
"<Project Sdk='Microsoft.NET.Sdk'><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><AssemblyName>YoloVision</AssemblyName><ImplicitUsings>disable</ImplicitUsings><Nullable>enable</Nullable><UseSharedCompilation>false</UseSharedCompilation><DefineConstants>JYPPX_YOLO26_TOOLS</DefineConstants><JYPPXIncludeTensorRtOnnxSampleSupport>true</JYPPXIncludeTensorRtOnnxSampleSupport><JYPPXIncludeOpenCvSampleSupport>true</JYPPXIncludeOpenCvSampleSupport></PropertyGroup><ItemGroup>$references</ItemGroup><Import Project='$support'/></Project>"|
    Set-Content -LiteralPath $project -Encoding utf8
$configuration=Join-Path $root 'NuGet.Config'
"<configuration><packageSources><clear/><add key='candidate' value='$([Security.SecurityElement]::Escape((Join-Path $candidate 'feed')))'/><add key='opencv' value='$([Security.SecurityElement]::Escape($feed))'/></packageSources></configuration>"|
    Set-Content -LiteralPath $configuration -Encoding utf8
& dotnet restore $project --configfile $configuration --packages $packages *> (Join-Path $candidate 'yolovision-restore.log')
if($LASTEXITCODE-ne0){Get-Content -LiteralPath (Join-Path $candidate 'yolovision-restore.log') -Tail 15|Write-Host;throw 'YoloVision isolated restore failed.'}
foreach($file in Get-ChildItem -LiteralPath $packages -Recurse -File){[IO.File]::SetLastWriteTimeUtc($file.FullName,[DateTime]::UtcNow)}
& dotnet build $project -c Release --no-restore -p:UseSharedCompilation=false *> (Join-Path $candidate 'yolovision-build.log')
if($LASTEXITCODE-ne0){Get-Content -LiteralPath (Join-Path $candidate 'yolovision-build.log') -Tail 18|Write-Host;throw 'YoloVision isolated build failed.'}
$assets=Get-Content -LiteralPath (Join-Path $root 'obj/project.assets.json') -Raw|ConvertFrom-Json
$libraries=@($assets.libraries.PSObject.Properties)
if($libraries.Count-ne5-or@($libraries|Where-Object {$_.Value.type-ne'package'}).Count){throw 'Application dependency isolation mismatch.'}
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='passed';version=$manifest.version;
    sourceFiles=$sources;root=$root;packageCache=$packages;startedWithEmptyCache=$true;projectReferences=$false;
    packageSources=@($assets.project.restore.sources.PSObject.Properties.Name);libraries=$libraries.Name;
    runtimeValidated=$false;releaseGatesPromoted=$false}|ConvertTo-Json -Depth 7|
    Set-Content -LiteralPath (Join-Path $evidence 'yolovision-package-isolation.json') -Encoding utf8
