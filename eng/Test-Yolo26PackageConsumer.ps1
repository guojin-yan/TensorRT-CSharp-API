[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BridgePackagePath,
    [Parameter(Mandatory = $true)][string]$ExportTemporaryRoot,
    [Parameter(Mandatory = $true)][string]$TensorRtRoot,
    [Parameter(Mandatory = $true)][string]$CudaRoot,
    [Parameter(Mandatory = $true)][string]$TemporaryRoot,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [string]$CandidateVersion = '4.0.1-dev.20261208.2',
    [switch]$Fp16
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$exportRoot = (Resolve-Path -LiteralPath $ExportTemporaryRoot).Path
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
$bridgePackage = (Resolve-Path -LiteralPath $BridgePackagePath).Path
if (Test-Path -LiteralPath $temporary) { throw 'TemporaryRoot must be a new task-owned directory.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must be outside TemporaryRoot.' }
if (-not (Test-Path -LiteralPath (Join-Path $exportRoot 'owner.txt'))) { throw 'Export inputs require an ownership marker.' }
New-Item -ItemType Directory -Path $temporary,$evidence -Force | Out-Null
$marker = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $marker
$saved = @{}
foreach ($name in @('NUGET_PACKAGES','JYPPX_NATIVE_BRIDGE_PATH','JYPPX_ENABLE_DEVELOPMENT_PROBING','JYPPX_TENSORRT_ROOT','JYPPX_CUDA_ROOT','JYPPX_YOLO26_SMOKE_FP16','TEMP','TMP')) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$failure = $null
$report = [ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='failed';canPromoteReleaseGate=$false}
function Invoke-ConsumerChecked {
    param([string[]]$Arguments, [string]$Log)
    $separator = [Array]::IndexOf($Arguments, '--')
    $effective = if ($separator -ge 0) { @($Arguments[0..($separator-1)]) + @('-p:UseSharedCompilation=false') + @($Arguments[$separator..($Arguments.Length-1)]) }
        else { @($Arguments) + @('-p:UseSharedCompilation=false') }
    & dotnet @effective *> (Join-Path $temporary $Log)
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $temporary $Log) -Tail 25 | Write-Host; throw "dotnet failed (exit $LASTEXITCODE); $Log." }
}
try {
    $env:TEMP=$temporary
    $env:TMP=$temporary
    $snapshot=Join-Path $temporary 'source'
    $feed=Join-Path $temporary 'feed'
    $consumer=Join-Path $temporary 'consumer'
    New-Item -ItemType Directory -Path $snapshot,$feed,$consumer | Out-Null
    $paths=@('src/JYPPX.Shared','src/JYPPX.CudaSharp','src/JYPPX.TensorRtSharp','src/JYPPX.TensorRtSharp.Tools',
        'pack/JYPPX.TensorRT.CSharp.API','pack/JYPPX.TensorRT.CSharp.API.Tools','Directory.Build.props','Directory.Build.targets','global.json','README.md','nuget/logo.jpg')
    $files=@(& git -C $repository ls-files -- @paths)+@(& git -C $repository ls-files --others --exclude-standard -- @paths)
    foreach($relative in ($files|Sort-Object -Unique)) {
        $source=[IO.Path]::GetFullPath((Join-Path $repository $relative))
        if(-not $source.StartsWith($repository+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Snapshot escaped repository.'}
        $destination=Join-Path $snapshot $relative
        New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($destination)) -Force|Out-Null
        Copy-Item -LiteralPath $source -Destination $destination
    }
    $packConfig=Join-Path $temporary 'pack.NuGet.Config'
    $escaped=[Security.SecurityElement]::Escape($feed)
    "<configuration><packageSources><clear/><add key=`"local`" value=`"$escaped`"/><add key=`"nuget.org`" value=`"https://api.nuget.org/v3/index.json`"/></packageSources></configuration>"|Set-Content -LiteralPath $packConfig -Encoding utf8
    Copy-Item -LiteralPath $packConfig -Destination (Join-Path $snapshot 'NuGet.Config')
    $env:NUGET_PACKAGES=Join-Path $temporary 'pack-packages'
    foreach($id in @('JYPPX.TensorRT.CSharp.API','JYPPX.TensorRT.CSharp.API.Tools')) {
        Invoke-ConsumerChecked @('pack',(Join-Path $snapshot "pack/$id/$id.csproj"),'-c','Release','-o',$feed,
            "-p:JYPPXPackageVersion=$CandidateVersion","-p:RestoreConfigFile=$packConfig") "$id.pack.log"
    }
    Copy-Item -LiteralPath $bridgePackage -Destination $feed
    Copy-Item -LiteralPath (Join-Path $repository 'tests/fixtures/package-consumers/Yolo26.PackageConsumer/Yolo26.PackageConsumer.csproj') -Destination $consumer
    Get-ChildItem -LiteralPath (Join-Path $repository 'smoke/Yolo26BuildSmokeRunner') -Filter '*.cs' -File|Copy-Item -Destination $consumer
    $config=Join-Path $consumer 'NuGet.Config'
    "<configuration><packageSources><clear/><add key=`"local`" value=`"$escaped`"/></packageSources></configuration>"|Set-Content -LiteralPath $config -Encoding utf8
    $env:NUGET_PACKAGES=Join-Path $temporary 'consumer-packages'
    $env:JYPPX_NATIVE_BRIDGE_PATH=$null
    $env:JYPPX_ENABLE_DEVELOPMENT_PROBING='0'
    $env:JYPPX_TENSORRT_ROOT=$TensorRtRoot
    $env:JYPPX_CUDA_ROOT=$CudaRoot
    $env:JYPPX_YOLO26_SMOKE_FP16=$(if($Fp16){'1'}else{'0'})
    $project=Join-Path $consumer 'Yolo26.PackageConsumer.csproj'
    Invoke-ConsumerChecked @('restore',$project,'--configfile',$config,'--packages',$env:NUGET_PACKAGES,"-p:CandidateVersion=$CandidateVersion") 'restore.log'
    $assets=Get-Content -LiteralPath (Join-Path $consumer 'obj/project.assets.json') -Raw|ConvertFrom-Json
    $libraries=@($assets.libraries.PSObject.Properties)
    if($libraries.Count-ne 3-or @($libraries|Where-Object {$_.Value.type-ne 'package'}).Count-ne 0-or
       @($assets.project.restore.sources.PSObject.Properties).Count-ne 1){throw 'Consumer is not isolated to three local packages.'}
    Invoke-ConsumerChecked @('run','--project',$project,'-c','Release','--no-restore',"-p:CandidateVersion=$CandidateVersion",'--',
        (Join-Path $exportRoot 'onnx'),(Join-Path $temporary 'engines'),(Join-Path $evidence 'package-seven-runtime.json')) 'runtime.log'
    $runtime=Get-Content -LiteralPath (Join-Path $evidence 'package-seven-runtime.json') -Raw|ConvertFrom-Json
    if($runtime.status-ne 'passed'-or @($runtime.tasks).Count-ne 7-or @($runtime.tasks|Where-Object accuracyValidated -NE $true).Count){throw 'Package seven-task runtime did not pass.'}
    $report.status='passed'
    $report.libraries=@($libraries.Name)
    $report.emptyConsumerCache=$true
    $report.onlyLocalFeed=$true
    $report.projectReferences=$false
    $report.precision=$(if($Fp16){'mixed-fp16'}else{'fp32'})
    $report.packages=@(Get-ChildItem -LiteralPath $feed -File|ForEach-Object {@{file=$_.Name;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant();sizeBytes=$_.Length}})
} catch {
    $failure=$_.Exception.Message
    $report.failure=$failure
} finally {
    foreach($entry in $saved.GetEnumerator()){[Environment]::SetEnvironmentVariable($entry.Key,$entry.Value)}
    if((Resolve-Path -LiteralPath $temporary).Path-ne $temporary-or (Get-Item -LiteralPath $temporary).LinkType-or
       (Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim()-ne $marker){throw 'Temporary path/ownership changed; refusing cleanup.'}
    Remove-Item -LiteralPath $temporary -Recurse
    $report.temporaryDirectoryRemoved=-not(Test-Path -LiteralPath $temporary)
    $report|ConvertTo-Json -Depth 8|Set-Content -LiteralPath (Join-Path $evidence 'package-validation-and-cleanup.json') -Encoding utf8
}
if($failure){throw $failure}
