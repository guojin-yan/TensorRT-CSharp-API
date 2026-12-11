[CmdletBinding()]
param([Parameter(Mandatory=$true)][ValidateSet('core','tools')][string]$Kind,[int]$Attempt=1)
$ErrorActionPreference = 'Stop'
$taskRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-release-20261211'
$repoRoot = 'E:\GitSpace\TensorRT-CSharp-API-4.0\TensorRtSharp4.0'
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -ne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
$workRoot = Join-Path $taskRoot "public-$Kind-$Attempt"
$evidenceRoot = Join-Path $repoRoot "docs/validation/v4.0.1/stable-release/post-publish/$Kind-$Attempt"
if (Test-Path -LiteralPath $workRoot) { throw 'Consumer root must be new' }
New-Item -ItemType Directory -Path $workRoot,$evidenceRoot -Force | Out-Null
Set-Content -LiteralPath (Join-Path $workRoot 'owner.txt') -Value "TensorRtSharp4.0-v401-public-$Kind-$Attempt"
$env:TEMP = Join-Path $workRoot 'temp'
$env:TMP = $env:TEMP
$env:DOTNET_CLI_HOME = Join-Path $workRoot 'dotnet-home'
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:NUGET_HTTP_CACHE_PATH = Join-Path $workRoot 'nuget-http'
$env:NUGET_PLUGINS_CACHE_PATH = Join-Path $workRoot 'nuget-plugins'
$env:NUGET_SCRATCH = Join-Path $workRoot 'nuget-scratch'
$env:CUDA_CACHE_PATH = Join-Path $workRoot 'cuda-cache'
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
foreach ($name in @('JYPPX_NATIVE_BRIDGE_PATH','DOTNET_STARTUP_HOOKS','JYPPX_DEVELOPMENT_NATIVE_PROBING','JYPPX_YOLO26_SMOKE_HALF_LAYER','NVIDIA_TF32_OVERRIDE')) { [Environment]::SetEnvironmentVariable($name,$null) }
$env:JYPPX_ENABLE_DEVELOPMENT_PROBING = '0'
$env:JYPPX_TENSORRT_ROOT = 'D:\Program Files\TensorRT-10.11.0.33-cu12'
$env:JYPPX_CUDA_ROOT = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
$env:JYPPX_CUDNN_ROOT = 'D:\Program Files\cuDNN-9.22.0-cuda12.9'
$env:JYPPX_YOLO26_REQUIRE_PT_REFERENCE = '1'
$fixture = Get-Content -LiteralPath (Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish/consumer-loader-fixture.json') -Raw | ConvertFrom-Json
$fixtureBytes = [Convert]::FromBase64String($fixture.sourceBytesBase64)
if ([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($fixtureBytes)).ToLowerInvariant() -cne $fixture.sourceSha256) { throw 'Fixture hash mismatch' }
$records = [Collections.Generic.List[object]]::new()
$report = [ordered]@{ schemaVersion=1; version='4.0.1'; status='running'; graph=$Kind; sourceCommit='84085a308b08e9810874411d7fce407c94679de8'; officialPackageSource='https://api.nuget.org/v3/index.json'; bareStartupQualified=$false; explicitInstalledVendorDllDirectories=$true; productNativeOverride=$false; projectReferences=$false; records=$records }
function Save-Report { $report.recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o'); $report | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath (Join-Path $evidenceRoot 'public-consumer.json') -Encoding utf8 }
function Invoke-Checked([string[]]$Arguments,[string]$Log) {
    & dotnet @Arguments *> (Join-Path $evidenceRoot $Log)
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $evidenceRoot $Log) -Tail 18; throw "Consumer command failed: $Log (exit $LASTEXITCODE)" }
}
try {
    $lanes = if ($Kind -eq 'core') { @('numeric') } else { @('numeric','seven') }
    foreach ($lane in $lanes) {
        $consumer = Join-Path $workRoot $lane
        $cache = Join-Path $workRoot "packages-$lane"
        if (Test-Path -LiteralPath $cache) { throw 'Public package cache must start empty' }
        New-Item -ItemType Directory -Path $consumer -Force | Out-Null
        $sourceDirectory = if ($lane -eq 'numeric') { 'smoke/TensorIoSmokeRunner' } else { 'smoke/Yolo26BuildSmokeRunner' }
        Get-ChildItem -LiteralPath (Join-Path $repoRoot $sourceDirectory) -File -Filter '*.cs' | Copy-Item -Destination $consumer
        [IO.File]::WriteAllBytes((Join-Path $consumer 'InstalledVendorDllDirectories.cs'),$fixtureBytes)
        $ids = @('JYPPX.TensorRT.CSharp.API','JYPPX.TensorRT.CSharp.API.Runtime.win-x64.trt10.11.cuda12.9.cudnn9.22.Bridge')
        if ($Kind -eq 'tools') { $ids += 'JYPPX.TensorRT.CSharp.API.Tools' }
        $references = ($ids | ForEach-Object { "<PackageReference Include='$_' Version='[4.0.1]'/>" }) -join ''
        $project = Join-Path $consumer 'Public.PackageConsumer.csproj'
        "<Project Sdk='Microsoft.NET.Sdk'><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable><UseSharedCompilation>false</UseSharedCompilation></PropertyGroup><ItemGroup>$references</ItemGroup></Project>" | Set-Content -LiteralPath $project -Encoding utf8
        $configuration = Join-Path $consumer 'NuGet.Config'
        '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json"/></packageSources><fallbackPackageFolders><clear/></fallbackPackageFolders></configuration>' | Set-Content -LiteralPath $configuration -Encoding utf8
        $env:NUGET_PACKAGES = $cache
        Invoke-Checked @('restore',$project,'--configfile',$configuration,'--packages',$cache,'--no-http-cache','--force') "$lane-restore.log"
        $assetsPath = Join-Path $consumer 'obj/project.assets.json'
        $assets = Get-Content -LiteralPath $assetsPath -Raw | ConvertFrom-Json
        $libraries = @($assets.libraries.PSObject.Properties)
        $sources = @($assets.project.restore.sources.PSObject.Properties.Name)
        if ($libraries.Count -ne $ids.Count -or @($libraries | Where-Object { $_.Value.type -ne 'package' }).Count -ne 0 -or $sources.Count -ne 1 -or $sources[0] -cne 'https://api.nuget.org/v3/index.json') { throw 'Unexpected public consumer dependency graph' }
        Copy-Item -LiteralPath $assetsPath -Destination (Join-Path $evidenceRoot "$lane-project.assets.json")
        Copy-Item -LiteralPath $project -Destination (Join-Path $evidenceRoot "$lane-Public.PackageConsumer.csproj")
        Copy-Item -LiteralPath $configuration -Destination (Join-Path $evidenceRoot "$lane-NuGet.Config")
        Invoke-Checked @('build',$project,'-c','Release','--no-restore','-p:UseSharedCompilation=false') "$lane-build.log"
        $dll = Join-Path $consumer 'bin/Release/net8.0/Public.PackageConsumer.dll'
        $packageRecords = @($ids | ForEach-Object {
            $id = $_.ToLowerInvariant()
            $packageDirectory = Join-Path $cache "$id/4.0.1"
            $nupkg = Join-Path $packageDirectory "$id.4.0.1.nupkg"
            $metadata = Get-Content -LiteralPath (Join-Path $packageDirectory '.nupkg.metadata') -Raw | ConvertFrom-Json
            if ($metadata.source -cne 'https://api.nuget.org/v3/index.json') { throw 'Package did not come from the official feed' }
            [xml]$nuspec = Get-Content -LiteralPath (Join-Path $packageDirectory "$id.nuspec") -Raw
            $repository = $nuspec.GetElementsByTagName('repository') | Select-Object -First 1
            [ordered]@{ id=$_; version='4.0.1'; source=$metadata.source; sha256=(Get-FileHash -LiteralPath $nupkg).Hash.ToLowerInvariant(); sizeBytes=(Get-Item -LiteralPath $nupkg).Length; contentHash=$metadata.contentHash; repositoryCommit=$(if($repository){$repository.GetAttribute('commit')}else{$null}); packageBinaries=@(Get-ChildItem -LiteralPath $packageDirectory -Recurse -File -Filter '*.dll' | ForEach-Object { [ordered]@{path=[IO.Path]::GetRelativePath($packageDirectory,$_.FullName);sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()} }) }
        })
        $record = [ordered]@{ lane=$lane; status='built'; startedWithEmptyCache=$true; libraries=$libraries.Name; sources=$sources; packages=$packageRecords; runtimeReports=@(); binaries=@(Get-ChildItem -LiteralPath (Split-Path $dll -Parent) -File -Recurse -Filter '*.dll' | ForEach-Object { [ordered]@{path=[IO.Path]::GetRelativePath($consumer,$_.FullName);sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()} }) }
        $records.Add($record)
        Save-Report
        if ($lane -eq 'numeric') {
            foreach ($check in @('numeric','dynamic','mixed','host-shapes')) {
                $output = Join-Path $evidenceRoot "$lane-$check.json"
                $arguments = @($dll,'--report',$output)
                if ($check -ne 'numeric') { $arguments += "--$check" }
                Invoke-Checked $arguments "$lane-$check.log"
                $result = Get-Content -LiteralPath $output -Raw | ConvertFrom-Json
                if ($result.status -ne 'passed') { throw "Numeric report failed: $check" }
                $record.runtimeReports += (Split-Path $output -Leaf)
                Save-Report
            }
        } else {
            $officialRoot = Join-Path $taskRoot 'post-publish-official'
            $preparation = Get-Content -LiteralPath (Join-Path $evidenceRoot '../asset-preparation.json') -Raw | ConvertFrom-Json
            if ($preparation.status -ne 'official-assets-prepared') { throw 'Official references not prepared' }
            $env:JYPPX_YOLO26_SMOKE_FIXTURES = Join-Path $officialRoot 'cases.raw'
            foreach ($precision in @('fp32','fp16')) {
                $env:JYPPX_YOLO26_SMOKE_FP16 = if ($precision -eq 'fp16') { '1' } else { '0' }
                $output = Join-Path $evidenceRoot "seven-$precision.json"
                Invoke-Checked @($dll,(Join-Path $officialRoot 'onnx'),(Join-Path $workRoot "engines-$precision"),$output) "seven-$precision.log"
                $result = Get-Content -LiteralPath $output -Raw | ConvertFrom-Json
                if ($result.status -ne 'passed' -or @($result.tasks).Count -ne 7 -or @($result.tasks | Where-Object accuracyValidated -ne $true).Count -ne 0) { throw "Seven-task public smoke failed: $precision" }
                $record.runtimeReports += (Split-Path $output -Leaf)
                Save-Report
            }
        }
        $record.status = 'passed'
        Save-Report
    }
    $report.status = 'passed'
} catch { $report.status='failed'; $report.failure=$_.Exception.ToString(); throw }
finally { Save-Report }
