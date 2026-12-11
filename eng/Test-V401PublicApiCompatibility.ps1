[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$TemporaryRoot,
    [Parameter(Mandatory=$true)][string]$BaselinePackage,
    [Parameter(Mandatory=$true)][string]$ReferencePackageCache,
    [Parameter(Mandatory=$true)][string]$CandidateManifest,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory
)
$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$temporary = [IO.Path]::GetFullPath($TemporaryRoot)
$evidence = [IO.Path]::GetFullPath($EvidenceDirectory)
$baseline = (Resolve-Path -LiteralPath $BaselinePackage).Path
$manifestPath = (Resolve-Path -LiteralPath $CandidateManifest).Path
if (Test-Path -LiteralPath $temporary) { throw 'API compatibility temporary root must be new.' }
if ($evidence -eq $temporary -or $evidence.StartsWith($temporary+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must survive cleanup.' }
if ([IO.Path]::GetPathRoot($temporary) -ne [IO.Path]::GetPathRoot($repository)) { throw 'Use a temporary directory on the repository drive.' }
$candidate = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($candidate.version -notmatch '^4\.0\.1-dev\.\d{8}\.\d+$') { throw 'Expected a recorded local 4.0.1 development candidate.' }
foreach ($file in $candidate.sourceFiles) {
    if ((Get-FileHash -LiteralPath (Join-Path $repository $file.path) -Algorithm SHA256).Hash.ToLowerInvariant() -ne $file.sha256) { throw "Candidate source changed: $($file.path)" }
}
[IO.Directory]::CreateDirectory($temporary) | Out-Null
[IO.Directory]::CreateDirectory($evidence) | Out-Null
$owner = [guid]::NewGuid().ToString('N')
Set-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Value $owner -Encoding utf8
$saved = @{}
$variables = @('TEMP','TMP','DOTNET_CLI_HOME','NUGET_PACKAGES','NUGET_HTTP_CACHE_PATH','NUGET_PLUGINS_CACHE_PATH','NUGET_SCRATCH','DOTNET_SKIP_FIRST_TIME_EXPERIENCE','DOTNET_CLI_TELEMETRY_OPTOUT','DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE','MSBUILDDISABLENODEREUSE','DOTNET_CLI_USE_MSBUILD_SERVER')
foreach ($name in $variables) { $saved[$name]=[Environment]::GetEnvironmentVariable($name) }
$report = [ordered]@{schemaVersion=1;status='running';candidateVersion=$candidate.version;baselinePackage=$baseline;baselinePackageSha256=(Get-FileHash -LiteralPath $baseline -Algorithm SHA256).Hash.ToLowerInvariant();candidateManifestSha256=(Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant();productSourceFiles=$candidate.sourceFiles.Count;productSourceMatchesCandidate=$true;scope='Core public managed API compatibility, rebuilt from frozen candidate sources; not a new runtime or package-consumer run';comparison=@();negativeControl=$null;temporaryRoot=$temporary;owner=$owner;cleanupCompleted=$false;noPublish=$true;releaseGatesPromoted=$false}
function Run-DotNet([string[]]$Arguments,[string]$Log) {
    & dotnet @Arguments *> $Log
    if ($LASTEXITCODE -ne 0) {
        $report.failedCommand=[pscustomobject]@{arguments=$Arguments;exitCode=$LASTEXITCODE;logSha256=(Get-FileHash -LiteralPath $Log -Algorithm SHA256).Hash.ToLowerInvariant();lastLines=@(Get-Content -LiteralPath $Log -Tail 80 | ForEach-Object { [string]$_ })}
        Get-Content -LiteralPath $Log -Tail 18 | Write-Host
        throw "dotnet failed: $($Arguments[0]); see $Log"
    }
}
function Escape-Xml([string]$value) { [Security.SecurityElement]::Escape($value) }
function Make-ValidationProject([string]$Path,[string[]]$Left,[string[]]$Right,[string[]]$LeftReferences,[string[]]$RightReferences) {
    $leftItems = ($Left | ForEach-Object { '<Left Include="'+(Escape-Xml $_)+'" />' }) -join "`n"
    $rightItems = ($Right | ForEach-Object { '<Right Include="'+(Escape-Xml $_)+'" />' }) -join "`n"
    # The task maps each references item to one assembly by array index. Each
    # item contains a comma-separated list of reference files for that assembly.
    $leftReferenceList = Escape-Xml ($LeftReferences -join ',')
    $rightReferenceList = Escape-Xml ($RightReferences -join ',')
    $leftRefs = ($Left | ForEach-Object { '<LeftReference Include="'+$leftReferenceList+'" />' }) -join "`n"
    $rightRefs = ($Right | ForEach-Object { '<RightReference Include="'+$rightReferenceList+'" />' }) -join "`n"
    @"
<Project>
  <UsingTask TaskName="Microsoft.DotNet.ApiCompat.Task.ValidateAssembliesTask" AssemblyFile="$(Escape-Xml $taskAssembly)" />
  <ItemGroup>$leftItems $rightItems $leftRefs $rightRefs</ItemGroup>
  <Target Name="Validate">
    <Microsoft.DotNet.ApiCompat.Task.ValidateAssembliesTask LeftAssemblies="@(Left)" RightAssemblies="@(Right)"
      LeftAssembliesReferences="@(LeftReference)" RightAssembliesReferences="@(RightReference)"
      RoslynAssembliesPath="$(Escape-Xml $roslyn)" CreateWorkItemPerAssembly="true"
      RespectInternals="false" EnableStrictMode="false" EnableRuleAttributesMustMatch="true"
      EnableRuleCannotChangeParameterName="true" GenerateSuppressionFile="false" NoWarn="" />
  </Target>
</Project>
"@ | Set-Content -LiteralPath $Path -Encoding utf8
}
try {
    $env:TEMP=Join-Path $temporary 'temp'; $env:TMP=$env:TEMP
    $env:DOTNET_CLI_HOME=Join-Path $temporary 'dotnet-home'
    $env:NUGET_PACKAGES=Join-Path $temporary 'packages'
    $env:NUGET_HTTP_CACHE_PATH=Join-Path $temporary 'nuget-http'
    $env:NUGET_PLUGINS_CACHE_PATH=Join-Path $temporary 'nuget-plugins'
    $env:NUGET_SCRATCH=Join-Path $temporary 'nuget-scratch'
    $env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE='1'; $env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
    $env:DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE='true'; $env:MSBUILDDISABLENODEREUSE='1'; $env:DOTNET_CLI_USE_MSBUILD_SERVER='0'
    [IO.Directory]::CreateDirectory($env:TEMP) | Out-Null
    $source=Join-Path $temporary 'source'; $artifacts=Join-Path $temporary 'build'; $old=Join-Path $temporary 'baseline'
    [IO.Directory]::CreateDirectory($source) | Out-Null
    $paths=@('src/JYPPX.Shared','src/JYPPX.CudaSharp','src/JYPPX.TensorRtSharp','Directory.Build.props','Directory.Build.targets','global.json')
    $files=@(& git -C $repository ls-files -- @paths)+@(& git -C $repository ls-files --others --exclude-standard -- @paths)
    $sourceHashes=@(foreach($relative in ($files | Sort-Object -Unique)) {
        $path=Join-Path $repository $relative
        if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Source links are not allowed.' }
        $destination=Join-Path $source $relative
        [IO.Directory]::CreateDirectory((Split-Path -Parent $destination)) | Out-Null
        Copy-Item -LiteralPath $path -Destination $destination
        [IO.File]::SetLastWriteTimeUtc($destination,[DateTime]::UtcNow)
        [pscustomobject]@{path=$relative;sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()}
    })
    $report.sourceFiles=$sourceHashes
    $configuration=Join-Path $temporary 'RestoreOnly.config.xml'
    '<configuration><packageSources><clear/><add key="readonly-existing-archives" value="'+(Escape-Xml ([IO.Path]::GetFullPath($ReferencePackageCache)))+'" /></packageSources></configuration>' | Set-Content -LiteralPath $configuration -Encoding utf8
    $project=Join-Path $source 'src\JYPPX.TensorRtSharp\JYPPX.TensorRtSharp.csproj'
    Run-DotNet @('restore',$project,'--artifacts-path',$artifacts,'--configfile',$configuration,'--disable-parallel',"-p:JYPPXPackageVersion=$($candidate.version)") (Join-Path $temporary 'restore.log')
    Run-DotNet @('build',$project,'-c','Release','--no-restore','--artifacts-path',$artifacts,"-p:JYPPXPackageVersion=$($candidate.version)",'-p:UseSharedCompilation=false','-m:1') (Join-Path $temporary 'build.log')
    $sdkVersion=(& dotnet --version).Trim()
    $sdkList=@(& dotnet --list-sdks)
    $sdkLine=@($sdkList | Where-Object { $_.StartsWith($sdkVersion+' [',[StringComparison]::Ordinal) })
    if ($sdkLine.Count -ne 1 -or $sdkLine[0] -notmatch '\[([^\]]+)\]') { throw 'Cannot locate the current SDK.' }
    $sdkRoot=Join-Path $Matches[1] $sdkVersion
    $taskAssembly=Join-Path $sdkRoot 'Sdks\Microsoft.NET.Sdk\tools\net10.0\Microsoft.DotNet.ApiCompat.Task.dll'
    $roslyn=Join-Path $sdkRoot 'Roslyn\bincore'
    if (-not(Test-Path -LiteralPath $taskAssembly)) { throw 'This validator requires the SDK ApiCompat task for net10.0.' }
    $report.tool=[pscustomobject]@{sdk=$sdkVersion;taskAssembly=$taskAssembly;sha256=(Get-FileHash -LiteralPath $taskAssembly -Algorithm SHA256).Hash.ToLowerInvariant();suppressions=@();publicApisOnly=$true;parameterNamesChecked=$true;attributesChecked=$true;additionsAllowed=$true}
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip=[IO.Compression.ZipFile]::OpenRead($baseline)
    try {
        $nuspec=@($zip.Entries | Where-Object FullName -Like '*.nuspec')
        if ($nuspec.Count -ne 1) { throw 'Baseline nuspec count is invalid.' }
        $reader=[IO.StreamReader]::new($nuspec[0].Open())
        try { [xml]$metadata=$reader.ReadToEnd() } finally { $reader.Dispose() }
        if ($metadata.package.metadata.id -ne 'JYPPX.TensorRT.CSharp.API' -or $metadata.package.metadata.version -ne '4.0.0') { throw 'Expected the original 4.0.0 Core package.' }
        foreach($entry in $zip.Entries | Where-Object { $_.FullName -match '^lib/[^/]+/JYPPX\.(Shared|CudaSharp|TensorRtSharp)\.dll$' }) {
            $destination=Join-Path $old $entry.FullName
            [IO.Directory]::CreateDirectory((Split-Path -Parent $destination)) | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$destination,$false)
        }
    } finally { $zip.Dispose() }
    $frameworks=@(Get-ChildItem -LiteralPath (Join-Path $old 'lib') -Directory | ForEach-Object Name | Sort-Object)
    if ($frameworks.Count -ne 15) { throw 'Expected all 15 original target frameworks.' }
    $assemblies=@('JYPPX.Shared','JYPPX.CudaSharp','JYPPX.TensorRtSharp')
    $net8References=@()
    foreach($framework in $frameworks) {
        $left=@($assemblies | ForEach-Object { Join-Path $old "lib\$framework\$_.dll" })
        $right=@($assemblies | ForEach-Object { Join-Path $artifacts "bin\$_\release_$framework\$_.dll" })
        foreach($path in $left+$right) { if (-not(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing assembly: $path" } }
        $referenceLog=Join-Path $temporary ("references-$framework.json")
        Run-DotNet @('msbuild',$project,'-nologo','-v:quiet','-m:1','-t:ResolveReferences',"-p:TargetFramework=$framework",'-p:Configuration=Release',"-p:ArtifactsPath=$artifacts",'-p:BuildProjectReferences=false','-p:UseSharedCompilation=false',"-p:JYPPXPackageVersion=$($candidate.version)",'-getItem:ReferencePath') $referenceLog
        $referenceText=Get-Content -LiteralPath $referenceLog -Raw
        $referenceData=$referenceText.Substring($referenceText.IndexOf('{'),$referenceText.LastIndexOf('}')-$referenceText.IndexOf('{')+1) | ConvertFrom-Json
        $references=@($referenceData.Items.ReferencePath | ForEach-Object { [string]$_.Identity } | Sort-Object -Unique)
        $references=@($references | Where-Object { -not $_.StartsWith($artifacts+'\',[StringComparison]::OrdinalIgnoreCase) })
        if ($framework -eq 'net8.0') { $net8References=$references }
        $validationProject=Join-Path $temporary ("validate-$framework.proj")
        Make-ValidationProject $validationProject $left $right ($references+$left) ($references+$right)
        $log=Join-Path $temporary ("validate-$framework.log")
        Run-DotNet @('msbuild',$validationProject,'-nologo','-v:minimal','-t:Validate','-m:1') $log
        $validationText=Get-Content -LiteralPath $log -Raw
        if ($validationText -match '\bCP\d{4}\b') { throw 'ApiCompat diagnostics must not be ignored.' }
        $report.comparison+=@([pscustomobject]@{targetFramework=$framework;status='passed';logSha256=(Get-FileHash -LiteralPath $log -Algorithm SHA256).Hash.ToLowerInvariant();referenceFiles=$references;assemblies=@(for($i=0;$i -lt $assemblies.Count;$i++){[pscustomobject]@{name=$assemblies[$i];baselineSha256=(Get-FileHash -LiteralPath $left[$i] -Algorithm SHA256).Hash.ToLowerInvariant();candidateRebuildSha256=(Get-FileHash -LiteralPath $right[$i] -Algorithm SHA256).Hash.ToLowerInvariant()}})})
    }
    foreach($kind in @('Baseline','Broken')) {
        $directory=Join-Path $temporary ('control-'+$kind)
        [IO.Directory]::CreateDirectory($directory) | Out-Null
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework><AssemblyName>Api.Compatibility.Control</AssemblyName><UseSharedCompilation>false</UseSharedCompilation></PropertyGroup></Project>' | Set-Content -LiteralPath (Join-Path $directory ("Control$kind.csproj")) -Encoding utf8
        $(if($kind -eq 'Baseline'){'public class Probe { public int Value => 42; }'}else{'public class Probe { }'}) | Set-Content -LiteralPath (Join-Path $directory 'Probe.cs') -Encoding utf8
        Run-DotNet @('build',(Join-Path $directory ("Control$kind.csproj")),'-c','Release','--artifacts-path',(Join-Path $temporary 'controls'),"-p:RestoreConfigFile=$configuration",'-p:UseSharedCompilation=false','-m:1') (Join-Path $temporary ("control-$kind-build.log"))
    }
    $controlProject=Join-Path $temporary 'negative-control.proj'
    Make-ValidationProject $controlProject @((Join-Path $temporary 'controls\bin\ControlBaseline\release\Api.Compatibility.Control.dll')) @((Join-Path $temporary 'controls\bin\ControlBroken\release\Api.Compatibility.Control.dll')) $net8References $net8References
    $controlLog=Join-Path $temporary 'negative-control.log'
    & dotnet msbuild $controlProject -nologo -v:minimal -t:Validate -m:1 *> $controlLog
    $controlExit=$LASTEXITCODE
    $controlText=Get-Content -LiteralPath $controlLog -Raw
    if ($controlExit -eq 0 -or $controlText -notmatch 'CP0002' -or $controlText -notmatch 'Probe.Value') { throw 'ApiCompat did not reject the known removed-property control.' }
    $report.negativeControl=[pscustomobject]@{status='passed';expectedFailureExitCode=$controlExit;diagnostic='CP0002';removedMember='Probe.Value';logLines=@(Get-Content -LiteralPath $controlLog | ForEach-Object { [string]$_ });logSha256=(Get-FileHash -LiteralPath $controlLog -Algorithm SHA256).Hash.ToLowerInvariant()}
    $report.buildLogLastLines=@(Get-Content -LiteralPath (Join-Path $temporary 'build.log') -Tail 6 | ForEach-Object { [string]$_ })
    $report.status='passed'
} catch { $report.status='failed'; $report.failure=$_.Exception.Message; throw }
finally {
    $report.recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('O')
    if ((Resolve-Path -LiteralPath $temporary).Path -ne $temporary -or (Get-Item -LiteralPath $temporary -Force).Attributes -band [IO.FileAttributes]::ReparsePoint -or (Get-Content -LiteralPath (Join-Path $temporary 'owner.txt') -Raw).Trim() -ne $owner -or @(Get-ChildItem -LiteralPath $temporary -Recurse -Force | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) { throw 'Cleanup ownership/path/link mismatch.' }
    $report.cleanupFileCount=@(Get-ChildItem -LiteralPath $temporary -Recurse -File -Force).Count
    $report.cleanupLogicalBytes=(Get-ChildItem -LiteralPath $temporary -Recurse -File -Force | Measure-Object Length -Sum).Sum
    $report | ConvertTo-Json -Depth 9 | Set-Content -LiteralPath (Join-Path $evidence 'public-api-compatibility.json') -Encoding utf8
    foreach($name in $variables) { [Environment]::SetEnvironmentVariable($name,$saved[$name]) }
    Remove-Item -LiteralPath $temporary -Recurse
    $report.cleanupCompleted=-not(Test-Path -LiteralPath $temporary)
    $report | ConvertTo-Json -Depth 9 | Set-Content -LiteralPath (Join-Path $evidence 'public-api-compatibility.json') -Encoding utf8
}
[pscustomobject]@{status=$report.status;targetFrameworks=$report.comparison.Count;assemblies=$report.comparison.Count*3;negativeControl=$report.negativeControl.status;cleanupCompleted=$report.cleanupCompleted}
