$ErrorActionPreference = 'Stop'
$workspace = 'E:\GitSpace\TensorRT-CSharp-API-4.0'
$taskRoot = Join-Path $workspace '.codex-tmp/v401-release-20261211'
$bundleRoot = Join-Path $workspace '.codex-tmp/v401-delete-bundle-15'
$destinationRoot = Join-Path $bundleRoot 'used-publication-files-20261211'
$repoRoot = Join-Path $workspace 'TensorRtSharp4.0'
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -cne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
if (Get-Process Runner.Listener,Runner.Worker -ErrorAction SilentlyContinue) { throw 'Runner is still active' }
function Assert-Child([string]$Path,[string]$Parent) {
    $absolute = [IO.Path]::GetFullPath($Path)
    $boundary = [IO.Path]::GetFullPath($Parent).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    if (-not $absolute.StartsWith($boundary,[StringComparison]::OrdinalIgnoreCase)) { throw "Path outside boundary: $absolute" }
    return $absolute
}
function Get-RegularInventory([string]$Path) {
    $items = [Collections.Generic.List[IO.FileInfo]]::new()
    $pending = [Collections.Generic.Stack[string]]::new()
    $root = Get-Item -LiteralPath $Path -Force
    if (($root.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Reparse root: $Path" }
    if (-not $root.PSIsContainer) { $items.Add($root) }
    else {
        $pending.Push($root.FullName)
        while ($pending.Count -gt 0) {
            foreach ($item in Get-ChildItem -LiteralPath $pending.Pop() -Force) {
                if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
                if ($item.PSIsContainer) { $pending.Push($item.FullName) } else { $items.Add($item) }
            }
        }
    }
    [pscustomobject]@{regularFiles=$items.Count; logicalBytes=[long](($items | Measure-Object -Property Length -Sum).Sum)}
}
New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null
$names = @('runner','runner-packages','nuget-http','cuda-cache','public-core-1','public-core-2')
$moves = [Collections.Generic.List[object]]::new()
foreach ($name in $names) {
    $source = Assert-Child (Join-Path $taskRoot $name) $taskRoot
    $destination = Assert-Child (Join-Path $destinationRoot $name) $bundleRoot
    if (-not (Test-Path -LiteralPath $source)) { continue }
    if (Test-Path -LiteralPath $destination) { throw "Destination already exists: $destination" }
    $inventory = Get-RegularInventory $source
    Move-Item -LiteralPath $source -Destination $destination
    $moves.Add([ordered]@{source=$source;destination=$destination;regularFiles=$inventory.regularFiles;logicalBytes=$inventory.logicalBytes;originalAbsent=(-not (Test-Path -LiteralPath $source))})
}
$report = [ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='moved-to-user-manual-delete-bundle';automaticDeletionPreviouslyRejected=$true;recursiveDeleteAttempted=$false;taskOwnerVerified=$true;absoluteBoundariesChecked=$true;linksFollowed=$false;moves=$moves;remainingPurpose='quality-managed for final contract checks; stable/feed for payload comparison; post-publish-official ONNX/raw references and test-public-consumers.ps1 for Tools public GPU consumer'}
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish/used-publication-files-cleanup.json') -Encoding utf8
$total = Get-RegularInventory $bundleRoot
@"
本目录可整体手动删除。

仅删除：$bundleRoot

2026-12-11 当前核查：
- 当前普通文件 $($total.regularFiles) 个，总逻辑字节 $($total.logicalBytes)（约 $([math]::Round($total.logicalBytes / 1GB,2)) GiB）；统计时未跟随链接。
- 本目录仅包含本任务已用完的构建工作区、临时消费者、下载、缓存、模型导出环境与 Engine。
- 自动审批曾拒绝删除（blocked by policy），按用户要求集中移入这里供手动删除；本轮没有再次尝试递归删除。
- 正式源码、验收证据、用户原文件和六个 *副本.md 均在目录之外。
- 当前电脑的单次 Windows Runner 已注销，工作进程已结束，其文件已移入本目录。
- 仍需使用的 Tools 公开包验证资产、质量测试输出和 stable/feed 保留在 v401-release-20261211，结束后处理。

不要删除外层 .codex-tmp 或 TensorRtSharp4.0 仓库。
"@ | Set-Content -LiteralPath (Join-Path $bundleRoot '可整体删除说明.txt') -Encoding utf8
$total = Get-RegularInventory $bundleRoot
$movedBytes = [long](($moves | ForEach-Object { $_['logicalBytes'] } | Measure-Object -Sum).Sum)
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='ready-for-user-manual-deletion';root=$bundleRoot;regularFiles=$total.regularFiles;logicalBytes=$total.logicalBytes;linksFollowed=$false;codeAndEvidenceOutsideBundle=$true;protectedCopyCount=6;ephemeralRunnerRegistered=$false;movedThisPassBytes=$movedBytes} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish/manual-delete-bundle-current.json') -Encoding utf8
[ordered]@{movedDirectories=$moves.Count;movedBytes=$movedBytes;bundleBytes=$total.logicalBytes;bundleGiB=[math]::Round($total.logicalBytes/1GB,2);bundleFiles=$total.regularFiles} | ConvertTo-Json
