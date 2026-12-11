$ErrorActionPreference = 'Stop'
$workspace = 'E:\GitSpace\TensorRT-CSharp-API-4.0'
$repoRoot = Join-Path $workspace 'TensorRtSharp4.0'
$taskRoot = Join-Path $workspace '.codex-tmp/v401-release-20261211'
$bundleRoot = Join-Path $workspace '.codex-tmp/v401-delete-bundle-15'
$target = Join-Path $bundleRoot 'final-publication-task-20261211'
$evidenceRoot = Join-Path $repoRoot 'docs/validation/v4.0.1/stable-release/post-publish'
foreach ($pair in @(@($taskRoot,(Join-Path $workspace '.codex-tmp')), @($target,$bundleRoot))) {
    $path = [IO.Path]::GetFullPath($pair[0])
    $boundary = [IO.Path]::GetFullPath($pair[1]).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    if (-not $path.StartsWith($boundary,[StringComparison]::OrdinalIgnoreCase)) { throw "Path outside cleanup boundary: $path" }
}
if ((Get-Content -LiteralPath (Join-Path $taskRoot 'owner.txt') -Raw).Trim() -cne 'TensorRtSharp4.0-v401-publication-20261211') { throw 'Task ownership mismatch' }
if (Test-Path -LiteralPath $target) { throw 'Final cleanup destination already exists' }
$consumer = Get-Content -LiteralPath (Join-Path $evidenceRoot 'tools-1/public-tools-summary.json') -Raw | ConvertFrom-Json
$inventory = Get-Content -LiteralPath (Join-Path $evidenceRoot 'publication-inventory/public-package-inventory.json') -Raw | ConvertFrom-Json
$docs = Get-Content -LiteralPath (Join-Path $evidenceRoot 'documentation-deployment.json') -Raw | ConvertFrom-Json
if ($consumer.status -cne 'passed' -or $inventory.publicPackageCount -ne 20 -or $docs.status -cne 'success') { throw 'Required public validation/deployment is incomplete' }
$ownedProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine.Contains($taskRoot) })
if ($ownedProcesses.Count -ne 0) { $ownedProcesses | Select-Object ProcessId,Name; throw 'Task process is still using the temporary root' }
function Get-RegularInventory([string]$Root) {
    $pending = [Collections.Generic.Stack[string]]::new()
    $pending.Push($Root)
    $count = 0
    $bytes = [long]0
    while ($pending.Count -gt 0) {
        foreach ($item in Get-ChildItem -LiteralPath $pending.Pop() -Force) {
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
            if ($item.PSIsContainer) { $pending.Push($item.FullName) }
            else { $count++; $bytes += $item.Length }
        }
    }
    [pscustomobject]@{regularFiles=$count;logicalBytes=$bytes}
}
foreach ($root in @($taskRoot,$bundleRoot)) {
    if (((Get-Item -LiteralPath $root -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Cleanup root is a reparse point' }
}
$copies = Get-Content -LiteralPath (Join-Path $taskRoot 'protected-copies.json') -Raw | ConvertFrom-Json
foreach ($copy in $copies) {
    $path = Join-Path $repoRoot ('docs/articles/zh-cn/02-samples/' + $copy.name)
    if ((Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant() -cne $copy.sha256) { throw 'Protected copy changed' }
}
$taskInventory = Get-RegularInventory $taskRoot
Move-Item -LiteralPath $taskRoot -Destination $target
if (Test-Path -LiteralPath $taskRoot) { throw 'Active temporary root remains after move' }
@"
本目录可整体手动删除。

仅删除：$bundleRoot

2026-12-11：本任务已经完成公开包消费、七任务 GPU 验证、API 文档部署和验收证据保留。
已用完的 Windows 工作区、Runner、包缓存、下载、导出环境、测试构建、临时 Engine 和最终任务目录已集中移入本目录。
自动审批曾拒绝递归删除；本轮按用户要求仅集中移动，没有改用其他删除方式。
同盘移动不会释放磁盘空间，手动删除本目录后才会释放容量。
正式源码、验收证据、用户原文件及六个 *副本.md 位于目录之外。
不要删除外层 .codex-tmp 或 TensorRtSharp4.0 仓库。
"@ | Set-Content -LiteralPath (Join-Path $bundleRoot '可整体删除说明.txt') -Encoding utf8
$bundleInventory = Get-RegularInventory $bundleRoot
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='all-used-task-files-consolidated-for-user-manual-deletion';source=$taskRoot;destination=$target;sourceAbsent=$true;taskOwnerVerified=$true;absoluteBoundariesChecked=$true;linksFollowed=$false;filesMoved=$taskInventory.regularFiles;bytesMoved=$taskInventory.logicalBytes;automaticDeletionPreviouslyRejected=$true;recursiveDeleteAttempted=$false;diskBytesFreedBySameDriveMove=0;protectedCopies=6;productAndEvidencePreserved=$true;shortWindowsWorkspaceAbsent=(-not(Test-Path -LiteralPath 'E:\v401w'));remainingActiveTaskRoot=$null}|ConvertTo-Json -Depth 6|Set-Content -LiteralPath (Join-Path $evidenceRoot 'final-local-cleanup.json') -Encoding utf8
[ordered]@{schemaVersion=1;recordedAtUtc=[DateTimeOffset]::UtcNow.ToString('o');status='ready-for-user-manual-deletion';root=$bundleRoot;regularFiles=$bundleInventory.regularFiles;logicalBytes=$bundleInventory.logicalBytes;linksFollowed=$false;codeAndEvidenceOutsideBundle=$true;protectedCopyCount=6;ephemeralRunnerRegistered=$false;activePublicationTaskRootAbsent=$true;allUsedFilesConsolidated=$true;diskBytesFreedBySameDriveMove=0}|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $evidenceRoot 'manual-delete-bundle-current.json') -Encoding utf8
[ordered]@{status='all-used-files-moved';taskBytesMoved=$taskInventory.logicalBytes;bundleBytes=$bundleInventory.logicalBytes;bundleGiB=[math]::Round($bundleInventory.logicalBytes/1GB,2);activeTaskRootAbsent=$true}|ConvertTo-Json
