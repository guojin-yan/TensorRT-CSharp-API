# 本地候选 4.0.1-dev.20261209.4

此候选修正 n Classify 默认 Half 卷积策略，保留全部实际验收及失败记录，不构成发布通过。

- Core 15 框架与 Tools 实际打包通过，46 组 DLL/XML 审计通过；DocFX 1901 文件、零警告，生成站点已清理。四个本地 nupkg 的 Apache-2.0 声明与 vendor 白名单检查通过。
- 完整 ProjectQuality 为 2357 通过、2 项 opt-in GPU 测试跳过、0 失败；Linux 98 项合同/缓存/结果/统计纯托管测试全部通过。另独立启用真实 GPU 读回负向测试，1 项通过、无跳过。
- Windows FP32 和混合 FP16 Profile 各 35 例通过直接 ORT 与 `.pt` 比较；FP32 扩展 28 例通过。FP16 扩展的 Pose 竖图失败：参考零个结果，首卷积 Half 返回 score=0.2511448 的检测。`windows-seven-extended-fp16.json` 保持 failed。
- `windows-pose-policy-sweep.json` 和 `candidate4-pose-policy-sweep.json` 验证固定 n 最终关键点分支 `/model.23/one2one_cv4_kpts.0/Conv`，两平台各九个 Profile/扩展输入均满足原阈值。源码据此修正策略，后续 `.5` 从新包重新验收。
- `offline-negative-diagnostics.json` 来自 network=none、无 GPU/无 vendor 挂载的独立 Ubuntu 容器，正确区分缺 Bridge、ABI=999 和缺 vendor runtime；临时容器和部署副本已核归属清理。这是复制部署故障证明，不冒充 PackageReference 运行证明。

首轮 Bridge 因传入了 flat native 目录而被放到 nupkg 根，尚未开始 GPU 即失败；修正本地包布局后清空全部受影响消费者与隔离缓存再恢复。`bridge-layout-first-attempt-and-cleanup.json` 保留证据，候选创建脚本已在写入前拒绝该目录层级。

主机临时清理移除了保留历史时间戳的部分任务文件，恢复使用原源码哈希与现存归档 SHA512；没有修改用户源码或全局缓存。相关环境恢复报告保留。新临时源码副本更新时间戳，Linux 测试宿主通过 `dotnet DLL` 运行且不需要 native apphost。

Windows `.4` 生命周期/长测/应用批次在矩阵失败后停止，Linux `.4` 全量 GPU 批次未开始；不能将其他版本的通过写成本版本已执行。另一物理 GPU 仍缺失，24 个计划门禁没有晋级。六个用户副本文件保留。
