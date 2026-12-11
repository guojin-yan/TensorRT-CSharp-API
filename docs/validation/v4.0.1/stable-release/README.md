# 4.0.1 正式发布准备

用户于 2026-12-11 明确指示“那接下来可以发布了”，授权提交当前 4.0.1 实现、创建 Tag、上传正式包及 Release。原许可评审豁免文件只证明其当时的决定，不替代这次独立的发布授权。

本轮本地正式版本号 `4.0.1` 已重新打包 Core、可选 Tools、符号包及 Windows TensorRT 10.11/CUDA 12.9 Bridge。两份包 README 与被审查源码字节一致。独立消费者从空缓存和单一本地源恢复，Core 只引用 Core/Bridge，Tools 额外引用 Tools，没有项目引用。

- [Core 数值与零分配往返](core-numeric.json)、[动态输出](core-dynamic.json)、[混合输入](core-mixed.json)、[Host Shape](core-host-shapes.json)通过。
- [Tools 合成七任务](tools-controls.json)完成 81 次 GPU 执行、128 次上传前拒绝及违规输出恢复；[严格预算](budget-diagnostics.json)完成 12 条诊断检查。这些是正式版本号的合成模型回归，不是新的官方模型精度矩阵。
- [发布合同测试](release-contracts.trx)为 87 通过、0 失败、0 跳过。[初轮](release-contracts-initial.trx)保留工程脚本数量说明过期导致的一项失败；修正说明后完整定向套件通过。
- [工作流检查](workflow-contract-report.json)为 300/300 通过。Core/Bridge 正式发布入口也验证相同提交的 4.0.1 readiness artifact。
- Tools 包与静态测试报告分别上传为独立 artifact，包下载后保持发布步骤使用的平铺路径；[相关 readiness 合同回归](tools-publication-path.trx)为 19/19 通过、0 跳过。云端实际打包与上传结果随后另行记录。
- [编译 XML 与 DocFX](documentation/documentation-and-cleanup.json)通过，包含正式版本说明、中英文 API 页面和 Tools API；零警告、零错误，临时站点已删除。[包 README 检查](package-readmes.json)通过。
- [源码连续性](source-continuity.json)逐一绑定原候选的 942 个产品输入和 425 个 native 输入；只允许根 README 与 Tools 包 README 的发布文档变化。171 项文本输入在 Git 检出时规范化 CRLF 为 LF，单独记录规范化哈希。历史验收证据通过 `.gitattributes` 保持原始字节，原候选清单与原结果未被改写。
- [本地 readiness 校验](readiness-verifier-local.json)为 21 项通过、1 项明确用户豁免，共校验 361 条门禁证据引用；导出器另验证当前产品与 native 源码连续性。第二物理 GPU 子项仍是用户豁免、未执行。

Windows 本轮继续采用[显式厂商 DLL 目录设置](consumer-loader-fixture.json)，没有修改产品程序集或覆盖包内 native Bridge。[未配置该设置的首次启动失败](initial-runtime-loader-failure.json)保留，未宣称裸启动已取得资格。官方七任务 252/252 的精度资格仍以 [candidate15 原始矩阵](../official-matrix-15/precision-matrix-summary.json)限定平台、模型、精度与阈值；可选 TF32 未获资格。

正式仓库原先没有 Windows Runner。本轮在当前电脑注册任务专用、单次使用的 Windows x64 Runner，构建工作区与 NuGet/临时缓存全部定向 E 盘本任务目录。机器已安装六个 Windows Bridge 目标所需的 NVIDIA SDK；Linux 矩阵沿用正式工作流的托管构建通道。发布认证是否成功以 OIDC 登录及实际上传结果为准。

本地已用完的构建目录、包缓存、消费者和合成 Engine 共约 1.98 GB 已从活动任务目录移出。自动审批拒绝删除（`blocked by policy`），按用户要求集中在 [手动删除清单](manual-delete-bundle.json)指定目录；[移动记录](local-intermediate-cleanup.json)与[生成目录记录](generated-artifacts-moved.json)保留。代码、验收证据、用户原文件及六个 `*-副本.md` 均保留。仍需使用的 Runner、质量测试输出和稳定 feed 在结束后再处理。

本页记录的是发布准备。正式 NuGet/Release 上传、Tag 创建及两个发布后消费者门禁须以随后真实工作流和公开包消费记录为准。
