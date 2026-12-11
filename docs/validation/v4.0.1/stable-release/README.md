# 4.0.1 正式发布与验证记录

用户于 2026-12-11 明确指示“那接下来可以发布了”，授权提交当前 4.0.1 实现、创建 Tag、上传正式包及 Release。原许可评审豁免文件只证明其当时的决定，不替代这次独立的发布授权。

截至 2026-12-11，Core、18 个 Bridge、可选 Tools 共 20 个 NuGet 包及 [GitHub Release v4.0.1](https://github.com/guojin-yan/TensorRT-CSharp-API/releases/tag/v4.0.1) 已公开，Tag 指向 `84085a308b08e9810874411d7fce407c94679de8`。[公开清单](post-publish/publication-inventory/public-package-inventory.json)核对了全部 20 个公开包的版本、源码提交及 Release 的 20 个附件。[两个发布后门禁](post-publish/post-publish-gates.json)均已通过；[当前状态](post-publish/publication-status.json)单独记录，不改写历史候选的状态。

[云端 readiness](cloud-readiness-run.json)通过。当前电脑的单次 Windows Runner 完成六个 Bridge 目标，[Windows 构建](windows-build-success.json)与两个 Linux 构建通道全部成功。Runner 已自动注销；`E:\v401w` 已移入手动删除目录，原路径已不存在。[Windows 证书核对](windows-consumer-certificate-preservation.json)确认用户原有签名证书没有变化。

[主发布工作流](https://github.com/guojin-yan/TensorRT-CSharp-API/actions/runs/48733311481)第二次执行完成全部打包及 19 包上传，随后用 Tag 查询刚创建的 draft 返回 404，使工作流保持失败。核对 Tag、20 个附件与既有 draft ID 后，通过数字 ID 公开原 Release，[恢复记录](release-publication-recovery.json)保留完整边界。工作流已修正 draft ID 查询，[回归测试](release-draft-id-regression.trx)为 35/35；没有重跑或替换已公开发布物。独立的 [docs-release 运行](https://github.com/guojin-yan/TensorRT-CSharp-API/actions/runs/48755286797)已部署 [API 文档站点](https://guojin-yan.github.io/TensorRT-CSharp-API/)，构建零警告、零错误。[部署证据](post-publish/documentation-deployment.json)和 [6 项公开页面检查](post-publish/documentation-site-probe.json)通过，包括新 API、中英文指南、版本说明以及与本地 SHA256 一致的公开验证汇总。

[Tools 工作流](tools-cloud-package-run.json)完成打包及 106/106 静态测试。初次 [OIDC 登录](tools-oidc-initial-failure.txt)因策略未匹配 `package-tools.yml` 被 NuGet 拒绝；用户确认后建立限定正式仓库、该工作流、`production-release` 环境及精确 Tools 包 ID 的[策略](post-publish/tools-trusted-publishing-request.json)。第二次执行完成真实 OIDC 登录、Tools 和符号包上传，[成功记录](post-publish/tools-publish-success.json)保留，未使用长期 API key。NuGet 公共源已可恢复 Tools，HEAD 与 GET 的可见性差异另见[探针修正](post-publish/tools-feed-probe-correction.json)。

[Core 公开包消费者](post-publish/core-2/public-consumer.json)从空缓存和唯一 NuGet.org 源恢复 Core/Bridge，数值往返、动态输出、混合 Host/Device 命名 Add/Sub 及 Host Shape GPU 检查全部通过。没有项目引用或产品 native 覆盖，Windows 仍使用[显式厂商 DLL 目录 fixture](post-publish/consumer-loader-fixture.json)。首轮只因 fixture 准备失败而终止，尚未进行包恢复或 GPU 执行，[原记录](post-publish/core-1/fixture-preparation-failure.json)保留。

Tools 发布后验证使用七个新导出的端到端 ONNX 和 13 个 direct `.pt` 图像参考，导出/ORT 检查通过。因导出环境指纹变化，本轮 ONNX 字节不同于 candidate15；[来源记录](post-publish/official-input-provenance.json)明确区分。[公开 Tools 消费者](post-publish/tools-1/public-consumer.json)已完成数值回归、[FP32 七任务](post-publish/tools-1/seven-fp32.json)和 [mixed-FP16 七任务](post-publish/tools-1/seven-fp16.json)。[汇总](post-publish/tools-1/public-tools-summary.json)记录 14 个新 Engine 构建与重载、26 组参考比较、78 条 Host/Device/带 padding 行图像路径及 104 项合同负向检查。14 份 Inspector/缓存元数据和哈希保留，Engine/ONNX 二进制不入库。[复现脚本](post-publish/recipes/README.md)保留。

本次发布后 GPU 验证在 Windows x64、TensorRT 10.11、CUDA 12.9 执行，没有重新执行 Linux 发布后矩阵。历史双平台矩阵继续按原环境和输入限定。mixed-FP16 的每个新 Engine 均有一个实际 FP16 卷积输出，其余 FP32 层的完整 Inspector 记录可查；不把该路径描述为全 FP16。TF32 均禁用。第二物理 GPU 和额外许可评审继续按用户豁免记录，未标记为已执行测试或已完成评审。

所有本次已用完的导出环境、Windows 工作区、Runner、包缓存、临时消费者、Engine 和最终任务目录均已按绝对路径及归属核对后移入用户手动删除目录。[最新清单](post-publish/manual-delete-bundle-current.json)记录 60,584 个文件、8,925,908,052 字节（约 8.31 GiB），统一位于 `E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-delete-bundle-15`；[Tools 运行产物归并](post-publish/public-tools-runtime-consolidation.json)和 [最终归并](post-publish/final-local-cleanup.json)保留来源。原活动任务目录及 `E:\v401w` 均已不存在。曾因自动审批拒绝递归删除（`blocked by policy`）而采用用户指定的集中移动方式，本轮没有重试删除。同盘移动尚未释放空间，需用户手动删除集中目录。六份用户副本哈希保持一致，代码、验收证据及用户原有目录保留。以下段落保留发布准备阶段的验证范围和清理记录。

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

正式 NuGet/Release、Tag 与发布后消费者状态以上方当前记录为准；发布准备阶段与历史候选的验证范围保持独立。
