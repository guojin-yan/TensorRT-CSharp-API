# .13 通用混合 Host/Device 输入验证

候选 `4.0.1-dev.20261210.13` 增加通用 `TensorRtDynamicOutputSession.RunMixed`。Host 与 caller-owned Device 张量按名称共同组成完整输入，沿用现有预算、Stream/Device 租约、输出分配器和同步完成边界。核心包继续独立消费，不依赖 YOLO。

本阶段为 Windows x64、RTX 3060 Laptop、TensorRT 10.11.0.33、CUDA 12.9.41 的实际验证；[冻结源码与包指纹](candidate13/candidate-build.json)记录 940 个产品文件。

| 验证 | 实测结果 | 证据 |
| --- | --- | --- |
| 命名双输入双输出 Add/Sub | L=1/2/8/1，Host-left/Device-right 与反向共八组逐项精确；空列表等价路径通过 | [mixed 包消费](package-core-mixed.json) |
| 输入与所有权 | 重复/缺失/未知名称、dtype、Shape、已释放资源、foreign context 拒绝；合计输入预算 32 B 边界、超限及恢复通过；真实 GPU 阻塞时 caller 释放包装器、并发 Run/Dispose 验证通过 | [mixed 源码运行](source-mixed-runtime.json)、[包消费汇总](package-consumer-runtime-summary.json) |
| 动态输出和既有 I/O | NonZero 稳态 1,000 次、实际异步回调 1,005 次、释放归零；原数值回归及四种载荷 pinned Float32 临时分配为零 | [动态输出](package-core-dynamic.json)、[数值与传输](package-core-numeric.json) |
| Tools 原路径 | 12 条严格预算检查、128 次结果校验失败和 128 次恢复、GPU 阻塞时并发 Dispose 通过 | [预算](package-budget-diagnostics.json)、[恢复](package-result-validation-recovery.json) |
| 专项测试 | 131 通过、0 失败、0 跳过，实际启用 GPU/fault opt-in；新增 mixed 分配、D2H、完成等待和 detach 故障边界 | [测试汇总](focused-quality-summary.json) |
| 公开 API | 15 框架、45 程序集与真实 4.0.0 Core 包兼容，删除属性负向控制正确失败 | [API 报告](api/public-api-compatibility.json) |

独立消费者使用空隔离包缓存、仅本地 Feed 和 PackageReference，未用产品 ProjectReference 或 native override。九项运行 DLL/native 均与实际包字节相符。生产和测试 Bridge 独立编译并检查 fault export 分离，见[二进制来源](package-binary-provenance.json)和[生产/测试分离](native-production-and-test-separation.json)。

本机最初启动在 TensorRT Runtime 创建前出现 delay-load SEH。成功验证显式使用任务私有 .NET 启动夹具，通过 `SetDefaultDllDirectories` / `AddDllDirectory` 配置已安装厂商库目录；完整夹具代码和 SHA 已保留在二进制来源报告。夹具未修改产品 DLL，也未打包厂商库。该证据不证明未配置 loader 的裸启动；[初始失败](initial-runtime-loader-failure.json)保留。

本轮没有执行 Linux 或官方七任务精度矩阵。最新完整官方精度矩阵仍属于 `.10`，Linux 定向包验证仍属于 `.12`。第二物理 GPU 项按用户决定保持 pending；额外人工资产评审按用户“无需评审”记录，不声称已进行人工评审。

复核计划发现 Tools 尚未支持合同声明的 `target_size`、`score_threshold`、`requested_max_detections`、`mask_threshold`、`top_k`。本阶段完成其通用混合输入基础；Builder/Session 的控制 Profile、值校验、图内执行及有效控制结果校验仍需实现，见[缺口记录](declared-control-gap.json)。旧固定控制图的七任务通过不能覆盖此项。

[清理报告](final-cleanup.json)确认核对 E 盘绝对路径、owner、链接和进程后，删除任务根中的 9,291 个文件、2,564,687,415 logical bytes；下载、Engine、包缓存、构建、日志及启动夹具均已用完并删除，`.codex-tmp` 为空。产品文件、原验收文件及六个用户副本的保全检查通过，未删除共享缓存或 SDK。24 个正式门禁保持 pending；未创建 Tag、上传包或发布。
