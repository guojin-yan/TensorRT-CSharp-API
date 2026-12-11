# .15 图内可选控制输入：Windows 独立包验证

候选 `4.0.1-dev.20261210.15` 已接入合同声明的 `target_size`、`score_threshold`、`requested_max_detections`、`mask_threshold` 和 `top_k`。目标尺寸使用独立、有界的值 Profile；Builder 为形状输入设置 Profile，并在缓存独立重载时核对。Engine 身份 schema 3 记录控制范围与默认值。Host/Device 图像入口都传入控制值，结果按本次阈值和数量校验。

Windows x64、RTX 3060 Laptop、驱动 576.02、TensorRT 10.11.0.33、CUDA 12.9.41 的实际独立包完成：

- 七种合成任务布局、五类控制、81 次 GPU 运行、128 次上传前拒绝；控制值在图内改变分数、数量、Mask、分类和目标尺寸相关输出。
- 目标值域缓存身份变化、命中及独立重载；图像和控制的合计输入预算在 788 字节通过、787 字节拒绝，随后小图恢复。
- 三种真实 GPU 结果违反有效阈值/数量/Top-K 的失败与同 Session 恢复；结果校验直接报错。
- 原 Core 命名 Add/Sub 两种混合方向、16 组 Host shape legacy/V2 Profile、1000 次动态输出稳态及 1005 次真实异步 allocator 回调、锁页四种载荷的临时分配 0。
- Tools 原有 12 条严格预算、128 次结果失败/128 次恢复、阻塞 GPU 与并发 Dispose。
- 186 项专项测试通过，0 失败、0 跳过，真实 GPU/故障选项开启。新增 Inspector/有效控制结果测试及构建服务布局检查均包含在内。

Core 及其构建定义的 833 个源文件与 `.14` 完全一致；15 框架、45 程序集的实际 4.0.0 API 比较继续引用 `.14` 范围，本轮未重复该编译。`.15` 仍实际构建并打包全部 Core 目标框架。Core/Tools/Bridge 包来自本轮冻结的 942 个产品文件；空缓存、仅本地 Feed 的两个消费者没有产品 ProjectReference，13 个消费/测试 DLL 或 native 文件与实际包逐字节一致。

当前机器运行显式使用任务私有的厂商 DLL 路径启动夹具；生产消费者未使用 native override，未把厂商 DLL 放入产品包。这些结果不扩大到未配置搜索目录的裸启动。合成图不是官方 YOLO 模型；本轮未重跑 Linux 或官方七任务精度矩阵，二者分别保留 `.12` 和 `.10` 的既有范围。

[第二物理设备测试豁免](../completion-audit/second-device-user-waiver.json)记录用户 2026-12-10 的明确放行，只适用于没有环境的跨物理设备负向子项；该测试未执行。同设备不同 context、输入/Stream 租约和完成生命周期要求继续保留。无新增待用户决策项。24 个正式门禁未晋级，未创建 Tag 或发布正式包。

开发首轮的 UInt8 中间张量限制已通过调整合成图为最终 UInt8 Cast 解决；构建服务旧源码快照已随经过验证的 Profile 回调扩展更新。原失败和修复后的通过分别保留，见 `development-findings.json` 及两个质量 TRX。

主要证据：

- [阶段与版本范围](stage-summary.json)
- [真实控制输入运行](package-controls.json)
- [独立包回归汇总](package-consumer-runtime-summary.json)
- [包字节来源与启动夹具](package-binary-provenance.json)
- [186 项专项测试](focused-quality-summary.json)
- [Core 源码连续性](core-source-continuity.json)
- [native 源码、生产及测试构建](native-source-and-build.json)
- [清理与保留核验](final-cleanup.json)

本轮核对绝对路径、归属、链接和活动进程后，累计删除 9702 个临时文件、2,689,851,841 逻辑字节（约 2.69 GB），包括开发图/Engine、包缓存、日志、启动夹具和构建产物。`.codex-tmp` 为空，源码相关目录没有遗留 bin/obj，未创建本轮容器，C/D 共享缓存与 SDK 未删除。942 个产品文件、425 个 native 源文件、2281 个原证据文件、1206 个历史阶段证据及六个副本哈希通过。
