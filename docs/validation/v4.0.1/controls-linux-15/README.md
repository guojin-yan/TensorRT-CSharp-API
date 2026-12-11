# 4.0.1 候选 .15：Linux 控制与生命周期补验

本轮在实际 Ubuntu 22.04.5 x64 容器和本机 RTX 3060 Laptop GPU 上运行 `4.0.1-dev.20261210.15`。Core/Tools 的四个 net8.0 DLL 与 Windows .15 验证记录逐字节相同，942 个产品源码及构建定义未改变。Linux Bridge 分别编译生产版本和故障注入版本；独立消费者使用实际 Ubuntu 22.04 私有开发包，不包含 NVIDIA 厂商库。

Core 和 Tools 消费者分别从空缓存、仅本地源恢复，没有产品 ProjectReference 或生产 Bridge 路径覆盖。容器断网、根文件系统只读，仓库和机器原有包缓存只读挂载；下载、SDK、工具链、Engine、日志、包缓存及构建输出集中在 E 盘本轮临时根。

| 验证 | 本轮结果 |
| --- | --- |
| Float32 pinned 往返与边界 | 四种载荷正确，复制路径临时托管分配均为 0 字节 |
| 命名双输入双输出动态 Add/Sub | Host、Device、双方向 mixed 输入及乱序名称验证通过 |
| Host shape tensor | 16 个真实 GPU 用例，legacy/V2 value profile 均通过 |
| Device/context 与生命周期 | 同设备不同 context 拒绝、借用内存/Stream、实际阻塞 GPU 时的并发 Run/Dispose 均通过 |
| 动态输出 | 1000 次稳态循环，1005 次非默认 Stream 异步分配回调，Dispose 后 live output bytes 为 0 |
| 七种合成任务布局与五类图内控制 | 81 次 GPU 运行、128 次前置拒绝，控制图结果违规拒绝及同 Session 恢复通过 |
| 预算与故障恢复 | 12 条严格字节诊断路径，128 次结果验证失败及 128 次恢复通过 |
| 定向质量测试 | GPU/fault opt-in 实际启用，186 通过、0 失败、0 跳过；包含 6 个真实 GPU/故障测试 |
| 包来源 | 13 项消费者二进制与包内容逐字节匹配 |
| 完整 Windows 源码质量套件 | 2,396 通过、0 失败、6 项 GPU opt-in 跳过；同六项已在上述 Linux 定向套件实际通过 |
| 文档与示例 | 精确 .15 包的 DLL/XML、DocFX metadata/site 均为 0 warning/error；中英文 22 段示例独立 PackageReference 编译通过 |

本轮把 `TensorIoSmokeRunner` 的私有 CUDA 夹具改为按平台装载 Driver/Runtime，移除了 Linux 的 Windows-only 跳过分支。未改变产品 API、目标框架或生命周期实现。

第二物理 GPU 负向测试按[用户明确豁免](../completion-audit/second-device-user-waiver.json)放行：未执行、未通过、非发布阻断；同设备不同 context 等要求继续保留并实际测试。此记录不覆盖其他发行版、官方七任务精度或最终发布矩阵。正式门禁仍按汇总索引保留状态，不创建 Tag、不上传正式包。

证据见[运行汇总](package-consumer-runtime-summary.json)、[定向测试](focused-quality-summary.json)、[二进制来源](package-binary-provenance.json)、[原生编译](native-source-and-build.json)、[文档验证](documentation-summary.json)和[脚本源码](reproduction-script-sources.json)。

完整源码套件的首次失败与修复后完整复验分别保留在[首次摘要](full-project-quality-first-summary.json)和[最终摘要](full-project-quality-summary.json)。修复范围为外置构建的仓库定位、已构建程序集的测试清单发现、临时目录的 NuGet 配置隔离及现行清单计数；历史精度场景仅更新当前源码维护记录并保留原始完整字节，没有重写历史 GPU 结果。

本阶段的[总结](stage-summary.json)已冻结验证范围。当前候选的官方七任务精度矩阵另在 `official-matrix-15` 推进，其新下载、参考数据和 Engine 仍在使用；未把准备或历史 .10 的通过计为 .15 官方运行通过。

本轮准备容器与 GPU 容器均已移除，测试进程已结束。四个已提取依赖原始包及 APT deb 已在使用后移除。后续 Windows 本地删除操作被自动审批以 `blocked by policy` 拒绝；其余本轮临时目录保留在 E 盘，绝对路径、归属、占用及执行策略限制见[清理记录](host-cleanup-policy-block.json)。代码、历史验收证据、用户原文件及六个 `*-副本.md` 保留。
