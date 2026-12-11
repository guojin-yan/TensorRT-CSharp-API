# 预算拒绝的预计字节与上限诊断（2026-12-10）

本轮修复计划 `05` §7 第 13 项的诊断缺口。原候选 `.10` 的预算拒绝正确，但实际运行的 11 条路径都没有同时报告预计字节和上限。代码修复形成 `4.0.1-dev.20261210.11`，随后修正根 README 中与用户“无需评审”决定不符的旧文案，重新打包为 `4.0.1-dev.20261210.12`。两个候选的运行时代码完全相同；报告分别保留其真实版本。

Core 的 Host/Device 输入与 Host 输出拒绝增加字节数、配置上限及适用的张量名。Tools 预检增加输入 Shape、输出载荷及 Host/Device 预算；构造时的预留不足也报告数值。Native 输出 allocator 在原拒绝分支报告请求大小、对齐、分配字节、存活字节、扩容峰值与限制。公共签名、15 个目标框架、异常类型、错误 code、预算默认值和分配判定未改。数字使用与区域设置无关的格式。

Windows x64、RTX 3060 Laptop、驱动 576.02、CUDA 12.9、TensorRT 10.11.0.33 上已执行：

| 验证 | 实际结果 |
| --- | --- |
| 修改前后相同的 11 条真实 Session 路径 | 异常类型与错误 code 一致；字节诊断由全部缺失变为完整 |
| 新增构造预留检查，总计 12 条严格诊断 | 源码及 `.11`/`.12` 独立包消费者均通过；使用 `ar-SA` 区域验证固定数字格式 |
| 精确接受边界与小 Shape 恢复 | 输入 49152 B、Host 输出 65536 B、Device 预检要求 66560 B 可接受；预检拒绝后同 Session 小图可运行，借用资源仍有效 |
| Native 对齐拒绝 | 请求 65536 B，对齐 512 B，实际需要 66047 B，超过 65536 B 限制；未分配新输出 |
| Native 扩容拒绝 | 旧缓冲 4607 B + 新分配 66047 B = 峰值 70654 B，超过 66560 B 限制；旧输出保留到 Dispose，随后归零 |
| 现有专项质量测试 | 130 通过、0 失败、0 跳过；包括实际 GPU 读回及 cudaMalloc/D2H/completion/detach 调用边界注入，无硬件故障注入 |
| Core API 兼容性 | `.11` 的 15 框架、45 程序集与实际 4.0.0 包对比通过；删除属性负向控制正确 CP0002；`.12` 仅 README 改变，没有重复声称新的 API 比较 |
| `.12` 独立 PackageReference | Core-only Add/Sub、NonZero、类型化/锁页往返及 Tools 的预算/结果失败恢复通过；128 次预期结果失败、128 次恢复及 GPU 阻塞时并发 Dispose 通过 |
| 实际包内容 | 46 个托管 DLL 资产与构建字节一致，Core/Bridge 包 README 与修正后源码一致，生产 Bridge 不含测试故障导出 |

`minimumDeviceBytes` 是 Tools 预检接受所需的最低预算，包含每输出 1024 B 余量，不是测量的 GPU 分配峰值。Core 的 `requiredAtLeastBytes` 是截至当前输出的累计载荷下界。Native 数字另按实际对齐和扩容存活关系验证。合成 Semantic/Detect 图只证明预算及错误路径，不证明官方 YOLO 正确率。

专项测试宿主先遗漏了仓库测试项目使用的 `RuntimeChecks.cs`，又因框架选择导致 adapter 未导入、实际测试数为零。这些记录均保留；补齐依赖并明确选择 net8.0 后，130 项才计入通过。API 外层命令的退出码继承了预期失败负向控制的 1；权威 API 报告为 passed，45 项比较和清理均完成，没有把退出码单独当作通过依据。

当前结果限定为 Windows 定向验证。新 native 诊断的 Linux 构建及包运行仍待执行；`.10` 的七任务精度和 Linux 报告、`.5` 的长测/规模/迁移报告保留原版本范围。第二物理 GPU 按用户决定继续 pending。24 项正式机器门禁没有晋级，没有创建 Tag、上传或发布包。

本轮已清理用完的源码快照、构建、NuGet 提取缓存、模型、Engine 和日志。为紧接的 Linux 验证保留两个字节已核验的 `.12` 托管包，共 16,184,936 B，位于 E 盘专用任务根；下一阶段使用完成后删除。没有在其他盘新增任务产物，共享 SDK、用户原文件和六个副本保留。

关键证据：[汇总](stage-summary.json)、[修改前](before-budget-diagnostics.json)、[修改后](after-budget-diagnostics.json)、[前后比较](before-after-comparison.json)、[130 项测试](focused-quality-summary.json)、[API 比较](api-compat/public-api-compatibility.json)、[最终候选包消费](candidate12/package-consumer-runtime-summary.json)、[包内容](candidate12/package-payload-audit.json)、[清理](final-windows-cleanup.json)、[下阶段所需输入](linux-next-stage-inputs.json)、[保全复核](final-preservation-audit.json)。
