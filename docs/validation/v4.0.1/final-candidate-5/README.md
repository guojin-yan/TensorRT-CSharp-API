# 4.0.1-dev.20261209.5 发布前候选验收

此目录记录实际包和当前源码的本机验收。候选没有发布，计划的 24 项 release gates 未被自动晋级，`canCreateReleaseTag=false`。本候选的运行与清理批次已完成；后续仍须处理缓存初始化顺序限制和外部验收条件。

Core 保持独立、通用且无 YOLO 依赖。数值消费者只引用 Core 和匹配 Bridge，按名称提交 `left/right: Float32[L,4]`，在 L=1、2、8、1 检查 `sum/difference` 的全部元素。数据相关 NonZero 另外验证真实 allocator 回调。Tools 消费者只另装独立 Tools 包，从完整 UInt8 RGB NHWC 合同 ONNX 运行七任务。

| 验收 | 已完成证据与边界 |
| --- | --- |
| 打包与公开文档 | Core 15 框架、Tools net8.0、XML/README/PDB/snupkg；46 组实际 DLL/XML 审计通过，实际源码文件与候选快照一致 |
| 纯托管质量 | Windows 完整 2357 通过、2 个 opt-in GPU 测试跳过、0 失败；Linux 合同/缓存/结果/统计定向 98 通过、无跳过 |
| 核心包消费 | Windows 与仅回环网络的 Linux 容器均从空缓存、单一本地 Feed 恢复并编译；Core 消费者 2 个包，Tools 消费者 3 个包，无 ProjectReference |
| 七任务正确性 | 两平台 FP32/显式混合 FP16 各 35 个 Profile 与 28 个扩展输入，共每平台 126 例；每例 Host、Device、行步幅结果一致，直接比较 ORT 与固定 `.pt`，阈值未放宽 |
| 生命周期与预算 | 真实 foreign Context、错误输入/Stream、预算前置拒绝、同 Session 并发拒绝、阻塞 GPU 期间的 Dispose 等待及 caller wrapper 释放通过；另一 CUDA device 在当前单 GPU 机器上明确 pending |
| 公开 Run 长测 | 两平台 Detect 10000 次，Semantic/Depth/Segment 各 1000 次；切换五组尺寸，结果独立、输出分配稳态不增长，Dispose 后输出 allocator 存活计数为 0 |
| 缓存与诊断 | 两平台各 29 项真实 Engine/Timing Cache 检查完成，四进程仅一次构建；三种禁网依赖故障正确分类并清理副本；实际错误码、阶段、Profile 和下一步操作保留 |
| 应用迁移 | `.5` PackageReference YoloVision 七任务 raw RGB、无损 PPM 文件解码、JSON/SVG 与缓存命中通过，全部 Tools 结果一致；临时结果已清理 |
| 性能 | 两平台各完成数值/视觉显式缓冲 10000 次长测；七任务两精度共 28 组，每组预热 32、测量 256 次，CUDA Event 分段与 CPU 结果封装分别计时，P50/P90/P95/P99 均用精确样本校验 |

FP32 禁用 TF32。混合 FP16 默认仅一个模型卷积为 Half，随后转回 Float：n Segment/OBB 选最终框卷积，n Classify 选最终特征卷积，n Pose 选最终关键点分支；其他三项选首个模型卷积。Inspector 记录实际 Half 卷积和 Float 层，不表示全图 FP16 或性能提升。`.3` Classify 与 `.4` Pose 的扩展输入失败、精度策略调查和后续修复均独立保留。

长测的 native 计数只涵盖本库输出 allocator，不涵盖厂商 Context/Engine 的全部内部分配。公开 Session 记录主机整次 Run；CUDA Event 的 H2D、执行、D2H 与单独 CPU 结果封装测量另列，不能混为同一计时边界。已验证模型加载后删除私有 ONNX 副本仍可运行和重复输出摘要，未把每次缓存命中完整性验证省略。

规模验收见相邻 `yolo26-scale-preflight/retry/`：s/m/l 共 21 项合同/Parser，x 共 7 项合同/Parser/Build/Serialize/Reload。它们不代表 x 或 s/m/l 已完成 n 的准确率和包消费矩阵。七任务连续两次新导出见 `yolo26-export/two-fresh-exports.json`：每项完整字节、合同、I/O、算子计数相同，13 个输入的 ORT 输出逐元素相同。

清理按阶段进行，报告中列出核对过的绝对路径、归属和删除字节。本候选用完的旧候选、模型下载、Python 依赖、SDK、构建目录、包缓存和图像结果已逐轮移除；最终核对全部 685 个运行输入/参考文件及 940 个产品源码哈希后，删除剩余两个任务临时根和任务 Docker 容器，最后一轮删除 2778641274 字节。代码、验收 JSON/TRX、用户原文件与六个副本保留。见 `final-temporary-and-container-cleanup.json` 和 `final-preservation-and-source-audit.json`。未清理用户镜像或其他任务容器，也未压缩正在共享使用的 Docker Desktop 虚拟磁盘。

已知本地限制：当前严格缓存 key 使用完整运行时诊断版本字符串，其中包含 global Logger 状态。先创建 Logger/Runtime 可选出另一个 key，使 ReadOnly 拒绝原缓存。性能首轮失败保留在 `windows-seven-performance-first-host-attempt.json`；本轮在一致初始化顺序下完成验证，没有放宽完整性或任务阈值。后续需将稳定兼容字段与进程诊断状态分开规范化并补回归。详见 `known-cache-initialization-order-limitation.json`。此项继续跟进，不能把本候选当作所有风险均已关闭。

后续 `.6` 已将稳定兼容字段与 Logger 诊断状态分开，并完成定向实际包回归，见[缓存初始化顺序修复](../cache-compatibility/README.md)。上段及原始失败 JSON 保留为 `.5` 的历史状态，不能用 `.6` 的局部验收扩大 `.5` 或新包的运行范围。

剩余外部条件包括另一 CUDA device 的真实负向测试，以及上游模型/图片许可与不再分发处置的维护者评审。四个本地包的 Apache-2.0 声明及模型/图片 payload 排除审计通过，不能替代上游资产许可批准。新 Tools ID 的 Trusted Publishing 及正式发布/发布后消费需要另行配置和授权。Linux 证据来自 GPU 容器；未声明其他 TensorRT 版本或未测平台通过。

当前修改仍在工作树中，Git HEAD `c2329392` 是基线提交；实际被测产品源码由 `candidate-build.json` 的逐文件 SHA256 标识。未创建 Tag、上传正式包或对外发布。
