# `.12` Linux 预算诊断与包消费回归（2026-12-10）

本轮完成[预算诊断修复](../budget-diagnostics-11/README.md)之后的 Linux 定向验证。生产 Bridge 从当前 native 源码在 Ubuntu 22.04.5 容器中编译，使用 GNU 11.4.0、CMake 3.31.10、CUDA 12.9.79 和 TensorRT 10.11.0.33。TensorRT 头文件来自已安装 SDK 的平台中立头文件，运行库来自固定 SHA256 的官方 Linux 厂商包。

独立 Core 与 Tools 消费者还原的是与 Windows 已验证包字节完全相同的 `4.0.1-dev.20261210.12` 托管包。匹配本次实际发行版的 Bridge 使用私有开发包 ID `JYPPX.TensorRT.CSharp.API.Runtime.linux-x64.ubuntu22.04.trt10.11.cuda12.9.cudnn9.22.Bridge`。它只包含本项目 `.so`，不包含 NVIDIA 运行库。两个消费者均从空的独立包缓存、仅本地源构建，没有产品 ProjectReference；输出 DLL 和 native 库与实际 nupkg 字节逐项核对。

| 验证 | 实际结果 |
| --- | --- |
| 通用 Core 数值与类型化 I/O | Add/Sub 的 L=1/2/8/1 全元素精确；UInt8/Int32/Float32 与边界检查通过；四个载荷的锁页往返临时分配均为零 |
| Core 数据相关动态输出 | NonZero 实际 Shape/内容、1000 次稳态、异步 allocator 回调与释放通过；其历史 Windows 专用亲和性夹具仍如实报告 pending，不据此宣称 Linux 全部亲和性已执行 |
| Tools 与 Core 预算诊断 | 12 条严格用例全部通过，预计/上限字节完整；异常类别与 Windows 对应项一致；接受边界、预检后小图恢复、native 对齐/扩容峰值和借用资源保持通过 |
| 真实 GPU 结果校验失败 | 128 次预期失败、128 次同 Session 恢复通过；GPU 阻塞时释放调用方包装对象并并发 Dispose，通过真实完成后释放，输出 live count/bytes 为零 |
| 专项质量测试 | 130 通过、0 失败、0 跳过；直接引用候选 NuGet，实际 GPU 与四类 CUDA 调用边界故障注入均启用，无硬件故障注入 |
| 生产与测试 Bridge | 生产库无故障注入导出；单独测试库有导出，测试构建没有改变已打包生产库字节 |

执行环境为 RTX 3060 Laptop、驱动 576.02、.NET SDK 8.0.428 / Runtime 8.0.34、Ubuntu 22.04.5 / WSL。运行和还原均在 `network=none`、只读 root 的 GPU 容器中完成，证据记录实际挂载、GPU 请求和文件来源。工具准备阶段从 Ubuntu 签名源提取编译及 ICU/OpenSSL 依赖；APT 下载校验和保留。准备脚本最后的日志读取曾因 Windows 终止换行报错，已保留该记录；依赖提取完整，规范化换行后真实编译与运行通过。

这些合成图验证预算、传输和生命周期，不替代官方 YOLO 七任务精度。完整精度矩阵仍属于 `.10`，较早长测和规模报告仍保持其原版本范围。第二物理 GPU 按用户决定继续 pending，正式 24 项机器门禁没有晋级，没有 Tag、上传或发布。

所有下载和大型构建产物都在 E 盘任务根。压缩包在提取校验后清理；结束时核对 owner、绝对路径和进程，先非递归删除 150 个已核验的任务链接，再移除任务容器和剩余根目录，最后一批清理约 6.40 GB。此前保留供本轮使用的两个托管包也已使用完成并删除，`.codex-tmp` 为空。用户原文件、六个副本、共享 SDK/NuGet 缓存及其他任务的 Docker 容器保持完整。

证据：[汇总](stage-summary.json)、[独立消费](package-consumer-runtime-summary.json)、[二进制来源](consumer-isolation-and-binary-provenance.json)、[跨平台预算比较](cross-platform-budget-and-regression-summary.json)、[130 项测试](focused-quality-summary.json)、[容器隔离](gpu-container-attestation.json)、[生产构建](native-production-build.json)、[容器与链接清理](final-container-and-link-cleanup.json)、[根目录清理](final-host-cleanup.json)、[原文件保全](final-preservation-audit.json)。

收尾另核对当前证据索引的 SHA256、本地文档链接、940 个候选产品文件和临时目录状态，见[最终核对](final-link-and-hash-check.json)。[发布就绪检查](release-readiness-rejection.json)按预期拒绝仍有 pending 门禁的候选；这不是可发布结论。
