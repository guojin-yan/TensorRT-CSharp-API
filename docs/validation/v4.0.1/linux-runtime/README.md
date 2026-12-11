# Linux x64 首轮实际 GPU 验证

2026-12-08，在 Docker Desktop 的 Ubuntu 24.04 Linux x64 容器内，使用同一 RTX 3060 Laptop GPU、宿主驱动 576.02、官方 Linux TensorRT 10.11.0.33/CUDA 12.9.79 和 .NET 8.0.31 运行。Bridge 由 g++ 13.3/CMake 3.28 在容器内编译；托管代码由 SDK 10.0.401 编译。此环境是 Linux 容器 GPU 证据，尚未覆盖独立裸机部署。

- `numeric-runtime.json`：核心包路径的 Float32 锁页往返为零中间分配，UInt8/Int32/Float32 传输、命名双输入双输出 Add/Sub、L=1/2/8/1、错误 dtype/容量/Profile 及缩小 Shape 的尾部检查通过。
- `dynamic-output-runtime.json`：真实 NonZero 输出包含增长、缩小与零长度，1,000 次重复运行通过；实际 `reallocateOutputAsync` 与非空 Stream 回调各 1,005 次。报告保留本批 `fullOwnershipGatePassed=false`，不替代 Windows 的独立亲和性及故障注入矩阵。底层分配仍为 cudaMalloc/free，不能称为 cudaMallocAsync 证据。
- `seven-runtime.json`：七任务 FP32、禁用 TF32；逐项 Parser/Build、独立反序列化、第二次缓存命中、原图尺寸参考比较、Host/Device/行 padding 相同、前次结果跨 Run/Dispose 保持独立，以及颜色、Shape、控制覆盖、Host 输出预算负向检查通过。
- `build-evidence.json`：逐资产哈希、完整标记、合同/配置/环境身份、真实 Linux Core/Tools/Bridge 指纹、Parser 和 Engine I/O、实际层信息摘要及 Timing Cache 输出。大 Engine 和层信息不提交仓库。

依赖下载 URL、文件大小和 SHA256 另见 `../yolo26-contract/linux-nvidia-wheel-assets.json`、`linux-dotnet-assets.json`。已安装的大下载包已删除。

本批使用开发源码快照；运行 DLL 指纹以 `build-evidence.json` 为准。后续源码及新候选必须重验，不能继承本批成功。Linux FP16、完整 min/opt/max/回 min 及负向矩阵、隔离 Tools 包消费、长测和禁网部署仍 pending，发布门禁未晋级。
