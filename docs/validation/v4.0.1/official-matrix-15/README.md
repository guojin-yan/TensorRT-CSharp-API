# 当前 `.15` 官方模型矩阵与应用验证

候选 `4.0.1-dev.20261210.15` 的七任务完整 ONNX 在 Windows x64 与实际 Ubuntu 22.04.5 x64 WSL GPU 上完成 FP32（禁 TF32）和显式混合 FP16 验证。四组各 63 个输入，共 **252/252** 通过；每个输入的 Host、caller-owned Device 和 padded row-stride 路径逐项一致，共 756 次推理。硬件为 RTX 3060 Laptop 6 GiB、驱动 576.02。见[精度汇总](precision-matrix-summary.json)。

本轮重新校验七个官方权重，生成七张完整端到端图与 63 组 ORT / 独立固定 PyTorch 参考。当前 ONNX 与历史 `.10` 的字节不同，报告按新资产记录。第二个独立目录和进程再次导出后，七张图的完整字节、合同、I/O、算子以及新运行的 CPU ORT opt 输出全部一致。见[参考来源](reference-provenance-audit.json)、[独立重复导出](two-fresh-exports.json)及[直接 PyTorch 参考](direct-pytorch-reference.json)。

28 份原始 Engine Inspector 输出保存在 `layer-info/`。每个混合 FP16 任务都有实际 Half convolution，同时保留 Float 和其他层；本报告不据此推断全图 FP16、内部累加精度或速度提升。可选 TF32 沿用历史固定阈值失败的限制，本轮没有重新取得该模式资格。

YoloVision 使用当前应用源码和五个精确版本 PackageReference 独立构建，24 个实际消费文件与包内字节一致。七任务、两种精度各运行 raw RGB 和实际 OpenCV PNG 解码，共 **28/28** 通过；14 对结果逐项一致，ORT 与直接 PyTorch 阈值比较、缓存命中、同步完成及 SVG 结构和尺寸检查通过。见[应用运行报告](yolovision-seven-runtime.json)、[包字节核对](yolovision-package-binary-provenance.json)及[CLI 预检](yolovision-cli-preflight.json)。首轮私有验证脚本把缓存父目录误作任务缓存目录，导致缓存命中断言失败；原始失败保存在 `first-yolovision-cache-fixture-failure/`，修正未涉及产品源码。

Linux 使用已在本轮独立空缓存、单一本地源、禁网和只读 root/repository 条件下验证的消费者；本次矩阵复用该消费者，不宣称再次执行空缓存还原。Windows 使用当前源码生产 Bridge（故障 hooks 关闭），消费者显式设置已安装厂商 DLL 目录；未取得裸启动资格。Ubuntu 22.04.5 的私有 Bridge 不能替代 Ubuntu 24.04 或其他 TensorRT 版本的验证。

第二物理 GPU 负向子项按用户[明确豁免](../completion-audit/second-device-user-waiver.json)：未执行、未通过、不阻断。额外人工资产许可评审沿用用户“无需评审”的决定。上述结果不授权创建 Tag、上传正式包或对外发布。

当前精确包的最终运行补验也已完成：两平台分别通过 15 项真实缓存检查；共 28 组七任务/精度性能测量分别记录 H2D、GPU execution、D2H、结果封装与端到端时间。Detect、Semantic、Depth、Segment 每个平台各连续调用公共 `Run` 1000 次；数值 Add/Sub 和 Detect 每个平台各运行显式缓冲 10,000 次。自有输出和传输在 Dispose 后归零，在线 P50/P90/P99 桶范围与离线分位数核对通过；这些计数不覆盖厂商内部全部 GPU 分配，也不构成速度提升声明。见[最终运行汇总](final-runtime-summary.json)。

性能夹具已适配当前内部结果封装方法的可选控制参数，在计时前编译委托适配器；公共 Session 长测补齐 P90。产品源码及包字节保持冻结。发布前元数据检查另以 18 项测试验证指定许可门禁的有哈希用户豁免，拒绝证据篡改、缺失或套用于其他门禁；豁免不会记成已执行人工评审，也不授予发布权限。原 2396 通过的完整套件与后续定向验证分别保留，见[门禁定向测试](recorded-user-waiver-tests.trx)。

本任务 Linux 容器已按 owner 和进程核对并移除，[矩阵容器清理](linux-container-cleanup.json)及[最终运行容器清理](linux-final-runtime-container-cleanup.json)保留证据。Windows 删除已核对的本任务临时文件被自动审批以 `blocked by policy` 拒绝；E 盘临时根仍有残留，不能称为清理完成。最终占用和归属另行核对，保留代码、验收证据、用户原文件及六个副本。
