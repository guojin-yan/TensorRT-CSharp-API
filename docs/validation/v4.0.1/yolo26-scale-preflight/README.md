# s/m/l/x 规模覆盖

2026-12-09，在 Windows x64、RTX 3060 Laptop GPU、TensorRT 10.11.0.33/CUDA 12.9 上完成固定 Ultralytics 8.4.120 的 28 个官方规模模型。官方资产 URL、大小和 SHA256 见 `../yolo26-scale-assets.json`。

- s/m/l：各七任务完整 UInt8 NHWC ONNX 导出、checker、C# 有界合同检查和真实 TensorRT Parser 通过。
- x：七任务在以上检查后完成 FP32（禁 TF32）、强类型图 Build、Serialize 和独立 Runtime Reload；Engine I/O、Engine SHA256、层信息 SHA256 和 SDK 诊断保留在各任务 JSON。
- 本批没有对 s/m/l/x 执行模型准确率或包消费者运行，不能由 Build/Reload 推断这些规模的数值支持。七项 n 的正确性与包消费见其他阶段报告。

最终证据在 `retry/`，汇总为 `retry/scale-runtime-and-cleanup.json`：28 项均 passed，对应临时目录均删除。下载的 `.pt`、中间 raw ONNX、完整 ONNX、Engine、层信息与日志在用途结束后逐项清理。外层任务目录另见 `../final-candidate-3/completed-previous-candidates-cleanup.json`。

首轮 `scale-runtime-and-cleanup.json` 保留脚本失败记录：实际合同检查通过，PowerShell 普通 JSON 解析随后因默认 domain 的空字符串键失败，并提前清理了未经过 Parser 的 ONNX。已改为 Hashtable 解析及仅在对应 native 阶段通过后清理，重新下载、导出并完成全部预检；首轮不算 Parser/Build 证据。

Build-only 报告的结论文字已明确为 `standard-op-build-serialize-reload-verified-runtime-not-requested`。修正保留原 runner SHA256 与原结论，未改动实际 Build/Reload 状态或测量数据。计划中的 release gates 保持 pending。
