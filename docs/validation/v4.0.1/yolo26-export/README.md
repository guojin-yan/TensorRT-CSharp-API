# WP0 七任务完整 ONNX 开发预检

2026-12-08，在 Windows x64、RTX 3060 Laptop GPU（6 GiB）、驱动 576.02、TensorRT 10.11.0.33 / CUDA 12.9 上执行。七个官方 `n` 权重沿用已冻结的 URL/SHA256；生成图均为单文件 RGB UInt8 `[1,H,W,3]`，标准 ONNX opset 20，无自定义算子、插件或追加 NMS。

| 任务 | 上游 `.pt` 对照 | ONNX checker | TRT Parser/Build/Reload | GPU FP32 对 ORT |
| --- | --- | --- | --- | --- |
| detect | passed | passed | passed | passed |
| segment | passed | passed | passed | passed |
| semantic | passed | passed | passed | passed |
| depth | passed | passed | passed | passed |
| classify | passed | passed | passed | passed |
| pose | passed | passed | passed | passed |
| obb | passed | passed | passed | passed |

FP32 明确禁用 TF32。每项详情包括真实图片文件/解码像素哈希、源图 Shape、所有公共输出 dtype/Shape、模型大小/哈希、合同哈希、算子签名、任务误差和实际 Engine/层信息哈希。详见 [机器矩阵](yolo26-export-compatibility-matrix.json) 及各任务 JSON。判定沿用计划阈值，未放宽阈值。除 OBB 使用一张 boats 图片外，其余每项使用 bus 原图与另一张缩放成 `359×641` 的 zidane 图片；这只是开发预检，完整输入和负向矩阵仍待 WP6。

上游固定 Ultralytics `8.4.120` / `b103ba8d0944bfd8de69bfded9778ac5daadd956`。Python `3.12.13`、PyTorch `2.8.0+cpu`、torchvision `0.23.0+cpu`、ONNX `1.19.1`、ONNX Runtime `1.23.2`；完整版本在规范化的 [environment.json](environment.json)，依赖发行文件哈希在 `eng/yolo26/requirements-win-x64-py312.lock`。环境文件 SHA256 与 ONNX 元数据一致。

开发侧 Export Wrapper 位于 `eng/yolo26/`；运行包不加载 `.pt`、不依赖 Python/OpenCV、不重建网络。真实源图 H/W 有界动态 Profile 为 `32×32` / `640×640` / `2048×2048`，模型内部目标尺寸分别为 Detect/Segment/Pose 640、Semantic/OBB 1024、Depth 768、Classify 224。稀疏容量 100，阈值 0.25，最终输出在源图空间。实例 Mask 为 UInt8，Semantic 为 Int32，米制 Depth 保留上游校准。

本轮实际修复过的差异：OpenCV UInt8 插值的 11 位系数与垂直边界整数取整、Pillow 分类分轴抗锯齿和量化、分类 GPU 点积的系数误差、TensorRT 不支持 `Resize.antialias` 和中间 UInt8、宽松动态推导范围导致的卷积 tactic 内存请求。最终用标准算子完成像素路径，明确固定内部网络 Shape，同时保留动态源图与 Dense 输出。相关独立像素/规范化测试 5 项通过，见 [python-tests.txt](python-tests.txt)。

合同规范化和默认 Inspector 资源上限已形成可复用实现与 JSON。OBB 官方 head 输出原始弧度，本图显式转换为长边宽度、顺时针 `[0,pi)` 的等价框，周期误差按计划比较。

许可证记录：上游 wheel 声明 AGPL-3.0，内含 LICENSE SHA256 `0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0`。本轮只进行本地开发验证，未提交或分发模型/图片/ONNX/Engine，商业许可与发布审查仍 pending。

本轮已删除完成用途的 Python 下载缓存、临时 Engine/层信息和首次导入配置；七个 ONNX、参考张量、Python 环境及官方输入在同一任务临时根中继续用于 WP2/WP3。最终清理以本目录及后续阶段的 cleanup JSON 为准。六个用户原有副本文件保持不变，Git diff check 通过。

这不提升七任务发布门禁。FP16 实际层精度、Linux、完整输入/故障矩阵、Tools 缓存/Session、独立包消费、性能与许可证仍需完成。`canCreateReleaseTag=false`。

2026-12-09 补齐 L1 可重复性：`two-fresh-exports.json` 使用同一份已核哈希权重，七任务分别连续新导出两次。每项完整 ONNX 字节、Graph I/O、合同和算子计数一致；13 个保留输入的两次 ORT 输出逐元素完全相同，且均满足保留参考输出的原任务阈值。每任务结束即清理副本权重与 ONNX，共删除 38 个临时文件、293519461 字节，验收 JSON 保留。此验证没有执行 GPU。
