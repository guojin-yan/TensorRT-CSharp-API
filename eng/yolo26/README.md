# YOLO26 开发侧端到端导出

此目录只用于生成和验证可信官方资产，不进入核心包或 Tools 运行包。运行时只消费自包含 ONNX；这里的 Python、PyTorch、Pillow、OpenCV、`.pt` 加载和参考预测均为开发侧工具。

固定 Ultralytics `8.4.120` / `b103ba8d0944bfd8de69bfded9778ac5daadd956`、Python `3.12.13`、PyTorch `2.8.0`、torchvision `0.23.0`、ONNX `1.19.1`、ONNX Runtime `1.23.2`。其余 Python 依赖及每个发行文件的 SHA256 在 `requirements-win-x64-py312.lock`。TensorRT Python wheel 取自调用方指定的 10.11.0.33 SDK，验证报告另记其哈希。

## 运行

在仓库根目录使用 PowerShell 7，提供已安装的 Python、uv、TensorRT 和 CUDA：

```powershell
./eng/Test-Yolo26Export.ps1 `
  -PythonPath 'C:/path/to/python.exe' `
  -UvPath 'C:/path/to/uv.exe' `
  -TensorRtRoot 'D:/path/to/TensorRT-10.11.0.33-cu12' `
  -CudaRoot 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9' `
  -TemporaryRoot 'C:/Temp/TensorRtSharp401-yolo26-new-run' `
  -EvidenceDirectory 'C:/validation/yolo26'
```

临时根必须不存在，证据目录必须在其外。脚本隔离依赖缓存、环境、模型、ONNX、Engine 和日志，在 `finally` 验证归属与绝对路径后删除临时根，并检查原有 `*副本.md` 哈希。`-ParseOnly` 只产生 Parser 预检，不能当作 Build 或 GPU 验证。

## 图语义

公共输入为 RGB UInt8 `[1,H,W,3]`，Batch=1，源图 Profile 为 min `32×32`、opt `640×640`、max `2048×2048`。源图尺寸与网络目标尺寸独立：Detect/Segment/Pose 为 640，Semantic/OBB 为 1024，Depth 为 768，Classify 为 224。所有预处理、筛选和源图空间恢复均在 ONNX 图中。

检测类任务保留官方 one-to-one native e2e head，不追加 NMS。稀疏结果容量为 100，score 阈值为 0.25；无效项写入约定的 0/-1。Segment 使用原图空间 mask、阈值 0.5 和空 mask 排除；Pose 输出 17 个三维关键点；OBB 显式转为长边宽度和 `[0,pi)` 的等价旋转框。

`segment_capacity_export.py` 和 `segment_capacity_runtime.py` 是 R-005 的内部容量补验工具，使用固定官方 Segment 权重、完整图与直接 `.pt`/ORT 参考，测量容量 50/100/300 的最终输出、CUDA Event D2H P99 及有界采样的设备内存。默认七任务导出仍为容量 100。容量 300 在原 2048 最大 Profile 下超过既有 512 MiB 输出预算，该模型仅作为 C# Inspector 分配前拒绝负例；额外的 1280 最大 Profile 单独命名并记录。Python native 运行只补充 C# Session/包消费证据，不替代它们。两脚本要求任务 owner、任务根外证据，临时 Engine/参考在使用后清理；环境、模型和其余下载由外层任务完成绝对路径、归属与链接核对后删除。`test_segment_capacity_contract.py` 检查该补验合同变换和预算算术。R-005 证据冻结后评估将这组一次性补验工具归档或整合到正式资源矩阵入口。

Letterbox 复现 OpenCV UInt8 11 位系数与整数边界取整。分类复现最短边 Resize、CenterCrop 和 Pillow 分轴滤波；使用标准算子构造抗锯齿核，避免依赖 TensorRT 不支持的 `Resize.antialias`。滤波点积拆成可精确表示的整数部分并在 Int32 中合并，避免 GPU 浮点累加顺序改变像素取整。最终像素和七任务输出均须独立对照，不能仅凭算子名推断正确。

固定网络输入的 Reshape 明确 Letterbox 的不变量，避免把宽松的源图推导范围传播到每层卷积。源图 H/W 和 Dense 输出仍是动态的。

官方工具在该 PyTorch 版本自动建议 opset 22；其 TorchScript symbolics 支持上限是 20，本工具明确选择 20 并在每项报告记录该决定。不得把尚未验证的其他 opset 加入允许范围。

## JSON 合同版本 1

`contract.py` 定义：UTF-8 无 BOM；对象键按 UTF-16 ordinal 排序；数组保持顺序；不改变 Unicode 规范化；拒绝重复 key、不成对代理项、非有限数；数字使用无指数、无多余零的十进制表示，负零归为 `0`；不转义普通 Unicode 或 `/`。数字最多 1024 位且十进制数量级绝对值不超过 1024；JSON 嵌套最多 32 层，输入与规范化结果均不超过 1 MiB。未知字段参与规范化与哈希。

`environment.json` 使用相同规范化字节，嵌入模型的环境哈希即其文件 SHA256；其中另含依赖锁文件 SHA256。默认资源限制写入合同并由汇总器生成 `inspector-default-limits.json`，供 WP2 的只读 Inspector 保持一致。

## 验证边界

`export.py` 执行 ONNX checker、真实图片的 ONNX Runtime 与固定 `.pt` 参考比较，保留每项合同、I/O、算子列表与模型哈希。`trt_preflight.py` 在真实 GPU 上执行 Parser、FP32 Build（禁用 TF32）、序列化重载、I/O 查询、动态尺寸 Enqueue/D2H 与 ONNX Runtime 对照。`.pt` 与 TensorRT 各按已确认计划的任务阈值判断，分别报告。

`matrix.py` 汇总开发事实，不提升发布门禁。FP16 实际层精度、Linux、完整正负输入矩阵、Tools API/缓存/包消费、性能和许可证审查仍按 WP2–WP6 验收。原始模型、图片、ONNX、Engine、Python 环境和大体积输出不提交 Git，也不打入 NuGet。

`capture_runtime_builds.py` 在清理托管七任务 smoke 的缓存前重新验证完整标记及每项资产哈希，保留小型构建记录、配置/环境/ABI 指纹、Timing Cache 和层摘要。真实 Engine/Timing Cache 故障矩阵入口为 `eng/Test-Yolo26CacheMatrix.ps1`；它包含四进程真实构建争用、损坏只读拒绝/修复、配置失效及真实 Timing import，和使用合成载荷的缓存单测分开。

`verify_repeat_exports.py` 从同一份已核 SHA256 的七项 n 权重各连续导出两次，比较完整 ONNX 字节、Graph I/O、合同、算子计数和 CPU ORT 数值；再与保留的参考输出比较。每个任务完成即核对所有权并清理副本模型和 ONNX，结构化报告留在临时目录外。
