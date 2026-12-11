# 4.0.1 发布后验证复现

这些脚本使用任务专属 E 盘目录，执行前核对 `owner.txt`。所有缓存、下载、Engine 和构建输出均定向该目录。源码、固定上游清单和锁定依赖仍来自正式仓库；脚本不会安装 NVIDIA 厂商运行库。

- `prepare-public-consumer-assets.ps1`：从固定上游及依赖哈希准备七任务 ONNX 与 direct `.pt` 原始图像参考。本次导出实际完成后，direct `.pt` 步骤另行执行；脚本随后合并了这一步，不能把合并后的文本当作旧进程的执行记录。实际结果见上一层 `asset-preparation.json`、`exports` 和 `direct-pytorch-reference.json`。
- `test-public-consumers.ps1 -Kind core -Attempt 2`：独立 Core 公开包 GPU 消费。该次已通过；原目录已用完并移入手动删除目录，不直接在同一目录重复运行。
- `test-public-consumers.ps1 -Kind tools`：Tools 发布后从空缓存恢复 Core、Bridge、Tools，先运行通用数值回归，再运行七任务 FP32-no-TF32 与显式 mixed-FP16 图像验证。当前尚未执行。
- `audit-publication.ps1`：只读查询公开 Release、Tag 及 20 个预期 NuGet 包的 nuspec，保存版本、源码提交与附件清单。当前 19 包公开、Tools 返回 404；没有下载整个包矩阵。

Core 与 Tools 消费脚本使用上一层 `consumer-loader-fixture.json` 中核对哈希的原始 fixture bytes，显式设置本机既有 TensorRT/CUDA/cuDNN DLL 搜索目录；这不构成裸启动资格，也不覆盖产品 Bridge。复现时需相应安装目录可用，并选择新的消费者 Attempt 编号及专属临时目录。
