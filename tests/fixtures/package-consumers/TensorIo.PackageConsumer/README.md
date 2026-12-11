# Tensor I/O core package consumer

`eng/Test-TensorIoPackageConsumer.ps1` copies this project and the C# sources from
`smoke/TensorIoSmokeRunner` into a task-owned directory outside the repository.
The copied project consumes only the candidate core package and the existing
TensorRT 10.11/CUDA 12.9 Bridge through an isolated local feed and empty package
cache. No ProjectReference, Tools package, YOLO metadata, or copied build output
is used by the consumer.

The runner verifies pinned Float32 allocations, UInt8/Int32/Float32 transfers,
and named dynamic Add/Sub outputs against CPU formulas. This is local feed
evidence; it does not establish post-publish or YOLO26 runtime readiness.
