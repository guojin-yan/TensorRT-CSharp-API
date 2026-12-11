using System;
using System.Collections.Generic;
using System.Linq;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

internal static partial class Program
{
    private static object CheckAllocatorPreflight()
    {
        List<object> runs = new List<object>();
        try
        {
            using TensorRtLogger logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
            using TensorRtRuntime runtime = new TensorRtRuntime(logger);
            using TensorRtBuilder builder = new TensorRtBuilder(logger);
            using TensorRtBuilderConfig config = builder.CreateBuilderConfig();
            config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
            config.ClearFlag(TensorRtBuilderFlag.Tf32);
            using TensorRtNetworkDefinition network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
            using TensorRtTensor input = network.AddInput("values", TensorRtDataType.Float, new TensorRtDims(new[] { 8 }));
            using TensorRtLayer nonzero = network.AddNonZero(input);
            using TensorRtTensor output = nonzero.GetOutput(0);
            output.Name = "indices";
            network.MarkOutput(output);
            using TensorRtHostMemory serialized = builder.BuildSerializedNetwork(network, config);
            using TensorRtEngine engine = runtime.Deserialize(serialized);
            using TensorRtExecutionContext context = engine.CreateExecutionContext();
            using CudaStream stream = new CudaStream();
            using CudaMemory memory = new CudaMemory(8 * sizeof(float));
            long[] notifiedShape = Array.Empty<long>();
            using TensorRtOutputAllocatorCallbackOwner owner = new TensorRtOutputAllocatorCallbackOwner(TensorRtApiLine.TensorRt10,
                request =>
                {
                    if (request.Kind == TensorRtOutputAllocatorCallbackKind.NotifyShape)
                        System.Threading.Volatile.Write(ref notifiedShape, request.ShapeDimensions.ToArray());
                    return request.Kind == TensorRtOutputAllocatorCallbackKind.NotifyShape || request.RequestedSize <= 1024 * 1024;
                });
            context.SetInputTensorAddress("values", memory);
            context.SetOutputAllocator("indices", owner);
            foreach (int nonzeroCount in new[] { 2, 8, 1, 0 })
            {
                float[] values = Enumerable.Range(0, 8).Select(i => i < nonzeroCount ? i + 1f : 0f).ToArray();
                memory.CopyFrom(values, values.Length);
                context.EnqueueAsync(stream);
                stream.Synchronize();
                TensorRtOutputAllocatorRuntimeSnapshot snapshot = owner.GetRuntimeSnapshot();
                long[] shape = System.Threading.Volatile.Read(ref notifiedShape);
                Require(shape.SequenceEqual(new long[] { 1, nonzeroCount }), "Data-dependent notified output shape differs.");
                Require(snapshot.ReallocateOutputCount > 0 && snapshot.NotifyShapeCount > 0 && snapshot.FailureCount == 0,
                    "Native output allocator did not allocate and notify shape successfully.");
                runs.Add(new { nonzeroCount, actualShape = shape, contextShape = context.GetTensorShape("indices").Values,
                    snapshot.AllocationCount, snapshot.ReuseCount,
                    snapshot.LiveAllocationCount, snapshot.LiveAllocationBytes, snapshot.NotifyShapeCount, snapshot.ReallocateOutputCount,
                    snapshot.LastHadStream, readbackValidated = false });
            }
            Require(context.ClearOutputAllocator("indices"), "Output allocator detach failed.");
            TensorRtOutputAllocatorRuntimeSnapshot released = owner.GetRuntimeSnapshot();
            Require(released.LiveAllocationCount == 0 && released.LiveAllocationBytes == 0, "Native output allocator leaked after detach.");
            return new { schemaVersion = 1, status = "callbacks-passed-readback-pending", recordedAtUtc = DateTimeOffset.UtcNow,
                model = "data-dependent-nonzero-int32", runs, released.AllocationCount, released.ReleaseCount,
                released.LiveAllocationCount, released.LiveAllocationBytes, readbackValidated = false,
                ownershipGatePassed = false, pending = new[] { "safe-native-owned-output-readback-or-lease", "device-context-affinity",
                    "device-and-host-hard-budgets", "stream-lifetime-and-dispose-races", "numeric-content-validation" } };
        }
        catch (Exception exception)
        {
            return new { schemaVersion = 1, status = "blocked", recordedAtUtc = DateTimeOffset.UtcNow, runs,
                failure = exception.GetType().Name + ": " + exception.Message, ownershipGatePassed = false, readbackValidated = false };
        }
    }
}
