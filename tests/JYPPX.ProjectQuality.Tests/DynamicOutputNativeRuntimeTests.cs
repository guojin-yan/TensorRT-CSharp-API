using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Internal.Interop;
using JYPPX.TensorRtSharp.Shared.Interop;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class DynamicOutputNativeRuntimeTests
{
    [DynamicOutputGpuFact]
    public void HostShapeInputsRunWithHostAndBorrowedDeviceDataWithinValueProfiles()
        => HostShapeChecks.Run();

    [DynamicOutputGpuFact]
    public void NativeHostShapeBindingRejectsWrongNamesCountsCapacityAndValues()
    {
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var runtime = new TensorRtRuntime(logger);
        using var builder = new TensorRtBuilder(logger);
        using var config = builder.CreateBuilderConfig();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        using var network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using var parser = new TensorRtOnnxParser(logger, network);
        Assert.True(parser.Parse(HostShapeChecks.CreateOnnx(), "host-shape-binding.onnx"), parser.GetErrorSummary());
        using var profile = builder.CreateOptimizationProfile();
        profile.SetShapeValues("target_size", new[] { 1, 2 }, new[] { 2, 3 }, new[] { 3, 6 });
        config.AddOptimizationProfile(profile);
        using var serialized = builder.BuildSerializedNetwork(network, config);
        using var engine = runtime.Deserialize(serialized);
        using var context = engine.CreateExecutionContext();
        using var pinned = new CudaPinnedMemory(8);
        using var shortPinned = new CudaPinnedMemory(4);
        pinned.CopyFrom(new[] { 2, 3 }.SelectMany(BitConverter.GetBytes).ToArray());
        NativeBridgeApi.SetHostShapeInput(context.Handle, "target_size", pinned, 2);
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.SetHostShapeInput(context.Handle, "values", pinned, 2));
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.SetHostShapeInput(context.Handle, "missing", pinned, 2));
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.SetHostShapeInput(context.Handle, "target_size", pinned, 1));
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.SetHostShapeInput(context.Handle, "target_size", shortPinned, 2));
        pinned.CopyFrom(new[] { 4, 2 }.SelectMany(BitConverter.GetBytes).ToArray());
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.SetHostShapeInput(context.Handle, "target_size", pinned, 2));
        pinned.CopyFrom(new[] { 1, 6 }.SelectMany(BitConverter.GetBytes).ToArray());
        NativeBridgeApi.SetHostShapeInput(context.Handle, "target_size", pinned, 2);
    }

    [DynamicOutputGpuFact]
    public void ReadbackRejectsOldGenerationsShortDestinationsAndReadsAfterDetach()
    {
        using TensorRtLogger logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using TensorRtRuntime runtime = new TensorRtRuntime(logger);
        using TensorRtBuilder builder = new TensorRtBuilder(logger);
        using TensorRtBuilderConfig config = builder.CreateBuilderConfig();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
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
        using CudaMemory memory = new CudaMemory(32);
        using TensorRtOutputAllocatorCallbackOwner owner = new TensorRtOutputAllocatorCallbackOwner(TensorRtApiLine.TensorRt10, _ => true);
        NativeBridgeApi.ConfigureDynamicReadback(owner.NativeHandle, 16384);
        context.SetInputTensorAddress("values", memory);
        context.SetOutputAllocator("indices", owner);
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.GetDynamicReadbackShape(owner.NativeHandle, out _));
        NativeBridgeApi.BeginDynamicReadback(owner.NativeHandle, stream);
        memory.CopyFrom(new float[] { 0, 7, 0, 0, -8, 0, 0, 0 }, 8);
        context.EnqueueAsync(stream);
        stream.Synchronize();
        Assert.Equal(new[] { 1, 2 }, NativeBridgeApi.GetDynamicReadbackShape(owner.NativeHandle, out ulong generation).Values);
        int[] tooShort = { 91 };
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.CopyDynamicReadback(owner.NativeHandle, generation, tooShort));
        Assert.Equal(new[] { 91 }, tooShort);
        Assert.Equal(BridgeStatusCode.InvalidArgument, NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_copy_readback(
            owner.NativeHandle, generation, IntPtr.Zero, (UIntPtr)8));
        int[] copied = new int[2];
        NativeBridgeApi.CopyDynamicReadback(owner.NativeHandle, generation, copied);
        Assert.Equal(new[] { 1, 4 }, copied);
        NativeBridgeApi.BeginDynamicReadback(owner.NativeHandle, stream);
        memory.CopyFrom(new float[] { 1, 0, -2, 0, 0, 0, 5, 0 }, 8);
        context.EnqueueAsync(stream);
        stream.Synchronize();
        Assert.Equal(new[] { 1, 3 }, NativeBridgeApi.GetDynamicReadbackShape(owner.NativeHandle, out ulong nextGeneration).Values);
        int[] latest = { 92, 92, 92 };
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.CopyDynamicReadback(owner.NativeHandle, generation, latest));
        Assert.Equal(new[] { 92, 92, 92 }, latest);
        NativeBridgeApi.CopyDynamicReadback(owner.NativeHandle, nextGeneration, latest);
        Assert.Equal(new[] { 0, 2, 6 }, latest);
        TensorRtDynamicOutputCallbackCounts counts = NativeBridgeApi.GetDynamicCallbackCounts(owner.NativeHandle);
        Assert.Equal(owner.GetRuntimeSnapshot().ReallocateOutputCount, counts.Synchronous + counts.Asynchronous);
        Assert.True(counts.Asynchronous > 0 || counts.Synchronous > 0);
        Assert.True(context.ClearOutputAllocator("indices"));
        Assert.Throws<BridgeProbeException>(() => NativeBridgeApi.CopyDynamicReadback(owner.NativeHandle, nextGeneration, latest));
        Assert.Equal(0UL, owner.GetRuntimeSnapshot().LiveAllocationCount);
    }
}

internal sealed class DynamicOutputGpuFactAttribute : FactAttribute
{
    public DynamicOutputGpuFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("JYPPX_RUN_DYNAMIC_OUTPUT_GPU_TESTS") != "1")
            Skip = "Set JYPPX_RUN_DYNAMIC_OUTPUT_GPU_TESTS=1 with the candidate TensorRT 10/CUDA Bridge to run this GPU test.";
    }
}
