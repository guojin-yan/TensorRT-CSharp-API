using System.Reflection;
using System.Runtime.InteropServices;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Internal.Handles;
using JYPPX.TensorRtSharp.Shared;
using JYPPX.TensorRtSharp.Shared.Interop;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class DynamicOutputFaultInjectionRuntimeTests
{
    [DynamicOutputFaultFact]
    public void AllocationD2HCompletionAndDetachFailuresPreserveOwnershipUntilRetry()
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
        TensorRtHostTensor[] host = { TensorRtHostTensor.FromArray("values", new float[] { 0, 1, 0, 0, -3, 0, 0, 7 }, new TensorRtDims(new[] { 8 })) };

        using (var session = new TensorRtDynamicOutputSession(engine))
        {
            SetFault(session, 1, 1);
            InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() => session.Run(host));
            Assert.Contains("faulted", failure.Message, StringComparison.Ordinal);
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].AllocationCount);
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes);
            Assert.Throws<InvalidOperationException>(() => session.Run(host));
        }

        using (var session = new TensorRtDynamicOutputSession(engine))
        {
            int[] retained = session.Run(host)["indices"].GetValues<int>();
            SetFault(session, 2, 1);
            InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() => session.Run(host));
            Assert.Contains("D2H", failure.Message, StringComparison.Ordinal);
            Assert.Equal(new[] { 1, 4, 7 }, retained);
            session.Dispose();
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes);
        }

        using (var memory = new CudaMemory(32))
        using (var stream = new CudaStream())
        using (var session = new TensorRtDynamicOutputSession(engine))
        {
            memory.CopyFrom(host[0].GetValues<float>(), 8);
            var device = new[] { TensorRtDeviceTensor.FromMemory<float>("values", memory, host[0].Shape) };
            SetFault(session, 3, 3); // Run completion, catch retry, first Dispose retry.
            Assert.Throws<InvalidOperationException>(() => session.RunDevice(device, stream));
            Assert.NotNull(GetPrivate(session, "_failedMemoryLeases"));
            Assert.NotNull(GetPrivate(session, "_failedStreamLease"));
            memory.Dispose();
            stream.Dispose();
            Assert.Throws<BridgeProbeException>(() => session.Dispose());
            Assert.False(session.IsDisposed);
            Assert.NotNull(GetPrivate(session, "_failedMemoryLeases"));
            session.Dispose();
            Assert.True(session.IsDisposed);
            Assert.Null(GetPrivate(session, "_failedMemoryLeases"));
            Assert.Null(GetPrivate(session, "_failedStreamLease"));
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes);
        }

        using (var session = new TensorRtDynamicOutputSession(engine))
        {
            int[] retained = session.Run(host)["indices"].GetValues<int>();
            TensorRtOutputAllocatorCallbackOwner owner = GetOwner(session);
            ulong bytes = owner.GetRuntimeSnapshot().LiveAllocationBytes;
            Assert.True(bytes > 0);
            SetFault(session, 4, 1);
            Assert.Throws<BridgeProbeException>(() => session.Dispose());
            Assert.False(session.IsDisposed);
            Assert.Equal(bytes, owner.GetRuntimeSnapshot().LiveAllocationBytes);
            session.Dispose();
            Assert.True(session.IsDisposed);
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes);
            Assert.Equal(new[] { 1, 4, 7 }, retained);
        }
    }

    [DynamicOutputFaultFact]
    public void MixedInputFaultsPreserveCallerOwnershipAndRetryableCompletion()
    {
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var runtime = new TensorRtRuntime(logger);
        using var builder = new TensorRtBuilder(logger);
        using var config = builder.CreateBuilderConfig();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        using var network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using var values = network.AddInput("values", TensorRtDataType.Float, new TensorRtDims(new[] { 8 }));
        using var offset = network.AddInput("offset", TensorRtDataType.Float, new TensorRtDims(new[] { 8 }));
        using var add = network.AddElementWise(values, offset, TensorRtElementWiseOperation.Sum);
        using var combined = add.GetOutput(0);
        using var nonzero = network.AddNonZero(combined);
        using var output = nonzero.GetOutput(0);
        output.Name = "indices";
        network.MarkOutput(output);
        using var serialized = builder.BuildSerializedNetwork(network, config);
        using var engine = runtime.Deserialize(serialized);
        var host = new[] { TensorRtHostTensor.FromArray("offset", new float[8], new TensorRtDims(new[] { 8 })) };

        foreach (int fault in new[] { 1, 2, 3, 4 })
        {
            using var memory = new CudaMemory(32);
            using var stream = new CudaStream();
            memory.CopyFrom(new float[] { 0, 1, 0, 0, -3, 0, 0, 7 }, 8);
            var device = new[] { TensorRtDeviceTensor.FromMemory<float>("values", memory, host[0].Shape) };
            using var session = new TensorRtDynamicOutputSession(engine);
            int[]? retained = fault == 1 ? null : session.RunMixed(host, device, stream)["indices"].GetValues<int>();
            SetFault(session, fault, fault == 3 ? 3U : 1U);
            if (fault == 4)
            {
                Assert.Throws<BridgeProbeException>(() => session.Dispose());
                Assert.False(session.IsDisposed);
                Assert.True(GetOwner(session).GetRuntimeSnapshot().LiveAllocationBytes > 0);
            }
            else
            {
                Assert.Throws<InvalidOperationException>(() => session.RunMixed(host, device, stream));
                Assert.Throws<InvalidOperationException>(() => session.RunMixed(host, device, stream));
                if (fault == 1) Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes);
                if (fault == 3)
                {
                    Assert.NotNull(GetPrivate(session, "_failedMemoryLeases"));
                    Assert.NotNull(GetPrivate(session, "_failedStreamLease"));
                    memory.Dispose(); stream.Dispose();
                    Assert.Throws<BridgeProbeException>(() => session.Dispose());
                    Assert.False(session.IsDisposed);
                    Assert.NotNull(GetPrivate(session, "_failedMemoryLeases"));
                }
            }
            session.Dispose();
            Assert.True(session.IsDisposed);
            Assert.Null(GetPrivate(session, "_failedMemoryLeases"));
            Assert.Null(GetPrivate(session, "_failedStreamLease"));
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes);
            if (retained != null) Assert.Equal(new[] { 1, 4, 7 }, retained);
            if (fault != 3) { memory.CopyFrom(new float[8], 8); stream.Synchronize(); }
        }
    }

    [DynamicOutputFaultFact]
    public void HostShapePinnedStorageSurvivesCompletionFailureUntilDisposeCanRetry()
    {
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var runtime = new TensorRtRuntime(logger);
        using var builder = new TensorRtBuilder(logger);
        using var config = builder.CreateBuilderConfig();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        using var network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using var parser = new TensorRtOnnxParser(logger, network);
        Assert.True(parser.Parse(HostShapeChecks.CreateOnnx(), "host-shape-fault.onnx"), parser.GetErrorSummary());
        using var profile = builder.CreateOptimizationProfile();
        profile.SetShapeValues("target_size", new[] { 1, 2 }, new[] { 2, 3 }, new[] { 3, 6 });
        config.AddOptimizationProfile(profile);
        using var serialized = builder.BuildSerializedNetwork(network, config);
        using var engine = runtime.Deserialize(serialized);
        var host = new[] { HostShapeChecks.Shape(new[] { 2, 3 }) };
        float[] values = { 1, 2, 3, 4, 5, 6 };
        foreach (int fault in new[] { 1, 2, 3, 4 })
        {
            using var memory = new CudaMemory(24);
            using var stream = new CudaStream();
            memory.CopyFrom(values, 6);
            var device = new[] { TensorRtDeviceTensor.FromMemory<float>("values", memory, new TensorRtDims(new[] { 6 })) };
            using var session = new TensorRtDynamicOutputSession(engine);
            var owners = (Dictionary<string, TensorRtOutputAllocatorCallbackOwner>)GetPrivate(session, "_owners")!;
            TensorRtOutputAllocatorCallbackOwner owner = owners["reshaped"];
            float[]? retained = fault == 1 ? null : session.RunMixed(host, device, stream)["reshaped"].GetValues<float>();
            NativeBridgeLibraryLoader.EnsureInitialized(typeof(DynamicOutputFaultInjectionRuntimeTests).Assembly);
            Assert.Equal(BridgeStatusCode.Ok, SetNativeTestFault(owner.NativeHandle, fault, fault == 3 ? 3U : 1U));
            if (fault == 4) Assert.Throws<BridgeProbeException>(() => session.Dispose());
            else Assert.Throws<InvalidOperationException>(() => session.RunMixed(host, device, stream));
            var inputs = (System.Collections.IDictionary)GetPrivate(session, "_hostShapeInputs")!;
            var pinned = (CudaPinnedMemory)GetPrivate(inputs["target_size"]!, "Memory")!;
            byte[] copied = new byte[8];
            pinned.CopyTo(copied);
            Assert.Equal(new[] { 2, 3 }.SelectMany(BitConverter.GetBytes).ToArray(), copied);
            if (fault == 3)
            {
                memory.Dispose(); stream.Dispose();
                Assert.Throws<BridgeProbeException>(() => session.Dispose());
                Assert.False(session.IsDisposed);
                pinned.CopyTo(copied);
                Assert.Equal(new[] { 2, 3 }.SelectMany(BitConverter.GetBytes).ToArray(), copied);
                Assert.NotNull(GetPrivate(session, "_failedMemoryLeases"));
            }
            session.Dispose();
            Assert.True(session.IsDisposed);
            Assert.Throws<ObjectDisposedException>(() => pinned.CopyTo(copied));
            Assert.Equal(0UL, session.GetOutputAllocationSnapshots()["reshaped"].LiveAllocationBytes);
            if (retained != null) Assert.Equal(values, retained);
            if (fault != 3) stream.Synchronize();
        }
    }

    private static object? GetPrivate(object instance, string name) =>
        instance.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(instance);

    private static TensorRtOutputAllocatorCallbackOwner GetOwner(TensorRtDynamicOutputSession session) =>
        ((Dictionary<string, TensorRtOutputAllocatorCallbackOwner>)GetPrivate(session, "_owners")!)["indices"];

    private static void SetFault(TensorRtDynamicOutputSession session, int kind, uint count)
    {
        NativeBridgeLibraryLoader.EnsureInitialized(typeof(DynamicOutputFaultInjectionRuntimeTests).Assembly);
        BridgeStatusCode status = SetNativeTestFault(GetOwner(session).NativeHandle, kind, count);
        Assert.Equal(BridgeStatusCode.Ok, status);
    }

    [DllImport(BridgeConstants.NativeBridgeLibraryName, EntryPoint = "jyppx_trt10_output_allocator_owner_set_readback_test_fault", CallingConvention = CallingConvention.Cdecl)]
    private static extern BridgeStatusCode SetNativeTestFault(SafeTensorRtObjectHandle owner, int kind, uint count);
}

internal sealed class DynamicOutputFaultFactAttribute : FactAttribute
{
    public DynamicOutputFaultFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("JYPPX_RUN_DYNAMIC_OUTPUT_FAULT_TESTS") != "1")
            Skip = "Requires an opt-in Bridge built with JYPPX_DYNAMIC_OUTPUT_TEST_HOOKS=ON; never run against a production Bridge.";
    }
}
