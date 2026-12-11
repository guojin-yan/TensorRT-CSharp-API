using System;
using System.Collections.Generic;
using System.Linq;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

internal static partial class Program
{
    private static object CheckNumericBindings(bool expectMissingDynamicAbi = false)
    {
        TensorRtEnvironmentSnapshot environment = TensorRtEnvironmentProbe.GetCurrent();
        Require(environment.TensorRt10.RuntimeCreationSupported && environment.TensorRt10.BuilderCreationSupported,
            "TensorRT 10 runtime/builder is required; a GPU skip is a failure.");
        CheckDeviceTransfers<byte>(new byte[] { 0, 1, 127, 255 });
        CheckDeviceTransfers<int>(new[] { int.MinValue, -1, 0, int.MaxValue });
        CheckDeviceTransfers<float>(new[] { -123.5f, -0f, float.PositiveInfinity, float.NaN });
        object controlTensors = CheckControlBindings();

        using TensorRtLogger logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using TensorRtRuntime runtime = new TensorRtRuntime(logger);
        using TensorRtBuilder builder = new TensorRtBuilder(logger);
        using TensorRtBuilderConfig config = builder.CreateBuilderConfig();
        using CudaStream stream = new CudaStream();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        config.SetMaxAuxStreams(0);
        config.SetProfileStream(stream);
        config.ClearFlag(TensorRtBuilderFlag.Tf32);
        using TensorRtNetworkDefinition network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using TensorRtTensor leftTensor = network.AddInput("left", TensorRtDataType.Float, new TensorRtDims(new[] { -1, 4 }));
        using TensorRtTensor rightTensor = network.AddInput("right", TensorRtDataType.Float, new TensorRtDims(new[] { -1, 4 }));
        using TensorRtLayer sumLayer = network.AddElementWise(leftTensor, rightTensor, TensorRtElementWiseOperation.Sum);
        using TensorRtLayer differenceLayer = network.AddElementWise(leftTensor, rightTensor, TensorRtElementWiseOperation.Subtract);
        using TensorRtTensor sumTensor = sumLayer.GetOutput(0);
        using TensorRtTensor differenceTensor = differenceLayer.GetOutput(0);
        sumTensor.Name = "sum";
        differenceTensor.Name = "difference";
        network.MarkOutput(sumTensor);
        network.MarkOutput(differenceTensor);
        using TensorRtOptimizationProfile profile = builder.CreateOptimizationProfile();
        foreach (string name in new[] { "left", "right" })
            profile.SetShape(name, new TensorRtDims(new[] { 1, 4 }), new TensorRtDims(new[] { 2, 4 }), new TensorRtDims(new[] { 8, 4 }));
        config.AddOptimizationProfile(profile);
        using TensorRtHostMemory serialized = builder.BuildSerializedNetwork(network, config);
        string engineSha256 = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(serialized.ToArray())).ToLowerInvariant();
        using TensorRtEngine engine = runtime.Deserialize(serialized);
        if (expectMissingDynamicAbi)
            ExpectFailureMessage(() => { using var unsupported = new TensorRtDynamicOutputSession(engine); }, "4.0.1 dynamic readback ABI");
        using TensorRtExecutionContext context = engine.CreateExecutionContext();
        using TensorRtInferenceBindings bindings = new TensorRtInferenceBindings(engine, context);
        float[] left = Enumerable.Range(0, 32).Select(i => (float)(3 * i - 17)).ToArray();
        float[] right = Enumerable.Range(0, 32).Select(i => (float)(5 - 2 * i)).ToArray();
        float[] sum = new float[32];
        float[] difference = new float[32];
        List<object> runs = new List<object>();
        Dictionary<string, CudaMemory> previous = new Dictionary<string, CudaMemory>();
        int allocationCount = 0;
        foreach (int length in new[] { 1, 2, 8, 1 })
        {
            TensorRtDims shape = new TensorRtDims(new[] { length, 4 });
            // Deliberately submit the second name first; subtraction exposes positional swaps.
            bindings.CopyInputFromHost<float>("right", right, length * 4, shape);
            if (runs.Count == 3)
                bindings.CopyInputFromHost<float>("left", (ReadOnlySpan<float>)left.AsMemory(0, length * 4).Span, shape);
            else
                bindings.CopyInputFromHost<float>("left", left, length * 4, shape);
            bindings.EnsureOutputBuffer("difference");
            bindings.EnsureOutputBuffer("sum");
            foreach (KeyValuePair<string, TensorRtInferenceBuffer> pair in bindings.Buffers)
            {
                if (!previous.TryGetValue(pair.Key, out CudaMemory? last) || !ReferenceEquals(last, pair.Value.Memory)) allocationCount++;
                previous[pair.Key] = pair.Value.Memory;
            }
            TensorRtInferenceExecutionSummary summary = bindings.EnqueueAsync(stream, synchronize: true);
            Array.Fill(sum, -9999f);
            Array.Fill(difference, -9999f);
            int count = bindings.ReadOutput("sum", sum);
            Require(bindings.ReadOutput("difference", difference.AsMemory().Span) == count && count == length * 4, "Output count differs.");
            for (int i = 0; i < count; i++)
                Require(sum[i] == left[i] + right[i] && difference[i] == left[i] - right[i], $"Numeric mismatch at {i}.");
            Require(sum.Skip(count).All(f => f == -9999f) && difference.Skip(count).All(f => f == -9999f), "Read wrote the inactive destination tail.");
            Require(bindings.ReadOutput<float>("sum").Length == count, "Materialized output includes stale tail.");
            Require(context.GetTensorShape("sum").Values.SequenceEqual(shape.Values), "Actual output shape differs.");
            Expect<ArgumentOutOfRangeException>(() => bindings.ReadOutput("sum", new float[count - 1]));
            Expect<NotSupportedException>(() => bindings.ReadOutput<int>("sum"));
            Expect<NotSupportedException>(() => bindings.CopyInputFromHost<int>("left", new int[count]));
            Expect<ArgumentOutOfRangeException>(() => bindings.CopyInputFromHost<float>("left", left, count - 1, shape));
            const int inferenceWarmup = 8;
            const int inferenceIterations = 64;
            for (int i = 0; i < inferenceWarmup; i++)
                RunReusedNumericIteration(bindings, stream, left, right, sum, difference, count);
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < inferenceIterations; i++)
                RunReusedNumericIteration(bindings, stream, left, right, sum, difference, count);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            Require(bindings.Buffers.All(pair => ReferenceEquals(pair.Value.Memory, previous[pair.Key])), "Steady numeric inference reallocated a tensor buffer.");
            runs.Add(new { length, elementCount = count, shape = context.GetTensorShape("sum").Values,
                activeBytesPerTensor = bindings.Buffers["sum"].SizeInBytes,
                capacityBytesPerTensor = bindings.Buffers["sum"].Memory.SizeInBytes,
                allocationCount, inferenceWarmup, inferenceIterations, managedAllocatedBytes = allocated,
                managedBytesPerInference = (double)allocated / inferenceIterations,
                exact = true, inactiveTailUnchanged = true, synchronized = summary.Synchronized });
        }
        Require(allocationCount == 12, "Expected four buffers to grow at min/opt/max, then be reused at min.");
        Expect<ArgumentOutOfRangeException>(() => bindings.CopyInputFromHost<float>("left", new float[36], new TensorRtDims(new[] { 9, 4 })));
        using (TensorRtExecutionContext missingContext = engine.CreateExecutionContext())
        using (TensorRtInferenceBindings missing = new TensorRtInferenceBindings(engine, missingContext))
        {
            missing.CopyInputFromHost<float>("right", right, 4, new TensorRtDims(new[] { 1, 4 }));
            missing.SetInputShape("left", new TensorRtDims(new[] { 1, 4 }));
            missing.EnsureOutputBuffer("sum");
            missing.EnsureOutputBuffer("difference");
            Expect<InvalidOperationException>(() => missing.EnqueueAsync(stream, synchronize: true));
        }
        CheckBorrowedBuffers(engine, stream, left, right);
        bindings.Dispose();
        Expect<ObjectDisposedException>(() => bindings.ReadOutput<float>("sum"));
        return new { status = "passed", tensorRt = environment.BuildInfo.TensorRtVersion, cuda = environment.BuildInfo.CudaToolkitVersion,
            gpu = CudaDevice.CurrentProperties.Info.Name, cudaRuntimeVersion = CudaDevice.RuntimeVersion,
            cudaDriverApiVersion = CudaDevice.DriverVersion, engineSha256, controlTensors,
            model = "core-builder-named-add-sub-fp32-no-tf32", profileL = new { min = 1, opt = 2, max = 8 },
            allocationMeasurementBoundary = "Current-thread managed bytes for two typed H2D copies, synchronous enqueue/readiness, two typed D2H reads and exact CPU checks; not a zero-allocation inference claim.",
            submissionOrder = new[] { "right", "left" }, runs, exact = true, gpuSkipped = false,
            missingDynamicAbiRejected = expectMissingDynamicAbi,
            checks = new[] { "typed-device-byte-int32-float32", "wrong-dtype", "short-source", "short-destination", "missing-input",
                "profile-out-of-range", "shape-shrink-no-stale-tail", "borrowed-buffer-preserved", "disposed-buffer", "disposed-bindings" } };
    }

    private static void RunReusedNumericIteration(TensorRtInferenceBindings bindings, CudaStream stream,
        float[] left, float[] right, float[] sum, float[] difference, int count)
    {
        bindings.CopyInputFromHost<float>("right", right, count);
        bindings.CopyInputFromHost<float>("left", left, count);
        bindings.EnqueueAsync(stream, synchronize: true);
        Require(bindings.ReadOutput("sum", sum) == count && bindings.ReadOutput("difference", difference.AsSpan()) == count,
            "Steady numeric output count differs.");
        for (int i = 0; i < count; i++)
            Require(sum[i] == left[i] + right[i] && difference[i] == left[i] - right[i], "Steady numeric output differs.");
    }

    private static void CheckDeviceTransfers<T>(T[] source) where T : unmanaged
    {
        using CudaMemory memory = new CudaMemory(64);
        T[] destination = new T[source.Length + 1];
        memory.CopyFrom(source, source.Length);
        memory.CopyTo(destination, source.Length);
        Require(source.SequenceEqual(destination.Take(source.Length)), $"Typed device {typeof(T)} round trip failed.");
        for (int i = 0; i < Warmup; i++)
        {
            memory.CopyFrom<T>((ReadOnlySpan<T>)source.AsSpan());
            memory.CopyTo<T>(destination.AsSpan(0, source.Length));
        }
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Iterations; i++)
        {
            memory.CopyFrom<T>(source, source.Length);
            memory.CopyTo<T>(destination.AsSpan(0, source.Length));
        }
        Require(GC.GetAllocatedBytesForCurrentThread() - before == 0, "Typed device transfer allocated managed memory.");
        memory.CopyFrom(Array.Empty<T>(), 0);
        memory.CopyTo(Array.Empty<T>(), 0);
        Expect<ArgumentOutOfRangeException>(() => memory.CopyFrom(source, -1));
        Expect<ArgumentOutOfRangeException>(() => memory.CopyTo(destination, destination.Length + 1));
        Expect<NotSupportedException>(() => memory.CopyFrom(new double[1], 1));
        memory.Dispose();
        Expect<ObjectDisposedException>(() => memory.CopyTo(destination, 1));
    }

    private static void CheckBorrowedBuffers(TensorRtEngine engine, CudaStream stream, float[] left, float[] right)
    {
        using CudaMemory borrowed = new CudaMemory(16);
        using TensorRtExecutionContext context = engine.CreateExecutionContext();
        using TensorRtInferenceBindings bindings = new TensorRtInferenceBindings(engine, context);
        TensorRtDims shape = new TensorRtDims(new[] { 1, 4 });
        bindings.UseDeviceBuffer("left", borrowed, shape);
        bindings.CopyInputFromHost<float>("left", left, 4, shape);
        bindings.CopyInputFromHost<float>("right", right, 4, shape);
        bindings.EnsureOutputBuffer("sum");
        bindings.EnsureOutputBuffer("difference");
        bindings.EnqueueAsync(stream, synchronize: true);
        Expect<InvalidOperationException>(() => bindings.CopyInputFromHost<float>("left", left, 32, new TensorRtDims(new[] { 8, 4 })));
        Require(context.GetTensorShape("left").Values.SequenceEqual(shape.Values), "Borrowed-capacity rejection changed input shape.");
        bindings.Dispose();
        float[] actual = new float[4];
        borrowed.CopyTo(actual, actual.Length);
        Require(actual.SequenceEqual(left.Take(4)), "Binding disposal freed or modified caller-owned memory.");
    }

    private static object CheckControlBindings(bool useDynamicSession = false)
    {
        using TensorRtLogger logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using TensorRtRuntime runtime = new TensorRtRuntime(logger);
        using TensorRtBuilder builder = new TensorRtBuilder(logger);
        using TensorRtBuilderConfig config = builder.CreateBuilderConfig();
        using TensorRtNetworkDefinition network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using TensorRtTensor control = network.AddInput("control", TensorRtDataType.Int32, new TensorRtDims(new[] { 4 }));
        using TensorRtLayer controlIdentity = network.AddIdentity(control);
        using TensorRtTensor controlOutput = controlIdentity.GetOutput(0);
        controlOutput.Name = "control_result";
        network.MarkOutput(controlOutput);
        using TensorRtTensor pixels = network.AddInput("pixels", TensorRtDataType.UInt8, new TensorRtDims(new[] { 4 }));
        using TensorRtLayer toFloat = network.AddIdentity(pixels);
        toFloat.SetOutputType(0, TensorRtDataType.Float);
        using TensorRtTensor intermediate = toFloat.GetOutput(0);
        using TensorRtLayer toByte = network.AddIdentity(intermediate);
        toByte.SetOutputType(0, TensorRtDataType.UInt8);
        using TensorRtTensor pixelOutput = toByte.GetOutput(0);
        pixelOutput.Name = "pixel_result";
        pixelOutput.DataType = TensorRtDataType.UInt8;
        network.MarkOutput(pixelOutput);
        using TensorRtTensor scalar = network.AddInput("scalar", TensorRtDataType.Float, new TensorRtDims(Array.Empty<int>()));
        using TensorRtLayer scalarIdentity = network.AddIdentity(scalar);
        using TensorRtTensor scalarOutput = scalarIdentity.GetOutput(0);
        scalarOutput.Name = "scalar_result";
        network.MarkOutput(scalarOutput);
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        config.ClearFlag(TensorRtBuilderFlag.Tf32);
        using TensorRtHostMemory serialized = builder.BuildSerializedNetwork(network, config);
        using TensorRtEngine engine = runtime.Deserialize(serialized);
        using TensorRtExecutionContext context = engine.CreateExecutionContext();
        using TensorRtInferenceBindings bindings = new TensorRtInferenceBindings(engine, context);
        using TensorRtDynamicOutputSession? dynamicSession = useDynamicSession ? new TensorRtDynamicOutputSession(engine) : null;
        using CudaMemory? controlDevice = useDynamicSession ? new CudaMemory(16) : null;
        using CudaMemory? pixelDevice = useDynamicSession ? new CudaMemory(4) : null;
        using CudaMemory? scalarDevice = useDynamicSession ? new CudaMemory(4) : null;
        using CudaStream? callerStream = useDynamicSession ? new CudaStream() : null;
        int[] controls = new[] { int.MinValue, -31, 97, int.MaxValue };
        byte[] values = new byte[] { 0, 1, 127, 255 };
        for (int run = 0; run < 2; run++)
        {
            bindings.CopyInputFromHost<int>("control", controls);
            bindings.CopyInputFromHost<byte>("pixels", values);
            bindings.CopyInputFromHost<float>("scalar", new[] { -17.5f }, new TensorRtDims(Array.Empty<int>()));
            bindings.EnsureOutputBuffer("control_result");
            bindings.EnsureOutputBuffer("pixel_result");
            bindings.EnsureOutputBuffer("scalar_result");
            bindings.ExecuteV2();
            Require(bindings.ReadOutput<int>("control_result").SequenceEqual(controls), "Int32 control tensor differs.");
            Require(bindings.ReadOutput<byte>("pixel_result").SequenceEqual(values), "UInt8 tensor differs.");
            Require(bindings.ReadOutput<float>("scalar_result").SequenceEqual(new[] { -17.5f }), "Float32 scalar differs.");
            if (dynamicSession != null)
            {
                var result = dynamicSession.Run(new[] {
                    TensorRtHostTensor.FromArray("pixels", values, new TensorRtDims(new[] { 4 })),
                    TensorRtHostTensor.FromArray("scalar", new[] { -17.5f }, new TensorRtDims(Array.Empty<int>())),
                    TensorRtHostTensor.FromArray("control", controls, new TensorRtDims(new[] { 4 })) });
                Require(result["control_result"].GetValues<int>().SequenceEqual(controls), "Dynamic session Int32 control differs.");
                Require(result["pixel_result"].GetValues<byte>().SequenceEqual(values), "Dynamic session UInt8 output differs.");
                Require(result["scalar_result"].GetValues<float>().SequenceEqual(new[] { -17.5f }), "Dynamic session scalar differs.");
                controlDevice!.CopyFrom(controls, controls.Length);
                pixelDevice!.CopyFrom(values, values.Length);
                scalarDevice!.CopyFrom(new[] { -17.5f }, 1);
                var borrowed = dynamicSession.RunDevice(new[] {
                    TensorRtDeviceTensor.FromMemory<byte>("pixels", pixelDevice, new TensorRtDims(new[] { 4 })),
                    TensorRtDeviceTensor.FromMemory<float>("scalar", scalarDevice, new TensorRtDims(Array.Empty<int>())),
                    TensorRtDeviceTensor.FromMemory<int>("control", controlDevice, new TensorRtDims(new[] { 4 })) }, callerStream);
                Require(borrowed["control_result"].GetValues<int>().SequenceEqual(controls), "Device Int32 control differs.");
                Require(borrowed["pixel_result"].GetValues<byte>().SequenceEqual(values), "Device UInt8 output differs.");
                Require(borrowed["scalar_result"].GetValues<float>().SequenceEqual(new[] { -17.5f }), "Device scalar differs.");
            }
            Expect<NotSupportedException>(() => bindings.CopyInputFromHost<float>("pixels", new float[4]));
            Expect<NotSupportedException>(() => bindings.CopyInputFromHost<byte>("control", values));
            Expect<NotSupportedException>(() => bindings.ReadOutput<int>("pixel_result"));
        }
        return new { uint8 = "passed", int32 = "passed", float32Scalar = "passed", repeatedRuns = 2, dynamicReadback = useDynamicSession, borrowedDeviceEquivalent = useDynamicSession };
    }
}
