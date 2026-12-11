using System;
using System.Collections.Generic;
using System.Linq;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

internal static partial class Program
{
    private static object CheckDynamicOutputs()
    {
        using TensorRtLogger logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using TensorRtRuntime runtime = new TensorRtRuntime(logger);
        using TensorRtBuilder builder = new TensorRtBuilder(logger);
        using TensorRtBuilderConfig config = builder.CreateBuilderConfig();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        config.SetMaxAuxStreams(0);
        config.ClearFlag(TensorRtBuilderFlag.Tf32);
        using TensorRtNetworkDefinition network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using TensorRtTensor input = network.AddInput("values", TensorRtDataType.Float, new TensorRtDims(new[] { -1 }));
        using TensorRtLayer nonzero = network.AddNonZero(input);
        using TensorRtTensor output = nonzero.GetOutput(0);
        output.Name = "indices";
        network.MarkOutput(output);
        using TensorRtOptimizationProfile profile = builder.CreateOptimizationProfile();
        profile.SetShape("values", new TensorRtDims(new[] { 8 }), new TensorRtDims(new[] { 32 }), new TensorRtDims(new[] { 1024 }));
        config.AddOptimizationProfile(profile);
        using TensorRtHostMemory serialized = builder.BuildSerializedNetwork(network, config);
        string engineSha256 = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(serialized.ToArray())).ToLowerInvariant();
        using TensorRtEngine engine = runtime.Deserialize(serialized);
        using TensorRtDynamicOutputSession session = new TensorRtDynamicOutputSession(engine,
            new TensorRtDynamicOutputSessionOptions(maxDeviceOutputBytes: 16384, maxHostOutputBytes: 8192));
        var cases = new List<object>();
        int[]? retained = null;
        foreach (int length in new[] { 8, 32, 1024, 8, 8 })
        {
            float[] values = Enumerable.Range(0, length).Select(i => cases.Count == 4 ? 0f : i % 3 == 1 ? -i - 1f : 0f).ToArray();
            int[] expected = Enumerable.Range(0, length).Where(i => values[i] != 0).ToArray();
            IReadOnlyDictionary<string, TensorRtHostTensor> result = session.Run(new[] { TensorRtHostTensor.FromArray("values", values, new TensorRtDims(new[] { length })) });
            TensorRtHostTensor indices = result["indices"];
            int[] actual = indices.GetValues<int>();
            Require(actual.SequenceEqual(expected), "Native-owned NonZero indices differ from CPU reference.");
            Require(indices.Shape.Values.SequenceEqual(new[] { 1, expected.Length }), "Notified dynamic output shape differs.");
            if (retained == null) retained = actual;
            else Require(!ReferenceEquals(retained, actual), "Dynamic output arrays alias a prior run.");
            TensorRtOutputAllocatorRuntimeSnapshot snapshot = session.GetOutputAllocationSnapshots()["indices"];
            Require(snapshot.LiveAllocationBytes <= 16384 && snapshot.LiveAllocationCount == 1, "Native output exceeded its allocation budget.");
            cases.Add(new { inputLength = length, actualShape = indices.Shape.Values, count = actual.Length,
                snapshot.AllocationCount, snapshot.ReuseCount, snapshot.LiveAllocationBytes, snapshot.PeakLiveAllocationBytes, exact = true });
        }
        TensorRtOutputAllocatorRuntimeSnapshot steadyBefore = session.GetOutputAllocationSnapshots()["indices"];
        float[] steadyValues = new float[] { 0, 1, 0, 0, -3, 0, 0, 7 };
        TensorRtHostTensor steadyInput = TensorRtHostTensor.FromArray("values", steadyValues, new TensorRtDims(new[] { 8 }));
        for (int i = 0; i < 1000; i++)
        {
            int[] actual = session.Run(new[] { steadyInput })["indices"].GetValues<int>();
            Require(actual.SequenceEqual(new[] { 1, 4, 7 }), "Steady native output differs.");
        }
        TensorRtOutputAllocatorRuntimeSnapshot steadyAfter = session.GetOutputAllocationSnapshots()["indices"];
        Require(steadyBefore.AllocationCount == steadyAfter.AllocationCount && steadyBefore.LiveAllocationBytes == steadyAfter.LiveAllocationBytes,
            "Steady dynamic inference increased native allocations.");
        object validationFailures = CheckDynamicFailureCases(engine);
        object affinity = CheckDynamicContextAffinity(engine);
        object concurrency = CheckDynamicConcurrency(engine);
        object borrowed = CheckBorrowedInputs(engine);
        object borrowedLifetime = CheckBorrowedLifetime(engine);
        using (TensorRtEngine borrowedEngine = runtime.Deserialize(serialized))
        using (TensorRtDynamicOutputSession leased = new TensorRtDynamicOutputSession(borrowedEngine))
        {
            borrowedEngine.Dispose();
            Require(leased.Run(new[] { steadyInput })["indices"].GetValues<int>().SequenceEqual(new[] { 1, 4, 7 }), "Engine lease did not survive caller disposal.");
        }
        object typedControls = CheckControlBindings(useDynamicSession: true);
        object namedNumeric = CheckDynamicNamedNumeric();
        session.Dispose();
        Require(retained!.SequenceEqual(new[] { 1, 4, 7 }), "Prior managed output changed after session disposal.");
        TensorRtOutputAllocatorRuntimeSnapshot released = session.GetOutputAllocationSnapshots()["indices"];
        TensorRtDynamicOutputCallbackCounts callbackCounts = session.GetOutputCallbackCounts()["indices"];
        Require(released.LiveAllocationCount == 0 && released.LiveAllocationBytes == 0, "Session leaked native-owned output memory.");
        Expect<ObjectDisposedException>(() => session.Run(Array.Empty<TensorRtHostTensor>()));
        return new { schemaVersion = 1, status = "passed", recordedAtUtc = DateTimeOffset.UtcNow,
            gpu = CudaDevice.CurrentProperties.Info.Name, tensorRt = "10.11.0", model = "data-dependent-nonzero",
            engineSha256, cases, nativeOwnedReadbackPassed = true, priorResultsSurviveDispose = true,
            steadyIterations = 1000, steadyLiveBytes = steadyAfter.LiveAllocationBytes, steadyAllocationCount = steadyAfter.AllocationCount,
            validationFailures, affinity, concurrency, borrowed, borrowedLifetime, typedControls, namedNumeric, engineLeasePassed = true,
            released.AllocationCount, released.ReleaseCount, released.LiveAllocationCount, released.LiveAllocationBytes,
            callbackCounts,
            fullOwnershipGatePassed = false };
    }

    private static object CheckDynamicFailureCases(TensorRtEngine engine)
    {
        float[] values = new float[] { 0, 1, 0, 0, -3, 0, 0, 7 };
        TensorRtHostTensor input = TensorRtHostTensor.FromArray("values", values, new TensorRtDims(new[] { 8 }));
        using (var session = new TensorRtDynamicOutputSession(engine))
        {
            Expect<ArgumentException>(() => session.Run(Array.Empty<TensorRtHostTensor>()));
            Expect<ArgumentException>(() => session.Run(new[] { input, input }));
            Expect<ArgumentException>(() => session.Run(new[] { TensorRtHostTensor.FromArray("wrong", values, input.Shape) }));
            Expect<NotSupportedException>(() => session.Run(new[] { TensorRtHostTensor.FromArray("values", new int[8], input.Shape) }));
            Expect<ArgumentOutOfRangeException>(() => session.Run(new[] { TensorRtHostTensor.FromArray("values", new float[1025], new TensorRtDims(new[] { 1025 })) }));
            Require(session.Run(new[] { input })["indices"].GetValues<int>().SequenceEqual(new[] { 1, 4, 7 }), "Argument rejection faulted a reusable session.");
        }
        using (var session = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxInputBytes: 4)))
            Expect<ArgumentOutOfRangeException>(() => session.Run(new[] { input }));
        using (var session = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxHostOutputBytes: 4)))
        {
            ExpectFailureMessage(() => session.Run(new[] { input }), "Host output budget");
            ExpectFailureMessage(() => session.Run(new[] { input }), "faulted");
            session.Dispose();
            Require(session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes == 0, "Host budget rejection leaked native output.");
        }
        using (var session = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxDeviceOutputBytes: 128)))
        {
            ExpectFailureMessage(() => session.Run(new[] { input }), "budget");
            session.Dispose();
            Require(session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes == 0, "Device budget rejection leaked output.");
        }
        return new { missingDuplicateUnknownInputs = "passed", dtype = "passed", profile = "passed", inputBudget = "passed",
            hostBudgetBeforeResultAllocation = "passed", deviceBudgetIncludingPadding = "passed", faultedSessionRejection = "passed" };
    }

    private static void ExpectFailureMessage(Action action, string message)
    {
        try { action(); }
        catch (Exception exception)
        {
            Require(exception.Message.Contains(message, StringComparison.OrdinalIgnoreCase), "Failure diagnostic omitted: " + message + "; actual: " + exception);
            return;
        }
        throw new InvalidOperationException("Expected failure containing " + message);
    }

    private static object CheckDynamicNamedNumeric()
    {
        using TensorRtLogger logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using TensorRtRuntime runtime = new TensorRtRuntime(logger);
        using TensorRtBuilder builder = new TensorRtBuilder(logger);
        using TensorRtBuilderConfig config = builder.CreateBuilderConfig();
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        config.SetMaxAuxStreams(0);
        config.ClearFlag(TensorRtBuilderFlag.Tf32);
        using TensorRtNetworkDefinition network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using TensorRtTensor left = network.AddInput("left", TensorRtDataType.Float, new TensorRtDims(new[] { -1, 4 }));
        using TensorRtTensor right = network.AddInput("right", TensorRtDataType.Float, new TensorRtDims(new[] { -1, 4 }));
        using TensorRtLayer sum = network.AddElementWise(left, right, TensorRtElementWiseOperation.Sum);
        using TensorRtLayer difference = network.AddElementWise(left, right, TensorRtElementWiseOperation.Subtract);
        using TensorRtTensor sumOutput = sum.GetOutput(0);
        using TensorRtTensor differenceOutput = difference.GetOutput(0);
        sumOutput.Name = "sum";
        differenceOutput.Name = "difference";
        network.MarkOutput(sumOutput);
        network.MarkOutput(differenceOutput);
        using TensorRtOptimizationProfile profile = builder.CreateOptimizationProfile();
        foreach (string name in new[] { "left", "right" })
            profile.SetShape(name, new TensorRtDims(new[] { 1, 4 }), new TensorRtDims(new[] { 2, 4 }), new TensorRtDims(new[] { 8, 4 }));
        config.AddOptimizationProfile(profile);
        using TensorRtHostMemory serialized = builder.BuildSerializedNetwork(network, config);
        using TensorRtEngine engine = runtime.Deserialize(serialized);
        using TensorRtDynamicOutputSession session = new TensorRtDynamicOutputSession(engine);
        using CudaMemory deviceLeft = new CudaMemory(128);
        using CudaMemory deviceRight = new CudaMemory(128);
        using CudaStream borrowedStream = new CudaStream();
        using CudaPinnedMemory pinnedLeft = new CudaPinnedMemory(128);
        using CudaPinnedMemory pinnedRight = new CudaPinnedMemory(128);
        foreach (int length in new[] { 1, 2, 8, 1 })
        {
            float[] a = Enumerable.Range(0, length * 4).Select(i => (float)(3 * i - 17)).ToArray();
            float[] b = Enumerable.Range(0, length * 4).Select(i => (float)(5 - 2 * i)).ToArray();
            var shape = new TensorRtDims(new[] { length, 4 });
            var result = session.Run(new[] { TensorRtHostTensor.FromArray("right", b, shape), TensorRtHostTensor.FromArray("left", a, shape) });
            Require(result["sum"].Shape.Values.SequenceEqual(shape.Values), "Numeric session notified shape differs.");
            Require(result["sum"].GetValues<float>().SequenceEqual(a.Zip(b, (x, y) => x + y)), "Numeric session sum differs.");
            Require(result["difference"].GetValues<float>().SequenceEqual(a.Zip(b, (x, y) => x - y)), "Numeric session difference differs.");
            pinnedLeft.CopyFrom(a);
            pinnedRight.CopyFrom(b);
            deviceRight.CopyFromAsync(pinnedRight, length * 4 * sizeof(float), borrowedStream);
            deviceLeft.CopyFromAsync(pinnedLeft, length * 4 * sizeof(float), borrowedStream);
            var deviceResult = session.RunDevice(new[] { TensorRtDeviceTensor.FromMemory<float>("right", deviceRight, shape),
                TensorRtDeviceTensor.FromMemory<float>("left", deviceLeft, shape) }, borrowedStream);
            Require(deviceResult["sum"].GetValues<float>().SequenceEqual(result["sum"].GetValues<float>()), "Device numeric sum differs from host.");
            Require(deviceResult["difference"].GetValues<float>().SequenceEqual(result["difference"].GetValues<float>()), "Device numeric subtraction differs from host.");
            Require(deviceResult["sum"].Shape.Values.SequenceEqual(shape.Values), "Device numeric active shape differs.");
        }
        session.Dispose();
        Require(session.GetOutputAllocationSnapshots().Values.All(s => s.LiveAllocationBytes == 0), "Multi-output session leaked.");
        borrowedStream.Synchronize();
        deviceLeft.CopyFrom(new float[4], 4);
        object mixed = CheckMixedNumeric(engine);
        return new { status = "passed", lengths = new[] { 1, 2, 8, 1 }, inputOrder = new[] { "right", "left" }, exact = true, outputCount = 2, mixed,
            hostAndDeviceEquivalent = true, queuedH2DOnCallerStream = true, callerResourcesSurviveSessionDispose = true };
    }
}
