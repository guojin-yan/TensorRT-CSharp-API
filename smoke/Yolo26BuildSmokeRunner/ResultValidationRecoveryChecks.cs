using System.Security.Cryptography;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

// Runs a real image-dependent TensorRT graph. Nonzero images make its final
// padding invalid, so the public Tools result validator rejects completed GPU
// output. This synthetic fixture is not official YOLO accuracy evidence.
internal static class ResultValidationRecoveryChecks
{
    internal static int Run(string[] args)
    {
        if (args.Length != 2) throw new ArgumentException("--result-validation-recovery <new-owned-work-root> <report>");
        string root = Path.GetFullPath(args[0]);
        if (Directory.Exists(root)) throw new IOException("Work root must be new.");
        string report = Path.GetFullPath(args[1]);
        if (report.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Retained evidence must be outside the work root.");
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "owner.txt"), "Yolo26BuildSmokeRunner.ResultValidationRecoveryChecks");
        var checks = new List<object>();
        var checkpoints = new List<object>();
        void Save(string status, Exception? error = null) => File.WriteAllText(report, JsonSerializer.Serialize(new {
            schemaVersion = 1, recordedAtUtc = DateTimeOffset.UtcNow, status,
            processId = Environment.ProcessId, platform = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
            scope = "real TensorRT GPU execution and D2H followed by public Yolo26Session result-validation failure; synthetic Detect contract graph",
            expectedError = new { code = "OutputContractMismatch", message = "Box padding must be zero." },
            checks, checkpoints, failure = error?.ToString(), officialModelAccuracyClaimed = false, canPromoteReleaseGate = false
        }, new JsonSerializerOptions { WriteIndented = true }));
        try
        {
            string onnx = Path.Combine(root, "synthetic-result-validation.onnx");
            byte[] model = CacheInitializationFixture.Create();
            File.WriteAllBytes(onnx, model);
            var built = new Yolo26EngineBuilder().Build(onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = Path.Combine(root, "engine-cache"), Fp16 = false, Tf32 = false });
            checks.Add(new { check = "real-parser-builder", status = "passed", onnxSha256 = Hash(model),
                onnxBytes = model.Length, built.CacheKey, built.Cache.EngineSha256, built.Cache.CacheHit });
            checks.Add(RawOutputProbe(built));
            Save("running");

            int[] sizes = { 32, 64, 128 };
            const int rounds = 64;
            var zeros = sizes.Select(size => new byte[size * size * 3]).ToArray();
            var ones = sizes.Select(size => Enumerable.Repeat((byte)1, size * size * 3).ToArray()).ToArray();
            var whites = sizes.Select(size => Enumerable.Repeat((byte)255, size * size * 3).ToArray()).ToArray();
            using var memory = new CudaMemory(zeros[^1].Length);
            using var stream = new CudaStream();
            using var session = new Yolo26Session(built);
            Yolo26Result? retained = null;
            string? retainedHash = null;
            foreach (int size in sizes)
            {
                int index = Array.IndexOf(sizes, size);
                retained ??= Valid(session.Run(Host(zeros[index], size)), size);
                retainedHash ??= RuntimeChecks.Snapshot(retained);
                Valid(session.Run(Host(zeros[index], size)), size);
                memory.CopyFrom<byte>(zeros[index], zeros[index].Length);
                Valid(session.Run(Device(memory, size), stream), size);
            }
            var warm = session.GetOutputAllocationSnapshots();
            Healthy(warm);
            Require(warm.Count == 4 && warm.Values.All(x => x.LiveAllocationCount > 0 && x.LiveAllocationBytes > 0),
                "Warmup did not allocate each real GPU output.");
            checkpoints.Add(new { phase = "warm", allocations = warm, callbacks = session.GetOutputCallbackCounts() });
            for (int round = 0; round < rounds; round++)
            {
                int index = round % sizes.Length, size = sizes[index];
                var beforeHost = session.GetOutputCallbackCounts();
                Reject(() => session.Run(Host(ones[index], size)));
                Advanced(beforeHost, session.GetOutputCallbackCounts(), requireCallerStream: false);
                Stable(warm, session.GetOutputAllocationSnapshots());
                Require(RuntimeChecks.Snapshot(Valid(session.Run(Host(zeros[index], size)), size)) == retainedHash,
                    "Host recovery changed the zero-image result.");

                memory.CopyFrom<byte>(whites[index], whites[index].Length);
                var beforeDevice = session.GetOutputCallbackCounts();
                Reject(() => session.Run(Device(memory, size), stream));
                Advanced(beforeDevice, session.GetOutputCallbackCounts(), requireCallerStream: true);
                Stable(warm, session.GetOutputAllocationSnapshots());
                // Exercise both borrowed wrappers immediately after the exception.
                var readback = new byte[whites[index].Length];
                memory.CopyTo<byte>(readback, readback.Length);
                stream.Synchronize();
                Require(readback.AsSpan().SequenceEqual(whites[index]), "Failure released or changed caller-owned input memory.");
                memory.CopyFrom<byte>(zeros[index], zeros[index].Length);
                Require(RuntimeChecks.Snapshot(Valid(session.Run(Device(memory, size), stream), size)) == retainedHash,
                    "Device recovery changed the zero-image result.");
                Stable(warm, session.GetOutputAllocationSnapshots());
                Require(RuntimeChecks.Snapshot(retained!) == retainedHash, "A later Run changed the retained result.");
                if (round == 0 || (round + 1) % 16 == 0)
                {
                    checkpoints.Add(new { phase = "failure-and-recovery", completedRounds = round + 1,
                        allocations = session.GetOutputAllocationSnapshots(), callbacks = session.GetOutputCallbackCounts() });
                    Save("running");
                }
            }
            session.Dispose();
            var released = session.GetOutputAllocationSnapshots();
            Released(released);
            Require(RuntimeChecks.Snapshot(retained!) == retainedHash, "Dispose changed the retained result.");
            memory.CopyFrom<byte>(ones[0], ones[0].Length);
            stream.Synchronize();
            var afterDispose = new byte[ones[0].Length];
            memory.CopyTo<byte>(afterDispose, afterDispose.Length);
            Require(afterDispose.AsSpan().SequenceEqual(ones[0]), "Session Dispose took ownership of caller memory or Stream.");
            checkpoints.Add(new { phase = "disposed", allocations = released, callbacks = session.GetOutputCallbackCounts() });
            checks.Add(new { check = "public-result-validation-failure-and-same-session-recovery", status = "passed",
                rounds, shapes = sizes.Select(x => new[] { 1, x, x, 3 }), hostFailures = rounds, deviceFailures = rounds,
                successfulRecoveries = rounds * 2, retainedResultUnchanged = true, callerMemoryAndStreamReusable = true,
                stableOutputAllocationsAfterWarmup = true, liveOutputAllocationsAfterDispose = 0 });
            using (var fresh = new Yolo26Session(built))
            {
                Valid(fresh.Run(Host(zeros[0], sizes[0])), sizes[0]);
                fresh.Dispose();
                Released(fresh.GetOutputAllocationSnapshots());
            }
            checks.Add(new { check = "new-session-after-disposed-failed-results", status = "passed" });
            checks.Add(ConcurrentFailureDisposal(built));
            Save("passed");
            return 0;
        }
        catch (Exception error) { Save("failed", error); Console.WriteLine(error); return 1; }
    }

    private static object RawOutputProbe(Yolo26EngineBuildResult built)
    {
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var runtime = new TensorRtRuntime(logger);
        using var engine = runtime.Deserialize(built.Cache.GetEngineBytes());
        using var session = new TensorRtDynamicOutputSession(engine);
        IReadOnlyDictionary<string, TensorRtHostTensor> Read(byte value) => session.Run(new[] {
            TensorRtHostTensor.FromArray("images", Enumerable.Repeat(value, 32 * 32 * 3).ToArray(), new TensorRtDims(new[] { 1, 32, 32, 3 })) });
        var zero = Read(0);
        foreach (byte value in new byte[] { 1, 255 })
        {
            var result = Read(value);
            Require(result["boxes"].GetValues<float>().All(x => x == value), "Actual GPU boxes do not match image mean.");
            Require(result["num_detections"].GetValues<int>().Single() == 0 && result["scores"].GetValues<float>().All(x => x == 0) &&
                result["class_ids"].GetValues<int>().All(x => x == -1), "Synthetic result prefix changed.");
        }
        session.Dispose();
        Released(session.GetOutputAllocationSnapshots());
        Require(zero["boxes"].GetValues<float>().All(x => x == 0), "Later failures or Dispose changed retained raw outputs.");
        return new { check = "raw-gpu-d2h-control", status = "passed", imageValues = new[] { 0, 1, 255 },
            expectedBoxValues = new[] { 0, 1, 255 }, checkedBoxElementsPerRun = 400, count = 0,
            rawRetainedOutputUnchangedAfterDispose = true, ownedOutputsReleased = true };
    }

    private static object ConcurrentFailureDisposal(Yolo26EngineBuildResult built)
    {
        using var session = new Yolo26Session(built);
        byte[] pixels = Enumerable.Repeat((byte)255, 32 * 32 * 3).ToArray();
        using var memory = new CudaMemory(pixels.Length);
        memory.CopyFrom<byte>(pixels, pixels.Length);
        using var stream = new CudaStream();
        using var ready = new ManualResetEventSlim();
        using var start = new ManualResetEventSlim();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var disposing = new ManualResetEventSlim();
        int timedOut = 0, device = CudaDevice.Current;
        HostFunction blocker = _ => { entered.Set(); if (!release.Wait(TimeSpan.FromSeconds(20))) Interlocked.Exchange(ref timedOut, 1); };
        IntPtr library = NativeLibrary.Load(OperatingSystem.IsWindows()
            ? Path.Combine(Environment.GetEnvironmentVariable("JYPPX_CUDA_ROOT")!, "bin/cudart64_12.dll") : "libcudart.so.12");
        var launch = Marshal.GetDelegateForFunctionPointer<LaunchHost>(NativeLibrary.GetExport(library, "cudaLaunchHostFunc"));
        var worker = Task.Run(() => {
            CudaDevice.SetCurrent(device);
            using (var initialize = new CudaMemory(1)) { }
            ready.Set();
            Require(start.Wait(TimeSpan.FromSeconds(15)), "Failure worker start timed out.");
            Reject(() => session.Run(Device(memory, 32), stream));
        });
        Task? disposal = null;
        try
        {
            Require(ready.Wait(TimeSpan.FromSeconds(10)), "Failure worker CUDA context did not initialize.");
            Require(launch(IntPtr.Zero, blocker, IntPtr.Zero) == 0, "Real CUDA blocking callback could not be launched.");
            Require(entered.Wait(TimeSpan.FromSeconds(10)), "Real CUDA blocking callback did not start.");
            start.Set();
            var inner = (TensorRtDynamicOutputSession)typeof(Yolo26Session).GetField("session", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(session)!;
            Require(SpinWait.SpinUntil(() => inner.IsRunning || worker.IsCompleted, TimeSpan.FromSeconds(10)) && inner.IsRunning,
                "Did not observe the blocked Device Run before result validation.");
            memory.Dispose();
            stream.Dispose();
            disposal = Task.Run(() => { disposing.Set(); session.Dispose(); });
            Require(disposing.Wait(TimeSpan.FromSeconds(5)) && !worker.IsCompleted && !disposal.Wait(100),
                "Failure Run or Dispose finished before the GPU dependency was released.");
            release.Set();
            Require(Task.WaitAll(new[] { worker, disposal }, TimeSpan.FromSeconds(30)), "Failure Run/Dispose did not finish after GPU release.");
            Require(timedOut == 0, "GPU blocker timed out.");
            Released(session.GetOutputAllocationSnapshots());
            Require(session.GetOutputCallbackCounts().Values.All(x => x.Asynchronous > 0 && x.NondefaultAsyncStreams > 0),
                "Blocked Run did not reach actual asynchronous output allocation on the borrowed Stream.");
        }
        finally
        {
            start.Set(); release.Set();
            try
            {
                Require(worker.Wait(TimeSpan.FromSeconds(30)), "Failure worker did not drain during cleanup.");
                if (disposal != null) Require(disposal.Wait(TimeSpan.FromSeconds(30)), "Dispose did not drain during cleanup.");
            }
            finally
            {
                GC.KeepAlive(blocker);
                NativeLibrary.Free(library);
            }
        }
        return new { check = "blocked-gpu-result-failure-with-concurrent-dispose", status = "passed",
            callerWrappersDisposedDuringRun = true, disposeWaitedForGpuCompletionAndResultFailure = true,
            expectedResultValidationErrorObserved = true, liveOwnedOutputBytesAfterDispose = 0,
            synchronization = "actual CUDA default-stream host callback blocks dependent borrowed stream; no test fault hooks" };
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate void HostFunction(IntPtr state);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate int LaunchHost(IntPtr stream, HostFunction callback, IntPtr state);

    private static Yolo26ImageInput Host(byte[] pixels, int size) => new(pixels, size, size, size * 3, Yolo26PixelFormat.Rgb24);
    private static Yolo26DeviceImageInput Device(CudaMemory pixels, int size) => new(pixels, size, size, Yolo26PixelFormat.Rgb24);
    private static Yolo26Result Valid(Yolo26Result value, int size)
    {
        Require(value is Yolo26DetectionResult result && result.Detections.Count == 0 && value.Width == size && value.Height == size,
            "Expected a valid empty detection result at the submitted source dimensions.");
        return value;
    }
    private static void Reject(Action action)
    {
        try { action(); }
        catch (Yolo26Exception error) when (error.Code == "OutputContractMismatch" && error.Message == "Box padding must be zero.") { return; }
        throw new InvalidOperationException("Expected the real completed GPU output to fail canonical box-padding validation.");
    }
    private static void Advanced(IReadOnlyDictionary<string, TensorRtDynamicOutputCallbackCounts> before,
        IReadOnlyDictionary<string, TensorRtDynamicOutputCallbackCounts> after, bool requireCallerStream)
    {
        Require(before.Count == 4 && after.Count == 4, "Expected four output callback counters.");
        foreach (var item in after)
        {
            var previous = before[item.Key];
            Require(item.Value.Synchronous + item.Value.Asynchronous > previous.Synchronous + previous.Asynchronous,
                "Result rejection occurred without a new real TensorRT allocation callback: " + item.Key);
            if (requireCallerStream) Require(item.Value.NondefaultAsyncStreams > previous.NondefaultAsyncStreams,
                "Device failure did not execute on the borrowed nondefault Stream: " + item.Key);
        }
    }
    private static void Healthy(IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> snapshots) =>
        Require(snapshots.Count == 4 && snapshots.Values.All(x => x.FailureCount == 0 && x.InFlightCallbackCount == 0),
            "An output allocator callback failed or remained in flight.");
    private static void Stable(IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> warm,
        IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> current)
    {
        Healthy(current);
        foreach (var item in current)
        {
            var baseline = warm[item.Key];
            Require(item.Value.AllocationCount == baseline.AllocationCount && item.Value.LiveAllocationCount == baseline.LiveAllocationCount &&
                item.Value.LiveAllocationBytes == baseline.LiveAllocationBytes && item.Value.PeakLiveAllocationBytes == baseline.PeakLiveAllocationBytes,
                "Repeated result failures grew owned GPU output allocations: " + item.Key);
        }
    }
    private static void Released(IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> snapshots)
    {
        Healthy(snapshots);
        Require(snapshots.Values.All(x => x.LiveAllocationCount == 0 && x.LiveAllocationBytes == 0 && x.AllocationCount == x.ReleaseCount && !x.IsAttached),
            "Dispose left a live/attached output allocator or unreleased output allocation.");
    }
    private static string Hash(byte[] value) => Convert.ToHexString(SHA256.HashData(value)).ToLowerInvariant();
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
}
