using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class SessionLifecycleChecks
{
    internal static int Run(string[] args)
    {
        if (args.Length != 4) throw new ArgumentException("Usage: --lifecycle <onnx-root> <fp32-cache-root> <raw-fixtures> <report>");
        var records = new List<object>();
        try
        {
            var built = Build("detect", args);
            using var document = JsonDocument.Parse(File.ReadAllText(Path.Combine(args[2], "detect.00.min.json")));
            var data = document.RootElement;
            byte[] pixels = File.ReadAllBytes(Path.Combine(args[2], data.GetProperty("images").GetProperty("file").GetString()!));
            var input = new Yolo26ImageInput(pixels, 32, 32, 96, Yolo26PixelFormat.Rgb24);
            string baselineHash;
            using (var session = new Yolo26Session(built))
            {
                var baseline = session.Run(input);
                RuntimeChecks.Validate(baseline, data, args[2], false);
                baselineHash = RuntimeChecks.Snapshot(baseline);
                Expect("InputDataTypeMismatch", () => session.Run(new Yolo26ImageInput(pixels, 32, 32, 95, Yolo26PixelFormat.Rgb24)));
                Expect("InputDataTypeMismatch", () => session.Run(new Yolo26ImageInput(pixels.AsMemory(0, pixels.Length - 1), 32, 32, 96, Yolo26PixelFormat.Rgb24)));
                Expect("InputDataTypeMismatch", () => session.Run(new Yolo26ImageInput(pixels, 32, 32, 96, (Yolo26PixelFormat)999)));
                using var stream = new CudaStream();
                using var memory = new CudaMemory(pixels.Length);
                memory.CopyFrom<byte>(pixels, pixels.Length);
                using (var shortMemory = new CudaMemory(1))
                    Expect("InputDataTypeMismatch", () => session.Run(new Yolo26DeviceImageInput(shortMemory, 32, 32, Yolo26PixelFormat.Rgb24), stream));
                var disposedMemory = new CudaMemory(pixels.Length); disposedMemory.Dispose();
                Expect("InputDataTypeMismatch", () => session.Run(new Yolo26DeviceImageInput(disposedMemory, 32, 32, Yolo26PixelFormat.Rgb24), stream));
                var disposedStream = new CudaStream(); disposedStream.Dispose();
                Expect("InputDataTypeMismatch", () => session.Run(new Yolo26DeviceImageInput(memory, 32, 32, Yolo26PixelFormat.Rgb24), disposedStream));
                records.Add(new { check="input-stride-length-enum-device-capacity-disposed", status="passed", negativeCases=6 });
                records.Add(ForeignContext(session, input, memory, stream));
                records.Add(ForeignDevice(session, input, memory, stream));
                Require(RuntimeChecks.Snapshot(session.Run(input)) == RuntimeChecks.Snapshot(baseline), "Input rejection changed the next valid result.");
                session.Dispose(); memory.CopyFrom<byte>(pixels, pixels.Length); stream.Synchronize();
                Require(RuntimeChecks.Snapshot(baseline) == baselineHash, "Dispose changed the retained result.");
                Require(session.GetOutputAllocationSnapshots().Values.All(x => x.LiveAllocationCount == 0 && x.LiveAllocationBytes == 0), "Owned output allocation leaked after Dispose.");
            }
            foreach (var options in new[] { new Yolo26SessionOptions { MaxInputBytes=1 }, new Yolo26SessionOptions { MaxHostResultBytes=1 } })
            {
                using var bounded = new Yolo26Session(built, options);
                Expect("ResourceLimitExceeded", () => bounded.Run(input));
                Require(bounded.GetOutputCallbackCounts().Values.All(x => x.Asynchronous == 0 && x.Synchronous == 0), "A preflight budget rejection reached enqueue callbacks.");
            }
            var segment = Build("segment", args);
            using (var bounded = new Yolo26Session(segment, new Yolo26SessionOptions { MaxDeviceOutputBytes=50000 }))
            {
                Expect("ResourceLimitExceeded", () => bounded.Run(input));
                Require(bounded.GetOutputAllocationSnapshots().Values.All(x => x.LiveAllocationBytes == 0), "Device budget rejection allocated outputs.");
                Require(bounded.GetOutputCallbackCounts().Values.All(x => x.Asynchronous == 0 && x.Synchronous == 0), "Device budget rejection reached enqueue callbacks.");
            }
            records.Add(new { check="input-host-device-budgets-before-enqueue", status="passed", negativeCases=3 });
            records.Add(ConcurrentDisposal(built, pixels, baselineHash));
            Write(args[3], "passed", records, null);
            return 0;
        }
        catch (Exception error) { Write(args[3], "failed", records, error.ToString()); Console.WriteLine(error); return 1; }
    }

    private static Yolo26EngineBuildResult Build(string task, string[] args) => new Yolo26EngineBuilder().Build(
        Path.Combine(args[0], task + ".e2e.onnx"), new Yolo26EngineBuildOptions { CacheDirectory=Path.Combine(args[1], task), CachePolicy=EngineArtifactCachePolicy.ReadOnly });

    private static object ForeignContext(Yolo26Session session, Yolo26ImageInput input, CudaMemory goodMemory, CudaStream goodStream)
    {
        using var driver = new Driver();
        Check(driver.Get(out IntPtr original)); Check(driver.Create(out IntPtr foreign, 0, CudaDevice.Current));
        CudaMemory? memory = null; CudaStream? stream = null;
        try
        {
            memory = new CudaMemory(3072); stream = new CudaStream();
            Expect("DeviceContextMismatch", () => session.Run(input));
            Check(driver.Set(original));
            Expect("DeviceContextMismatch", () => session.Run(new Yolo26DeviceImageInput(memory, 32, 32, Yolo26PixelFormat.Rgb24), goodStream));
            Expect("DeviceContextMismatch", () => session.Run(new Yolo26DeviceImageInput(goodMemory, 32, 32, Yolo26PixelFormat.Rgb24), stream));
        }
        finally
        {
            Check(driver.Set(foreign)); memory?.Dispose(); stream?.Dispose();
            Check(driver.Set(original)); Check(driver.Destroy(foreign));
        }
        return new { check="actual-foreign-cuda-context", status="passed", sessionMemoryStreamRejected=true };
    }

    private static object ForeignDevice(Yolo26Session session, Yolo26ImageInput input, CudaMemory goodMemory, CudaStream goodStream)
    {
        int count = CudaDevice.Count;
        if (count < 2) return new { check="actual-foreign-cuda-device", status="pending", availableCudaDevices=count,
            physicalOtherGpu="pending-single-gpu", reason="Two CUDA devices are required for real foreign-device allocations and streams." };
        int original = CudaDevice.Current, other = (original + 1) % count;
        CudaMemory? memory = null; CudaStream? stream = null;
        try
        {
            CudaDevice.SetCurrent(other);
            memory = new CudaMemory(3072); stream = new CudaStream();
            Expect("DeviceContextMismatch", () => session.Run(input));
            CudaDevice.SetCurrent(original);
            Expect("DeviceContextMismatch", () => session.Run(new Yolo26DeviceImageInput(memory, 32, 32, Yolo26PixelFormat.Rgb24), goodStream));
            Expect("DeviceContextMismatch", () => session.Run(new Yolo26DeviceImageInput(goodMemory, 32, 32, Yolo26PixelFormat.Rgb24), stream));
        }
        finally
        {
            try { CudaDevice.SetCurrent(other); memory?.Dispose(); stream?.Dispose(); }
            finally { CudaDevice.SetCurrent(original); }
        }
        return new { check="actual-foreign-cuda-device", status="passed", availableCudaDevices=count,
            testedCudaDevices=new[] { original, other }, currentDeviceMemoryStreamRejectedBeforeEnqueue=true };
    }

    private static object ConcurrentDisposal(Yolo26EngineBuildResult built, byte[] pixels, string baselineHash)
    {
        var session = new Yolo26Session(built);
        var memory = new CudaMemory(pixels.Length); memory.CopyFrom<byte>(pixels, pixels.Length);
        var stream = new CudaStream();
        using var ready = new ManualResetEventSlim(); using var start = new ManualResetEventSlim();
        using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
        using var disposing = new ManualResetEventSlim();
        int timedOut = 0;
        HostFunction blocker = _ => { entered.Set(); if (!release.Wait(TimeSpan.FromSeconds(20))) Interlocked.Exchange(ref timedOut, 1); };
        using var native = new RuntimeApi();
        int device = CudaDevice.Current;
        var worker = Task.Run(() => {
            CudaDevice.SetCurrent(device); using (var initialize = new CudaMemory(1)) { }
            ready.Set(); Require(start.Wait(TimeSpan.FromSeconds(15)), "Worker start timed out.");
            return session.Run(new Yolo26DeviceImageInput(memory, 32, 32, Yolo26PixelFormat.Rgb24), stream);
        });
        Task? disposal = null;
        try
        {
            Require(ready.Wait(TimeSpan.FromSeconds(10)), "Worker CUDA context did not initialize.");
            Check(native.Launch(IntPtr.Zero, blocker, IntPtr.Zero));
            Require(entered.Wait(TimeSpan.FromSeconds(10)), "Real CUDA blocking callback did not start.");
            start.Set();
            var inner = (TensorRtDynamicOutputSession)typeof(Yolo26Session).GetField("session", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(session)!;
            Require(SpinWait.SpinUntil(() => inner.IsRunning || worker.IsCompleted, TimeSpan.FromSeconds(10)) && inner.IsRunning, "Did not observe the blocked Device Run.");
            Expect("ExecutionAlreadyInFlight", () => session.Run(new Yolo26ImageInput(pixels, 32, 32, 96, Yolo26PixelFormat.Rgb24)));
            memory.Dispose(); stream.Dispose();
            disposal = Task.Run(() => { disposing.Set(); session.Dispose(); });
            Require(disposing.Wait(TimeSpan.FromSeconds(5)) && !worker.IsCompleted && !disposal.Wait(100), "Run/Dispose finished before the GPU dependency was released.");
            release.Set();
            Require(Task.WaitAll(new Task[] { worker, disposal }, TimeSpan.FromSeconds(30)), "Run/Dispose did not finish after the callback released.");
            Require(timedOut == 0, "Blocking callback timed out.");
            Require(RuntimeChecks.Snapshot(worker.Result) == baselineHash, "Borrowed resource disposal changed the completed GPU output.");
            Require(session.GetOutputAllocationSnapshots().Values.All(x => x.LiveAllocationCount == 0 && x.LiveAllocationBytes == 0), "Concurrent disposal leaked output allocations.");
        }
        finally
        {
            start.Set(); release.Set(); worker.Wait(TimeSpan.FromSeconds(30)); disposal?.Wait(TimeSpan.FromSeconds(30));
            session.Dispose(); memory.Dispose(); stream.Dispose(); GC.KeepAlive(blocker);
        }
        return new { check="actual-blocked-gpu-run", status="passed", concurrentRunRejected=true,
            callerWrappersDisposedDuringRun=true, disposeWaitedForCompletion=true, liveOutputBytesAfterDispose=0 };
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate void HostFunction(IntPtr state);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate int GetContext(out IntPtr context);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate int CreateContext(out IntPtr context, uint flags, int device);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate int ContextAction(IntPtr context);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] private delegate int LaunchHost(IntPtr stream, HostFunction function, IntPtr state);
    private sealed class Driver : IDisposable
    {
        private readonly IntPtr library = NativeLibrary.Load(OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1");
        internal GetContext Get => Marshal.GetDelegateForFunctionPointer<GetContext>(NativeLibrary.GetExport(library, "cuCtxGetCurrent"));
        internal CreateContext Create => Marshal.GetDelegateForFunctionPointer<CreateContext>(NativeLibrary.GetExport(library, "cuCtxCreate_v2"));
        internal ContextAction Set => Marshal.GetDelegateForFunctionPointer<ContextAction>(NativeLibrary.GetExport(library, "cuCtxSetCurrent"));
        internal ContextAction Destroy => Marshal.GetDelegateForFunctionPointer<ContextAction>(NativeLibrary.GetExport(library, "cuCtxDestroy_v2"));
        public void Dispose() => NativeLibrary.Free(library);
    }
    private sealed class RuntimeApi : IDisposable
    {
        private readonly IntPtr library = NativeLibrary.Load(OperatingSystem.IsWindows()
            ? Path.Combine(Environment.GetEnvironmentVariable("JYPPX_CUDA_ROOT")!, "bin/cudart64_12.dll") : "libcudart.so.12");
        internal LaunchHost Launch => Marshal.GetDelegateForFunctionPointer<LaunchHost>(NativeLibrary.GetExport(library, "cudaLaunchHostFunc"));
        public void Dispose() => NativeLibrary.Free(library);
    }
    private static void Check(int code) { if (code != 0) throw new InvalidOperationException("CUDA fixture status " + code); }
    private static void Require(bool value, string message) { if (!value) throw new InvalidOperationException(message); }
    private static void Expect(string code, Action action) { try { action(); } catch (Yolo26Exception error) when (error.Code == code) { return; } throw new InvalidOperationException("Expected " + code); }
    private static void Write(string path, string status, List<object> records, string? failure) => File.WriteAllText(path,
        JsonSerializer.Serialize(new { schemaVersion=1, recordedAtUtc=DateTimeOffset.UtcNow, status, records, failure, releaseGatesPromoted=false }, new JsonSerializerOptions { WriteIndented=true }));
}
