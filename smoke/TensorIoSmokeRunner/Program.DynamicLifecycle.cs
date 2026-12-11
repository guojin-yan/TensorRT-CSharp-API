using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;

internal static partial class Program
{
    // Private Windows/Linux CUDA fixtures exercise context mismatch and a deterministically blocked Run.
    // They are not product entrypoints and never expose a borrowed native pointer to a consumer.
    private static object CheckDynamicContextAffinity(TensorRtEngine engine)
    {
        using var session = new TensorRtDynamicOutputSession(engine);
        var input = TensorRtHostTensor.FromArray("values", new float[] { 0, 1, 0, 0, -3, 0, 0, 7 }, new TensorRtDims(new[] { 8 }));
        DriverCheck(DynamicCuCtxGetCurrent(out IntPtr original), "get original context");
        Require(original != IntPtr.Zero, "Expected an initialized CUDA context.");
        DriverCheck(DynamicCuCtxCreate(out IntPtr other, 0, session.DeviceOrdinal), "create test context");
        try
        {
            ExpectFailureMessage(() => session.Run(new[] { input }), "device/context mismatch");
            DriverCheck(DynamicCuCtxSetCurrent(original), "restore original context");
            var result = session.Run(new[] { input });
            Require(result["indices"].GetValues<int>().SequenceEqual(new[] { 1, 4, 7 }), "Affinity rejection corrupted the next valid run.");
            DriverCheck(DynamicCuCtxSetCurrent(other), "select other context for disposal");
            session.Dispose();
            DriverCheck(DynamicCuCtxGetCurrent(out IntPtr restored), "query context after disposal");
            Require(restored == other, "Disposal did not restore the caller's CUDA context.");
            Require(result["indices"].GetValues<int>().SequenceEqual(new[] { 1, 4, 7 }), "Managed output did not survive context-safe disposal.");
            Require(session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes == 0, "Cross-context disposal leaked output.");
        }
        finally
        {
            DriverCheck(DynamicCuCtxSetCurrent(original), "restore context before fixture cleanup");
            DriverCheck(DynamicCuCtxDestroy(other), "destroy test context");
        }
        return new { status = "passed", sameDeviceDifferentContextRejected = true, validRunAfterRejection = true,
            disposeRestoresCallerContext = true, secondPhysicalDeviceTestExecuted = false, availablePhysicalDevices = CudaDevice.Count };
    }

    private static object CheckDynamicConcurrency(TensorRtEngine engine)
    {
        using var session = new TensorRtDynamicOutputSession(engine);
        using var ready = new ManualResetEventSlim();
        using var start = new ManualResetEventSlim();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var disposing = new ManualResetEventSlim();
        var input = TensorRtHostTensor.FromArray("values", new float[] { 0, 1, 0, 0, -3, 0, 0, 7 }, new TensorRtDims(new[] { 8 }));
        int callbackTimedOut = 0;
        DynamicHostFunction callback = _ =>
        {
            entered.Set();
            if (!release.Wait(TimeSpan.FromSeconds(15))) Interlocked.Exchange(ref callbackTimedOut, 1);
        };
        Task<IReadOnlyDictionary<string, TensorRtHostTensor>> worker = Task.Run(() =>
        {
            CudaDevice.SetCurrent(session.DeviceOrdinal);
            using (var initializeThread = new CudaMemory(1)) { }
            ready.Set();
            if (!start.Wait(TimeSpan.FromSeconds(15))) throw new TimeoutException("Run fixture start timed out.");
            return session.Run(new[] { input });
        });
        IntPtr blockingStream = IntPtr.Zero;
        Task? dispose = null;
        try
        {
            Require(ready.Wait(TimeSpan.FromSeconds(10)), "Worker context initialization timed out.");
            DriverCheck(DynamicCudaStreamCreate(out blockingStream), "create blocking test stream");
            DriverCheck(DynamicCudaLaunchHostFunc(blockingStream, callback, IntPtr.Zero), "queue blocking test function");
            Require(entered.Wait(TimeSpan.FromSeconds(10)), "Blocking function did not start.");
            start.Set();
            Require(SpinWait.SpinUntil(() => session.IsRunning || worker.IsCompleted, TimeSpan.FromSeconds(10)) && session.IsRunning,
                "Did not observe an active blocked Run.");
            Expect<InvalidOperationException>(() => session.Run(new[] { input }));
            dispose = Task.Run(() => { disposing.Set(); session.Dispose(); });
            Require(disposing.Wait(TimeSpan.FromSeconds(5)) && !dispose.IsCompleted, "Dispose returned while Run was blocked.");
            release.Set();
            Require(Task.WaitAll(new Task[] { worker, dispose }, TimeSpan.FromSeconds(20)), "Run/Dispose failed to complete after releasing the GPU fixture.");
            Require(callbackTimedOut == 0, "Blocking function exceeded its bounded wait.");
            Require(worker.Result["indices"].GetValues<int>().SequenceEqual(new[] { 1, 4, 7 }), "Concurrent disposal changed the completed output.");
            Require(session.IsDisposed && session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes == 0, "Concurrent disposal did not release output memory.");
        }
        finally
        {
            start.Set();
            release.Set();
            try { worker.Wait(TimeSpan.FromSeconds(20)); dispose?.Wait(TimeSpan.FromSeconds(20)); }
            finally
            {
                if (blockingStream != IntPtr.Zero) DriverCheck(DynamicCudaStreamDestroy(blockingStream), "destroy blocking test stream");
                GC.KeepAlive(callback);
            }
        }
        return new { status = "passed", actualGpuWorkBlocked = true, concurrentRunRejected = true,
            disposeWaitedForRun = true, completedOutputExact = true, postDisposeLiveBytes = 0 };
    }

    private static void DriverCheck(int status, string action)
    {
        if (status != 0) throw new InvalidOperationException($"CUDA fixture failed to {action}: {status}.");
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void DynamicHostFunction(IntPtr userData);
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int DynamicGetContext(out IntPtr context);
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int DynamicCreateContext(out IntPtr context, uint flags, int device);
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int DynamicContextAction(IntPtr context);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int DynamicCreateStream(out IntPtr stream);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int DynamicLaunchHost(IntPtr stream, DynamicHostFunction function, IntPtr state);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int DynamicDestroyStream(IntPtr stream);

    // Keep the fixture libraries and delegates alive until this smoke process exits.
    // Production code continues to load CUDA through the public Bridge package.
    private static class DynamicCudaFixture
    {
        private static readonly IntPtr driver = NativeLibrary.Load(OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1");
        private static readonly IntPtr runtime = NativeLibrary.Load(OperatingSystem.IsWindows()
            ? Path.Combine(Environment.GetEnvironmentVariable("JYPPX_CUDA_ROOT") ?? throw new InvalidOperationException("JYPPX_CUDA_ROOT is required by the Windows CUDA fixture."), "bin/cudart64_12.dll")
            : "libcudart.so.12");
        internal static readonly DynamicGetContext GetContext = Load<DynamicGetContext>(driver, "cuCtxGetCurrent");
        internal static readonly DynamicCreateContext CreateContext = Load<DynamicCreateContext>(driver, "cuCtxCreate_v2");
        internal static readonly DynamicContextAction SetContext = Load<DynamicContextAction>(driver, "cuCtxSetCurrent");
        internal static readonly DynamicContextAction DestroyContext = Load<DynamicContextAction>(driver, "cuCtxDestroy_v2");
        internal static readonly DynamicCreateStream CreateStream = Load<DynamicCreateStream>(runtime, "cudaStreamCreate");
        internal static readonly DynamicLaunchHost LaunchHost = Load<DynamicLaunchHost>(runtime, "cudaLaunchHostFunc");
        internal static readonly DynamicDestroyStream DestroyStream = Load<DynamicDestroyStream>(runtime, "cudaStreamDestroy");
        private static T Load<T>(IntPtr library, string entry) where T : Delegate =>
            Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library, entry));
    }

    private static int DynamicCuCtxGetCurrent(out IntPtr context) => DynamicCudaFixture.GetContext(out context);
    private static int DynamicCuCtxCreate(out IntPtr context, uint flags, int device) => DynamicCudaFixture.CreateContext(out context, flags, device);
    private static int DynamicCuCtxSetCurrent(IntPtr context) => DynamicCudaFixture.SetContext(context);
    private static int DynamicCuCtxDestroy(IntPtr context) => DynamicCudaFixture.DestroyContext(context);
    private static int DynamicCudaStreamCreate(out IntPtr stream) => DynamicCudaFixture.CreateStream(out stream);
    private static int DynamicCudaLaunchHostFunc(IntPtr stream, DynamicHostFunction function, IntPtr state) => DynamicCudaFixture.LaunchHost(stream, function, state);
    private static int DynamicCudaStreamDestroy(IntPtr stream) => DynamicCudaFixture.DestroyStream(stream);
}
