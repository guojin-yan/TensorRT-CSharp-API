using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;

internal static partial class Program
{
    private static object CheckBorrowedInputs(TensorRtEngine engine)
    {
        using var session = new TensorRtDynamicOutputSession(engine);
        using var stream = new CudaStream();
        using var device = new CudaMemory(4096);
        using var pinned = new CudaPinnedMemory(4096);
        var runs = new List<object>();
        foreach (int length in new[] { 8, 32, 1024, 8 })
        {
            float[] values = Enumerable.Range(0, length).Select(i => i % 3 == 1 ? i + 1f : 0f).ToArray();
            var shape = new TensorRtDims(new[] { length });
            var host = TensorRtHostTensor.FromArray("values", values, shape);
            var expected = session.Run(new[] { host }, stream)["indices"].GetValues<int>();
            pinned.CopyFrom(values);
            device.CopyFromAsync(pinned, length * sizeof(float), stream);
            int[] actual = session.RunDevice(new[] { TensorRtDeviceTensor.FromMemory<float>("values", device, shape) }, stream)["indices"].GetValues<int>();
            Require(actual.SequenceEqual(expected), "Queued caller-device inputs differ from host inference.");
            Require(session.Run(new[] { host })["indices"].GetValues<int>().SequenceEqual(actual), "Host run reused a stale borrowed device binding.");
            runs.Add(new { length, exact = true, producerStreamNotManuallySynchronized = true });
        }
        var smallShape = new TensorRtDims(new[] { 8 });
        var input = TensorRtDeviceTensor.FromMemory<float>("values", device, smallShape);
        Expect<ArgumentException>(() => session.RunDevice(Array.Empty<TensorRtDeviceTensor>()));
        Expect<ArgumentException>(() => session.RunDevice(new[] { input, input }));
        Expect<NotSupportedException>(() => session.RunDevice(new[] { TensorRtDeviceTensor.FromMemory<int>("values", device, smallShape) }));
        using (var shortMemory = new CudaMemory(4))
            Expect<ArgumentOutOfRangeException>(() => TensorRtDeviceTensor.FromMemory<float>("values", shortMemory, smallShape));
        using (var disposedMemory = new CudaMemory(32))
        {
            var disposedInput = TensorRtDeviceTensor.FromMemory<float>("values", disposedMemory, smallShape);
            disposedMemory.Dispose();
            Expect<ObjectDisposedException>(() => session.RunDevice(new[] { disposedInput }));
        }
        using (var disposedStream = new CudaStream())
        {
            disposedStream.Dispose();
            Expect<ArgumentException>(() => session.RunDevice(new[] { input }, disposedStream));
        }
        stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal);
        try { ExpectFailureMessage(() => session.RunDevice(new[] { input }, stream), "capturing"); }
        finally { using var captured = stream.EndCapture(); }
        using (var managed = new CudaManagedMemory(32))
            ExpectFailureMessage(() => session.RunDevice(new[] { TensorRtDeviceTensor.FromMemory<float>("values", managed, smallShape) }), "non-managed");
        object foreignContexts = CheckForeignInputResources(session, input);
        session.Dispose();
        device.CopyFrom(new float[8], 8);
        stream.Synchronize();
        return new { status = "passed", runs, missingAndDuplicateRejected = true, dtypeAndCapacityRejected = true,
            disposedInputsAndStreamsRejected = true, capturingStreamRejected = true, unifiedMemoryRejected = true,
            foreignContexts, callerMemoryAndStreamRemainUsable = true };
    }

    private static object CheckForeignInputResources(TensorRtDynamicOutputSession session, TensorRtDeviceTensor good)
    {
        DriverCheck(DynamicCuCtxGetCurrent(out IntPtr original), "get session context");
        DriverCheck(DynamicCuCtxCreate(out IntPtr foreignContext, 0, session.DeviceOrdinal), "create caller test context");
        CudaMemory? foreignMemory = null;
        CudaStream? foreignStream = null;
        try
        {
            foreignMemory = new CudaMemory(32);
            foreignStream = new CudaStream();
            var foreign = TensorRtDeviceTensor.FromMemory<float>("values", foreignMemory, good.Shape);
            DriverCheck(DynamicCuCtxSetCurrent(original), "restore session context");
            ExpectFailureMessage(() => session.RunDevice(new[] { foreign }), "device/context mismatch");
            ExpectFailureMessage(() => session.RunDevice(new[] { good }, foreignStream), "device/context mismatch");
            // Rejections precede enqueue and must leave the session usable.
            session.RunDevice(new[] { good });
            return new { status = "passed", sameDeviceForeignMemoryRejected = true, sameDeviceForeignStreamRejected = true,
                sessionUsableAfterRejection = true, secondPhysicalDeviceTestExecuted = false, availablePhysicalDevices = CudaDevice.Count };
        }
        finally
        {
            DriverCheck(DynamicCuCtxSetCurrent(foreignContext), "restore foreign context for cleanup");
            foreignMemory?.Dispose();
            foreignStream?.Dispose();
            DriverCheck(DynamicCuCtxSetCurrent(original), "restore caller context after cleanup");
            DriverCheck(DynamicCuCtxDestroy(foreignContext), "destroy foreign resource context");
        }
    }

    private static object CheckBorrowedLifetime(TensorRtEngine engine)
    {
        using var session = new TensorRtDynamicOutputSession(engine);
        using var stream = new CudaStream();
        using var memory = new CudaMemory(32);
        memory.CopyFrom(new float[] { 0, 1, 0, 0, -3, 0, 0, 7 }, 8);
        var input = TensorRtDeviceTensor.FromMemory<float>("values", memory, new TensorRtDims(new[] { 8 }));
        using var ready = new ManualResetEventSlim();
        using var start = new ManualResetEventSlim();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        int timedOut = 0;
        DynamicHostFunction blocker = _ => { entered.Set(); if (!release.Wait(TimeSpan.FromSeconds(15))) Interlocked.Exchange(ref timedOut, 1); };
        Task<IReadOnlyDictionary<string, TensorRtHostTensor>> worker = Task.Run(() =>
        {
            CudaDevice.SetCurrent(session.DeviceOrdinal);
            using (var initialize = new CudaMemory(1)) { }
            ready.Set();
            if (!start.Wait(TimeSpan.FromSeconds(15))) throw new TimeoutException("Device fixture start timed out.");
            return session.RunDevice(new[] { input }, stream);
        });
        try
        {
            Require(ready.Wait(TimeSpan.FromSeconds(10)), "Device worker initialization timed out.");
            // Legacy default-stream blocking orders every normal (blocking) caller stream.
            DriverCheck(DynamicCudaLaunchHostFunc(IntPtr.Zero, blocker, IntPtr.Zero), "block default test stream");
            Require(entered.Wait(TimeSpan.FromSeconds(10)), "Default-stream blocker did not start.");
            start.Set();
            Require(SpinWait.SpinUntil(() => session.IsRunning || worker.IsCompleted, TimeSpan.FromSeconds(10)) && session.IsRunning,
                "Could not observe active device Run.");
            memory.Dispose();
            stream.Dispose();
            Require(!worker.IsCompleted, "Borrowed-resource fixture did not block actual execution.");
            release.Set();
            Require(worker.Wait(TimeSpan.FromSeconds(20)), "Leased caller-resource run did not finish.");
            Require(timedOut == 0 && worker.Result["indices"].GetValues<int>().SequenceEqual(new[] { 1, 4, 7 }), "Disposing borrowed wrappers corrupted GPU inference.");
            session.Dispose();
            Require(session.GetOutputAllocationSnapshots()["indices"].LiveAllocationBytes == 0, "Borrowed-lifetime run leaked output.");
        }
        finally
        {
            start.Set();
            release.Set();
            worker.Wait(TimeSpan.FromSeconds(20));
            GC.KeepAlive(blocker);
        }
        return new { status = "passed", disposedCallerMemoryAndStreamWhileRunActive = true, actualGpuWorkBlocked = true,
            independentResultExact = true, postDisposeLiveOutputBytes = 0 };
    }
}
