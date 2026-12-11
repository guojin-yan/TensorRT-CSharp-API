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
    private static object CheckMixedNumeric(TensorRtEngine engine)
    {
        using var session = new TensorRtDynamicOutputSession(engine);
        using var memory = new CudaMemory(128);
        using var pinned = new CudaPinnedMemory(128);
        using var stream = new CudaStream();
        var runs = new List<object>();
        foreach (int length in new[] { 1, 2, 8, 1 })
            foreach (bool deviceIsRight in new[] { true, false })
            {
                float[] left = Enumerable.Range(0, length * 4).Select(i => (float)(3 * i - 17)).ToArray();
                float[] right = Enumerable.Range(0, length * 4).Select(i => (float)(5 - 2 * i)).ToArray();
                var shape = new TensorRtDims(new[] { length, 4 });
                var host = TensorRtHostTensor.FromArray(deviceIsRight ? "left" : "right", deviceIsRight ? left : right, shape);
                var device = TensorRtDeviceTensor.FromMemory<float>(deviceIsRight ? "right" : "left", memory, shape);
                pinned.CopyFrom(deviceIsRight ? right : left);
                memory.CopyFromAsync(pinned, length * 4 * sizeof(float), stream);
                var result = session.RunMixed(new[] { host }, new[] { device }, stream);
                Require(result["sum"].Shape.Values.SequenceEqual(shape.Values) && result["difference"].Shape.Values.SequenceEqual(shape.Values), "Mixed actual shapes differ.");
                Require(result["sum"].GetValues<float>().SequenceEqual(left.Zip(right, (a, b) => a + b)), "Mixed sum differs.");
                Require(result["difference"].GetValues<float>().SequenceEqual(left.Zip(right, (a, b) => a - b)), "Mixed subtraction swapped input names or read stale device data.");
                runs.Add(new { length, host = host.Name, device = device.Name, exact = true, queuedProducerNotManuallySynchronized = true });
            }

        var smallShape = new TensorRtDims(new[] { 1, 4 });
        var hostLeft = TensorRtHostTensor.FromArray("left", new[] { 1f, 2, 3, 4 }, smallShape);
        var hostRight = TensorRtHostTensor.FromArray("right", new[] { 4f, 3, 2, 1 }, smallShape);
        var deviceRight = TensorRtDeviceTensor.FromMemory<float>("right", memory, smallShape);
        memory.CopyFrom(hostRight.GetValues<float>(), 4);
        Expect<ArgumentNullException>(() => session.RunMixed(null!, new[] { deviceRight }));
        Expect<ArgumentNullException>(() => session.RunMixed(new[] { hostLeft }, null!));
        Expect<ArgumentException>(() => session.RunMixed(new[] { hostRight }, new[] { deviceRight }));
        Expect<ArgumentException>(() => session.RunMixed(new[] { hostLeft }, Array.Empty<TensorRtDeviceTensor>()));
        Expect<ArgumentException>(() => session.RunMixed(new[] { hostLeft }, new[] { TensorRtDeviceTensor.FromMemory<float>("unknown", memory, smallShape) }));
        Expect<NotSupportedException>(() => session.RunMixed(new[] { hostLeft }, new[] { TensorRtDeviceTensor.FromMemory<int>("right", memory, smallShape) }));
        Expect<NotSupportedException>(() => session.RunMixed(new[] { TensorRtHostTensor.FromArray("left", new[] { 1, 2, 3, 4 }, smallShape) }, new[] { deviceRight }));
        using (var large = new CudaMemory(144))
            Expect<ArgumentOutOfRangeException>(() => session.RunMixed(new[] { hostLeft },
                new[] { TensorRtDeviceTensor.FromMemory<float>("right", large, new TensorRtDims(new[] { 9, 4 })) }));
        using (var disposed = new CudaMemory(16))
        {
            var input = TensorRtDeviceTensor.FromMemory<float>("right", disposed, smallShape);
            disposed.Dispose();
            Expect<ObjectDisposedException>(() => session.RunMixed(new[] { hostLeft }, new[] { input }, stream));
        }
        using (var disposed = new CudaStream())
        {
            disposed.Dispose();
            Expect<ArgumentException>(() => session.RunMixed(new[] { hostLeft }, new[] { deviceRight }, disposed));
        }
        using (var bounded = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxInputBytes: 32)))
        {
            Require(bounded.RunMixed(new[] { hostLeft }, new[] { deviceRight }, stream)["sum"].GetValues<float>().All(x => x == 5), "Exact combined input boundary failed.");
            ulong callbacks = bounded.GetOutputCallbackCounts().Values.Aggregate(0UL, (count, item) => count + item.Asynchronous + item.Synchronous);
            var wider = new TensorRtDims(new[] { 2, 4 });
            ExpectFailureMessage(() => bounded.RunMixed(new[] { TensorRtHostTensor.FromArray("left", new float[8], wider) },
                new[] { TensorRtDeviceTensor.FromMemory<float>("right", memory, wider) }, stream), "requiredBytes=64, MaxInputBytes=32");
            Require(callbacks == bounded.GetOutputCallbackCounts().Values.Aggregate(0UL, (count, item) => count + item.Asynchronous + item.Synchronous), "Mixed budget rejection reached enqueue.");
            Require(bounded.RunMixed(new[] { hostLeft }, new[] { deviceRight })["sum"].GetValues<float>().All(x => x == 5), "Mixed budget rejection faulted the next valid run.");
        }
        Require(session.RunMixed(new[] { hostLeft, hostRight }, Array.Empty<TensorRtDeviceTensor>())["sum"].GetValues<float>().All(x => x == 5), "Empty Device list failed.");
        using (var leftMemory = new CudaMemory(16))
        {
            leftMemory.CopyFrom(hostLeft.GetValues<float>(), 4);
            Require(session.RunMixed(Array.Empty<TensorRtHostTensor>(), new[] { deviceRight,
                TensorRtDeviceTensor.FromMemory<float>("left", leftMemory, smallShape) }, stream)["sum"].GetValues<float>().All(x => x == 5), "Empty Host list failed.");
        }
        object affinity = CheckMixedContext(session, hostLeft, deviceRight);
        Require(session.RunMixed(new[] { hostLeft }, new[] { deviceRight }, stream)["sum"].GetValues<float>().All(x => x == 5), "Mixed negative tests faulted the session.");
        session.Dispose();
        Require(session.GetOutputAllocationSnapshots().Values.All(x => x.LiveAllocationCount == 0 && x.LiveAllocationBytes == 0), "Mixed outputs leaked.");
        memory.CopyFrom(hostRight.GetValues<float>(), 4);
        stream.Synchronize();
        return new { status = "passed", runs, negativeCases = 10, combinedBudgetBoundaryBytes = 32, budgetRejectionBeforeEnqueue = true,
            recoveryAfterRejection = true, emptyListsEquivalent = true, callerResourcesPreserved = true, postDisposeLiveBytes = 0,
            affinity, lifetime = CheckMixedLifetime(engine) };
    }

    private static object CheckMixedContext(TensorRtDynamicOutputSession session, TensorRtHostTensor host, TensorRtDeviceTensor device)
    {
        DriverCheck(DynamicCuCtxGetCurrent(out IntPtr original), "get mixed caller context");
        DriverCheck(DynamicCuCtxCreate(out IntPtr other, 0, session.DeviceOrdinal), "create mixed foreign context");
        CudaMemory? foreignMemory = null;
        CudaStream? foreignStream = null;
        try
        {
            foreignMemory = new CudaMemory(16);
            foreignStream = new CudaStream();
            ExpectFailureMessage(() => session.RunMixed(new[] { host }, new[] { device }), "device/context mismatch");
            DriverCheck(DynamicCuCtxSetCurrent(original), "restore mixed session context");
            ExpectFailureMessage(() => session.RunMixed(new[] { host }, new[] { TensorRtDeviceTensor.FromMemory<float>("right", foreignMemory, device.Shape) }), "device/context mismatch");
            ExpectFailureMessage(() => session.RunMixed(new[] { host }, new[] { device }, foreignStream), "device/context mismatch");
        }
        finally
        {
            DriverCheck(DynamicCuCtxSetCurrent(other), "select mixed foreign cleanup context");
            foreignMemory?.Dispose(); foreignStream?.Dispose();
            DriverCheck(DynamicCuCtxSetCurrent(original), "restore mixed cleanup context");
            DriverCheck(DynamicCuCtxDestroy(other), "destroy mixed foreign context");
        }
        return new { status = "passed", sessionMemoryStreamMismatchBeforeUpload = true,
            secondPhysicalDeviceTestExecuted = false, availablePhysicalDevices = CudaDevice.Count };
    }

    private static object CheckMixedLifetime(TensorRtEngine engine)
    {
        using var session = new TensorRtDynamicOutputSession(engine);
        using var memory = new CudaMemory(16);
        using var stream = new CudaStream();
        memory.CopyFrom(new[] { 4f, 3, 2, 1 }, 4);
        var host = TensorRtHostTensor.FromArray("left", new[] { 1f, 2, 3, 4 }, new TensorRtDims(new[] { 1, 4 }));
        var device = TensorRtDeviceTensor.FromMemory<float>("right", memory, host.Shape);
        using var ready = new ManualResetEventSlim();
        using var start = new ManualResetEventSlim();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var disposing = new ManualResetEventSlim();
        int timedOut = 0;
        DynamicHostFunction blocker = _ => { entered.Set(); if (!release.Wait(TimeSpan.FromSeconds(15))) Interlocked.Exchange(ref timedOut, 1); };
        var worker = Task.Run(() => {
            CudaDevice.SetCurrent(session.DeviceOrdinal);
            using (var initialize = new CudaMemory(1)) { }
            ready.Set();
            if (!start.Wait(TimeSpan.FromSeconds(15))) throw new TimeoutException("Mixed fixture start timed out.");
            return session.RunMixed(new[] { host }, new[] { device }, stream);
        });
        Task? dispose = null;
        try
        {
            Require(ready.Wait(TimeSpan.FromSeconds(10)), "Mixed worker initialization timed out.");
            DriverCheck(DynamicCudaLaunchHostFunc(IntPtr.Zero, blocker, IntPtr.Zero), "block mixed producer dependency");
            Require(entered.Wait(TimeSpan.FromSeconds(10)), "Mixed blocker did not start.");
            start.Set();
            Require(SpinWait.SpinUntil(() => session.IsRunning || worker.IsCompleted, TimeSpan.FromSeconds(10)) && session.IsRunning, "Mixed execution was not observed active.");
            Expect<InvalidOperationException>(() => session.RunMixed(new[] { host }, new[] { device }, stream));
            memory.Dispose(); stream.Dispose();
            Require(!worker.IsCompleted, "Mixed execution completed before releasing actual GPU work.");
            dispose = Task.Run(() => { disposing.Set(); session.Dispose(); });
            Require(disposing.Wait(TimeSpan.FromSeconds(5)) && !dispose.IsCompleted, "Mixed Dispose returned while work was blocked.");
            release.Set();
            Require(Task.WaitAll(new Task[] { worker, dispose }, TimeSpan.FromSeconds(20)), "Mixed Run/Dispose did not finish.");
            Require(timedOut == 0 && worker.Result["sum"].GetValues<float>().All(x => x == 5) &&
                worker.Result["difference"].GetValues<float>().SequenceEqual(new[] { -3f, -1, 1, 3 }), "Mixed leased inputs changed results.");
            Require(session.GetOutputAllocationSnapshots().Values.All(x => x.LiveAllocationBytes == 0), "Mixed concurrent Dispose leaked output.");
        }
        finally
        {
            start.Set(); release.Set(); worker.Wait(TimeSpan.FromSeconds(20)); dispose?.Wait(TimeSpan.FromSeconds(20)); GC.KeepAlive(blocker);
        }
        return new { status = "passed", actualGpuWorkBlocked = true, wrappersDisposedDuringRun = true, concurrentRunRejected = true,
            concurrentDisposeWaited = true, independentResultsExactAfterDispose = true, liveOutputBytes = 0 };
    }
}
