using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using JYPPX.CudaSharp;

internal static partial class Program
{
    private const int Warmup = 32;
    private const int Iterations = 256;

    private static void Main(string[] args)
    {
        bool baseline = Array.IndexOf(args, "--baseline") >= 0;
        int reportIndex = Array.IndexOf(args, "--report");
        if (reportIndex < 0 || reportIndex + 1 >= args.Length)
        {
            throw new ArgumentException("Pass --report <absolute JSON path>; --baseline records the original allocations.");
        }

        if (Array.IndexOf(args, "--diagnostic-probe") >= 0)
        {
            WriteReport(args[reportIndex + 1], CheckDeploymentDiagnostics());
            return;
        }
        if (Array.IndexOf(args, "--mixed") >= 0)
        {
            WriteReport(args[reportIndex + 1], CheckDynamicNamedNumeric());
            return;
        }
        if (Array.IndexOf(args, "--host-shapes") >= 0)
        {
            WriteReport(args[reportIndex + 1], HostShapeChecks.Run());
            return;
        }
        if (Array.IndexOf(args, "--dynamic") >= 0)
        {
            WriteReport(args[reportIndex + 1], CheckDynamicOutputs());
            return;
        }
        if (Array.IndexOf(args, "--precision-editing") >= 0)
        {
            WriteReport(args[reportIndex + 1], CheckPrecisionEditing());
            return;
        }
        if (Array.IndexOf(args, "--allocator-preflight") >= 0)
        {
            WriteReport(args[reportIndex + 1], CheckAllocatorPreflight());
            return;
        }

        List<string> checks = CheckPinnedBoundaries();
        List<object> measurements = new List<object>();
        foreach (int count in new[] { 1, 256, 16384, 262144 })
        {
            float[] source = Enumerable.Range(0, count).Select(i => (i % 251) - 125.5f).ToArray();
            float[] destination = new float[count];
            using CudaPinnedMemory memory = new CudaPinnedMemory(checked(count * sizeof(float)));
            for (int i = 0; i < Warmup; i++)
            {
                memory.CopyFrom(source);
                memory.CopyTo(destination);
            }

            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < Iterations; i++)
            {
                memory.CopyFrom(source);
                memory.CopyTo(destination);
            }
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            Require(source.SequenceEqual(destination), "Float32 pinned round trip differs.");
            if (!baseline)
            {
                Require(allocated == 0, $"Pinned copy allocated {allocated} managed bytes for {count} elements.");
            }

            measurements.Add(new { elementCount = count, payloadBytes = count * sizeof(float), iterations = Iterations,
                allocatedBytes = allocated, bytesPerRoundTrip = (double)allocated / Iterations, exact = true });
        }

        object? numeric = Array.IndexOf(args, "--numeric") >= 0 ? CheckNumericBindings(Array.IndexOf(args, "--expect-missing-dynamic-abi") >= 0) : null;
        object report = new
        {
            schemaVersion = 1,
            stage = baseline ? "pinned-float32-before" : "pinned-float32-after",
            status = "passed",
            recordedAtUtc = DateTimeOffset.UtcNow,
            runtime = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
            os = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
            warmup = Warmup,
            checks,
            measurements,
            numeric
        };
        WriteReport(args[reportIndex + 1], report);
    }

    private static void WriteReport(string path, object report)
    {
        string json = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
        string reportPath = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(reportPath)!);
        File.WriteAllText(reportPath, json);
        Console.WriteLine(json);
    }

    private static List<string> CheckPinnedBoundaries()
    {
        List<string> checks = new List<string>();
        Expect<ArgumentOutOfRangeException>(() => new CudaPinnedMemory(0));
        Expect<ArgumentOutOfRangeException>(() => new CudaPinnedMemory(-1));
        using CudaPinnedMemory memory = new CudaPinnedMemory(19);
        byte[] sentinel = Enumerable.Repeat((byte)0xA5, 19).ToArray();
        memory.CopyFrom(sentinel);
        float[] values = new[] { 0f, -0f, float.PositiveInfinity, BitConverter.Int32BitsToSingle(unchecked((int)0xFFC12345)) };
        float[] actual = new float[4];
        memory.CopyFrom(values);
        memory.CopyTo(actual);
        Require(values.Select(BitConverter.SingleToInt32Bits).SequenceEqual(actual.Select(BitConverter.SingleToInt32Bits)),
            "Float32 bits (including NaN and signed zero) changed.");
        Require(memory.ToArray(19).Skip(16).All(b => b == 0xA5), "Float copy overwrote the allocation tail.");
        memory.CopyFrom(Array.Empty<float>());
        memory.CopyTo(Array.Empty<float>());
        Require(memory.ToSingleArray(0).Length == 0, "Empty materialization failed.");
        Expect<ArgumentNullException>(() => memory.CopyFrom((float[])null!));
        Expect<ArgumentNullException>(() => memory.CopyTo((float[])null!));
        Expect<ArgumentOutOfRangeException>(() => memory.CopyFrom(new float[5]));
        float[] tooLarge = Enumerable.Repeat(91f, 5).ToArray();
        Expect<ArgumentOutOfRangeException>(() => memory.CopyTo(tooLarge));
        Require(tooLarge.All(f => f == 91f), "Rejected read mutated its destination.");
        Expect<ArgumentOutOfRangeException>(() => memory.ToSingleArray(-1));
        Expect<ArgumentOutOfRangeException>(() => memory.ToSingleArray(5));
        Expect<OverflowException>(() => memory.ToSingleArray(int.MaxValue));
        Require(memory.ToSingleArray(4).Select(BitConverter.SingleToInt32Bits).SequenceEqual(values.Select(BitConverter.SingleToInt32Bits)),
            "Materialization differs or rejected write changed memory.");
        memory.Dispose();
        memory.Dispose();
        Expect<ObjectDisposedException>(() => memory.CopyFrom(new float[1]));
        Expect<ObjectDisposedException>(() => memory.CopyTo(new float[1]));
        checks.AddRange(new[] { "invalid-allocation", "exact-float32-bits", "non-aligned-capacity-tail", "empty-arrays",
            "null-arrays", "capacity-rejection-without-mutation", "negative-count", "checked-overflow", "materialization", "dispose-and-double-dispose" });
        return checks;
    }

    private static void Expect<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
