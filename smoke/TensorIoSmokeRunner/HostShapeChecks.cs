using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

internal static class HostShapeChecks
{
    internal static object Run()
        => new { schemaVersion = 1, status = "passed", legacyProfile = RunProfile(false), v2Profile = RunProfile(true),
            totalMixedAndHostShapeCases = 16, scope = "Generic synthetic Reshape; no official YOLO accuracy claim" };

    private static object RunProfile(bool useV2)
    {
        byte[] onnx = CreateOnnx();
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var runtime = new TensorRtRuntime(logger);
        using var builder = new TensorRtBuilder(logger);
        using var config = builder.CreateBuilderConfig();
        config.SetFlag(TensorRtBuilderFlag.Tf32, false);
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 64UL * 1024 * 1024);
        using var network = builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch);
        using var parser = new TensorRtOnnxParser(logger, network);
        Check(parser.Parse(onnx, "host-shape-reshape.onnx"), parser.GetErrorSummary());
        using var profile = builder.CreateOptimizationProfile();
        if (useV2)
        {
            Check(profile.SetShapeValuesV2("target_size", TensorRtOptimizationProfileSelector.Min, new long[] { 1, 2 }), "V2 min profile rejected.");
            Check(profile.SetShapeValuesV2("target_size", TensorRtOptimizationProfileSelector.Opt, new long[] { 2, 3 }), "V2 opt profile rejected.");
            Check(profile.SetShapeValuesV2("target_size", TensorRtOptimizationProfileSelector.Max, new long[] { 3, 6 }), "V2 max profile rejected.");
        }
        else profile.SetShapeValues("target_size", new[] { 1, 2 }, new[] { 2, 3 }, new[] { 3, 6 });
        config.AddOptimizationProfile(profile);
        using var serialized = builder.BuildSerializedNetwork(network, config);
        using var engine = runtime.Deserialize(serialized);
        TensorRtEngineTensorBinding shapeBinding = engine.GetBindingReport(0).Tensors.Single(x => x.Name == "target_size");
        Check(shapeBinding.Location == TensorRtTensorLocation.Host && shapeBinding.IsShapeInferenceIO, "Parser did not produce a Host shape input.");
        float[] values = { 2, -3, 7, 9, 0, 1 };
        var data = TensorRtHostTensor.FromArray("values", values, new TensorRtDims(new[] { 6 }));
        using var device = new CudaMemory(24);
        using var wrongShapeDevice = new CudaMemory(8);
        using var stream = new CudaStream();
        device.CopyFrom(values, values.Length);
        var borrowed = TensorRtDeviceTensor.FromMemory<float>("values", device, data.Shape);
        var cases = new List<object>();
        var session = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxInputBytes: 32));
        float[]? retained = null;
        try
        {
            foreach (int[] shape in new[] { new[] { 1, 6 }, new[] { 2, 3 }, new[] { 3, 2 }, new[] { 1, 6 } })
            {
                var shapeInput = Shape(shape);
                foreach (bool mixed in new[] { false, true })
                {
                    TensorRtHostTensor output = (mixed
                        ? session.RunMixed(new[] { shapeInput }, new[] { borrowed }, stream)
                        : session.Run(new[] { shapeInput, data }, stream))["reshaped"];
                    Check(output.Shape.Values.SequenceEqual(shape) && output.GetValues<float>().SequenceEqual(values), "Host shape output differs.");
                    retained ??= output.GetValues<float>();
                    cases.Add(new { input = mixed ? "Host-shape-Device-data" : "Host-shape-Host-data", shape, exact = true });
                }
            }
            long callbacks = checked((long)session.GetOutputCallbackCounts()["reshaped"].Asynchronous);
            foreach (int[] bad in new[] { new[] { 0, 6 }, new[] { 4, 2 }, new[] { 2, 7 }, new[] { 2, 1 } })
                Reject<ArgumentOutOfRangeException>(() => session.RunMixed(new[] { Shape(bad) }, new[] { borrowed }, stream));
            Reject<NotSupportedException>(() => session.RunDevice(new[] { borrowed,
                TensorRtDeviceTensor.FromMemory<int>("target_size", wrongShapeDevice, new TensorRtDims(new[] { 2 })) }, stream));
            Check((long)session.GetOutputCallbackCounts()["reshaped"].Asynchronous == callbacks, "Rejected input reached enqueue.");
            Check(session.RunMixed(new[] { Shape(new[] { 2, 3 }) }, new[] { borrowed }, stream)["reshaped"].GetValues<float>().SequenceEqual(values), "Session did not recover after preflight rejection.");
            using var limited = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxInputBytes: 31));
            Reject<ArgumentOutOfRangeException>(() => limited.RunMixed(new[] { Shape(new[] { 2, 3 }) }, new[] { borrowed }, stream));
            limited.Dispose();
            Check(limited.GetOutputAllocationSnapshots()["reshaped"].AllocationCount == 0, "Budget rejection allocated an output.");
            session.Dispose();
            Check(session.GetOutputAllocationSnapshots()["reshaped"].LiveAllocationBytes == 0, "Output remained live after Dispose.");
            Check(retained!.SequenceEqual(values), "Retained result changed after Dispose.");
            float[] callerReadback = new float[6]; device.CopyTo(callerReadback, 6);
            Check(callerReadback.SequenceEqual(values), "Session released or changed caller memory.");
            return new { schemaVersion = 1, status = "passed", onnxSha256 = Convert.ToHexString(SHA256.HashData(onnx)).ToLowerInvariant(),
                hostShapeLocation = shapeBinding.Location.ToString(), shapeInferenceInput = true, cases,
                profileValueRejections = 4, wrongInputLocationRejected = true, exactCombinedInputBudget = 32,
                smallerBudgetRejectedBeforeAllocation = true, preflightRejectionRecovery = true,
                retainedOutputIndependent = true, callerMemoryPreserved = true, outputLiveBytesAfterDispose = 0,
                scope = "Generic synthetic Reshape with real Parser/Builder/reload/GPU; not an official YOLO model or accuracy proof" };
        }
        finally { session.Dispose(); }
    }

    internal static TensorRtHostTensor Shape(int[] values) => TensorRtHostTensor.FromArray("target_size", values, new TensorRtDims(new[] { 2 }));

    internal static byte[] CreateOnnx()
    {
        byte[] node = Message(Text(1, "values"), Text(1, "target_size"), Text(2, "reshaped"), Text(3, "reshape-with-host-shape"), Text(4, "Reshape"));
        byte[] graph = Message(Field(1, node), Text(2, "generic-host-shape"),
            Value(11, "values", 1, Number(1, 6)), Value(11, "target_size", 6, Number(1, 2)),
            Value(12, "reshaped", 1, Text(2, "rows"), Text(2, "columns")));
        return Message(Number(1, 10), Text(2, "TensorRtSharp-host-shape-regression"), Field(7, graph), Field(8, Number(2, 20)));
    }

    private static byte[] Value(int field, string name, ulong type, params byte[][] dims) =>
        Field(field, Message(Text(1, name), Field(2, Field(1, Message(Number(1, type), Field(2, Message(dims.Select(x => Field(1, x)).ToArray())))))));
    private static byte[] Message(params byte[][] fields) => fields.SelectMany(x => x).ToArray();
    private static byte[] Text(int field, string value) => Field(field, Encoding.UTF8.GetBytes(value));
    private static byte[] Field(int field, byte[] value) => Message(Varint((ulong)(field * 8 + 2)), Varint((ulong)value.Length), value);
    private static byte[] Number(int field, ulong value) => Message(Varint((ulong)(field * 8)), Varint(value));
    private static byte[] Varint(ulong value)
    {
        var bytes = new List<byte>();
        while (value >= 128) { bytes.Add((byte)((value & 127) | 128)); value >>= 7; }
        bytes.Add((byte)value); return bytes.ToArray();
    }
    private static void Check(bool value, string message) { if (!value) throw new InvalidOperationException(message); }
    private static void Reject<T>(Action action) where T : Exception
    {
        try { action(); } catch (T) { return; }
        throw new InvalidOperationException("Expected " + typeof(T).Name);
    }
}
