using System;
using System.Linq;
using System.Security.Cryptography;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

internal static partial class Program
{
    private static object CheckPrecisionEditing()
    {
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var builder = new TensorRtBuilder(logger);
        using var config = builder.CreateBuilderConfig();
        config.ClearFlag(TensorRtBuilderFlag.Tf32);
        config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace, 67108864);
        config.SetOptimizationLevel(0);
        using var network = builder.CreateNetwork(stronglyTyped: true);
        using var input = network.AddInput("images", TensorRtDataType.Float, new TensorRtDims(new[] { 1, 3, 16, 16 }));
        float[] kernel = Enumerable.Range(0, 12).Select(i => i / 17f).ToArray();
        float[] bias = { -2, -1, 0, 1 };
        using var conv = network.AddConvolution(input, 4, new TensorRtDims(new[] { 1, 1 }),
            TensorRtWeights.FromSingleArray(kernel), TensorRtWeights.FromSingleArray(bias));
        float[] copied = new float[12], copiedBias = new float[4];
        conv.CopyConvolutionWeightsTo(copied);
        conv.CopyConvolutionWeightsTo(copiedBias, true);
        Require(kernel.SequenceEqual(copied) && bias.SequenceEqual(copiedBias), "Convolution coefficient copy differs.");
        ExpectThrows<ArgumentException>(() => conv.CopyConvolutionWeightsTo(new float[1]));
        ExpectThrows<ArgumentException>(() => conv.SetConvolutionWeights(TensorRtWeights.FromSingleArray(new float[1])));
        ushort[] halfKernel = kernel.Select(x => BitConverter.HalfToUInt16Bits((Half)x)).ToArray();
        ushort[] halfBias = bias.Select(x => BitConverter.HalfToUInt16Bits((Half)x)).ToArray();
        conv.SetConvolutionWeights(TensorRtWeights.FromHalfBitArray(halfKernel), TensorRtWeights.FromHalfBitArray(halfBias));
        Array.Fill(halfKernel, (ushort)0); Array.Fill(halfBias, (ushort)0);
        using var cast = network.AddCast(input, TensorRtDataType.Half);
        using var halfInput = cast.GetOutput(0);
        conv.SetInput(0, halfInput);
        ExpectThrows<Exception>(() => conv.SetInput(999, halfInput));
        using var halfOutput = conv.GetOutput(0);
        using var toFloat = network.AddCast(halfOutput, TensorRtDataType.Float);
        using var output = toFloat.GetOutput(0);
        output.Name = "result"; network.MarkOutput(output);
        using var serialized = builder.BuildSerializedNetwork(network, config);
        using var runtime = new TensorRtRuntime(logger);
        using var engine = runtime.Deserialize(serialized);
        using var session = new TensorRtDynamicOutputSession(engine);
        float[] values = Enumerable.Range(0, 768).Select(i => -1f + 2f * i / 767).ToArray();
        float[] actual = session.Run(new[] { TensorRtHostTensor.FromArray("images", values, new TensorRtDims(new[] { 1, 3, 16, 16 })) })["result"].GetValues<float>();
        double maximum = 0;
        for (int c = 0; c < 4; c++) for (int pixel = 0; pixel < 256; pixel++)
        {
            double expected = bias[c];
            for (int source = 0; source < 3; source++) expected += kernel[c*3+source] * values[source*256+pixel];
            maximum = Math.Max(maximum, Math.Abs(actual[c*256+pixel]-expected));
        }
        Require(maximum <= .005, "Managed explicit Half convolution reference failed: " + maximum);
        return new { schemaVersion = 1, status = "passed", scope = "real GPU generic typed layer editing", maximumAbsoluteError = maximum,
            copiedWeightsExact = true, replacementCopiesSurviveSourceMutation = true, invalidCountsAndInputSlotRejected = true,
            engineSha256 = Convert.ToHexString(SHA256.HashData(serialized.ToArray())).ToLowerInvariant(), canPromoteReleaseGate = false };
    }

    private static void ExpectThrows<T>(Action action) where T : Exception
    {
        bool rejected = false;
        try { action(); }
        catch (T) { rejected = true; }
        Require(rejected, "Expected rejection of type " + typeof(T).Name);
    }
}
