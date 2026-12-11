using System.Text.Json;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class Yolo26CacheFingerprintTests
{
    private static TensorRtGlobalRuntimeVersion Version(bool logger, string changed = "") => new(
        changed == "apiLine" ? TensorRtApiLine.TensorRt11 : TensorRtApiLine.TensorRt10,
        changed == "inferLibVersion" ? 101101 : 101100,
        changed == "major" ? 11 : 10,
        changed == "minor" ? 12 : 11,
        changed == "patch" ? 1 : 0,
        changed == "build" ? 34 : 33,
        changed == "onnxParserVersion" ? 101 : 100,
        logger);

    private static string Fingerprint(TensorRtGlobalRuntimeVersion version)
        => Yolo26CanonicalJson.Normalize(JsonSerializer.Serialize(Yolo26EngineBuilder.RuntimeCompatibilityFingerprint(version)), 1048576);

    [Fact]
    public void LoggerInitializationDoesNotChangeCacheCompatibility()
    {
        var cold = Version(false);
        var initialized = Version(true);
        Assert.NotEqual(cold.ToString(), initialized.ToString());
        Assert.EndsWith(":globalLogger=False", cold.ToString());
        Assert.EndsWith(":globalLogger=True", initialized.ToString());
        Assert.Equal(Fingerprint(cold), Fingerprint(initialized));
        Assert.DoesNotContain("Logger", Fingerprint(cold));
    }

    [Theory]
    [InlineData("apiLine")]
    [InlineData("inferLibVersion")]
    [InlineData("major")]
    [InlineData("minor")]
    [InlineData("patch")]
    [InlineData("build")]
    [InlineData("onnxParserVersion")]
    public void EveryStableVersionFieldStillInvalidatesCompatibility(string field)
        => Assert.NotEqual(Fingerprint(Version(false)), Fingerprint(Version(false, field)));

    [Fact]
    public void StableCompatibilityIsStructuredAndComplete()
    {
        using var json = JsonDocument.Parse(Fingerprint(Version(false)));
        var fields = json.RootElement;
        Assert.Equal(7, fields.EnumerateObject().Count());
        Assert.Equal("TensorRt10", fields.GetProperty("apiLine").GetString());
        Assert.Equal(101100, fields.GetProperty("inferLibVersion").GetInt32());
        Assert.Equal(10, fields.GetProperty("major").GetInt32());
        Assert.Equal(11, fields.GetProperty("minor").GetInt32());
        Assert.Equal(0, fields.GetProperty("patch").GetInt32());
        Assert.Equal(33, fields.GetProperty("build").GetInt32());
        Assert.Equal(100, fields.GetProperty("onnxParserVersion").GetInt32());
    }

    [Fact]
    public void NvidiaTf32OverrideSeparatesBuildAndTimingCompatibility()
    {
        string Policy(bool allowed, string? value) => Yolo26CanonicalJson.Normalize(
            JsonSerializer.Serialize(Yolo26EngineBuilder.PrecisionCompatibilityFingerprint(allowed, value)), 1048576);
        Assert.NotEqual(Policy(true, null), Policy(true, "0"));
        Assert.NotEqual(Policy(true, "0"), Policy(true, "1"));
        Assert.NotEqual(Policy(false, null), Policy(true, null));
        // An unrecognized vendor setting is retained verbatim, never reported as
        // equivalent to the default without evidence about NVIDIA's handling.
        Assert.NotEqual(Policy(true, null), Policy(true, "vendor-specific"));
    }

    [Fact]
    public void FloatTensorOutputsDoNotHideNamedTf32Tactics()
    {
        using var evidence = ReadPrecisionEvidence("""
            {"Layers":[{"Information":{"Name":"conv","LayerType":"CaskConvolution",
            "TacticName":"sm80_f32f32_tf32f32_f32","Outputs":[{"Format/Datatype":"Float"}]}}]}
            """, false, true, null);
        var fields = evidence.RootElement;
        Assert.Equal(1, fields.GetProperty("fp32OutputLayers").GetInt32());
        Assert.Equal(1, fields.GetProperty("tf32NamedTacticLayerCount").GetInt32());
        Assert.Contains("tf32", fields.GetProperty("tf32NamedTactics")[0].GetProperty("tactic").GetString());
        Assert.DoesNotContain("FP32 baseline", fields.GetProperty("fp32Layers")[0].GetProperty("reason").GetString());
        Assert.False(fields.GetProperty("runtimeAccuracyValidated").GetBoolean());
        Assert.False(fields.GetProperty("accumulatorPrecisionExposed").GetBoolean());
    }

    [Fact]
    public void MissingTacticNamesCannotProveAbsenceOfTf32Execution()
    {
        using var evidence = ReadPrecisionEvidence("""
            {"Layers":[{"Name":"matmul","LayerType":"MatrixMultiply","Outputs":[{"Format/Datatype":"Float"}]}]}
            """, false, true, "0");
        var fields = evidence.RootElement;
        Assert.Equal(0, fields.GetProperty("tf32NamedTacticLayerCount").GetInt32());
        Assert.Equal("0", fields.GetProperty("nvidiaTf32Override").GetString());
        Assert.False(fields.GetProperty("zeroNamedTf32TacticsProvesNoTf32Execution").GetBoolean());
    }

    [Fact]
    public void BfloatTensorOutputIsNotReportedAsFullFloat32()
    {
        using var evidence = ReadPrecisionEvidence("""
            {"Layers":[{"Name":"bf16","LayerType":"Convolution","Outputs":[{"Format/Datatype":"BFloat16"}]}]}
            """, false, false, null);
        Assert.Equal(0, evidence.RootElement.GetProperty("fp32OutputLayers").GetInt32());
        Assert.Equal(1, evidence.RootElement.GetProperty("integerOrOtherOutputLayers").GetInt32());
        Assert.Equal("BFloat16", evidence.RootElement.GetProperty("otherOutputLayers")[0].GetProperty("formats").GetString());
    }

    [Theory]
    [InlineData("Float", 1, 0)]
    [InlineData("Float32", 1, 0)]
    [InlineData("Row major linear Float format", 1, 0)]
    [InlineData("Half", 0, 1)]
    [InlineData("Float16", 0, 1)]
    [InlineData("BFloat16", 0, 0)]
    [InlineData("Int32", 0, 0)]
    public void InspectorTypeTokensRemainDistinct(string format, int full, int half)
    {
        string layers = JsonSerializer.Serialize(new { Layers = new[] { new Dictionary<string, object> {
            ["Name"] = "convolution", ["LayerType"] = "Convolution",
            ["Outputs"] = new[] { new Dictionary<string, string> { ["Format/Datatype"] = format } } } } });
        using var evidence = ReadPrecisionEvidence(layers, false, false, null);
        Assert.Equal(full, evidence.RootElement.GetProperty("fp32OutputLayers").GetInt32());
        Assert.Equal(half, evidence.RootElement.GetProperty("fp16ConvolutionOutputLayers").GetInt32());
    }

    [Fact]
    public void ExplicitHalfAndNamedTf32EvidenceRemainIndependent()
    {
        using var evidence = ReadPrecisionEvidence("""
            {"Layers":[
            {"Name":"half-conv","LayerType":"Convolution","Outputs":[{"Format/Datatype":"Half"}]},
            {"Name":"float-conv","LayerType":"CaskConvolution","TacticName":"SM80_TF32",
             "Outputs":[{"Format/Datatype":"Float"}]}]}
            """, true, true, null);
        Assert.Equal(1, evidence.RootElement.GetProperty("fp16ConvolutionOutputLayers").GetInt32());
        Assert.Equal(1, evidence.RootElement.GetProperty("tf32NamedTacticLayerCount").GetInt32());
    }

    [Fact]
    public void HalfRequestStillRequiresAnActualHalfConvolution()
    {
        var error = Assert.Throws<EngineArtifactCacheException>(() => ReadPrecisionEvidence("""
            {"Layers":[{"Name":"cast","LayerType":"Reformat","Outputs":[{"Format/Datatype":"Half"}]}]}
            """, true, false, null));
        Assert.Equal("OutputContractMismatch", error.Code);
    }

    [Fact]
    public void IndependentObservationDoesNotRelaxStrictAccuracyValidation()
    {
        string directory = Path.Combine(Path.GetTempPath(), "jyppx-observation-threshold-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.WriteAllBytes(Path.Combine(directory, "ids.bin"), BitConverter.GetBytes(1));
            File.WriteAllBytes(Path.Combine(directory, "scores.bin"), BitConverter.GetBytes(.6f));
            using var data = JsonDocument.Parse("""
                {"images":{"file":"classify.test.images.bin"},"class_ids":{"file":"ids.bin"},"scores":{"file":"scores.bin"}}
                """);
            var result = new Yolo26ClassificationResult(1, 1, TimeSpan.Zero, new[] { new Yolo26Classification(1, .603f) });
            object observed = global::RuntimeChecks.MeasureReference(result, data.RootElement, directory, false, out bool passed);
            using var report = JsonDocument.Parse(JsonSerializer.Serialize(observed));
            Assert.False(passed);
            Assert.False(report.RootElement.GetProperty("passed").GetBoolean());
            Assert.True(report.RootElement.GetProperty("metrics").GetProperty("maximumScoreError").GetDouble() > .001);
            Assert.NotEmpty(report.RootElement.GetProperty("failures").EnumerateArray());
            Assert.Throws<InvalidOperationException>(() => global::RuntimeChecks.Validate(result, data.RootElement, directory, false));
        }
        finally { Directory.Delete(directory, true); }
    }

    private static JsonDocument ReadPrecisionEvidence(string layers, bool half, bool tf32, string? setting)
    {
        string directory = Path.Combine(Path.GetTempPath(), "jyppx-tf32-audit-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string path = Path.Combine(directory, "layer-info.json");
            File.WriteAllText(path, layers);
            return JsonDocument.Parse(JsonSerializer.Serialize(Yolo26EngineBuilder.PrecisionEvidence(path, half, tf32, setting)));
        }
        finally { Directory.Delete(directory, true); }
    }
}
