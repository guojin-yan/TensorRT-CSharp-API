using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class Yolo26OnnxInspectorTests : IDisposable
{
    private readonly string temporary = Path.Combine(Path.GetTempPath(), "TensorRtSharp401-inspector-" + Guid.NewGuid().ToString("N"));

    public Yolo26OnnxInspectorTests() => Directory.CreateDirectory(temporary);

    [Theory]
    [InlineData("{\"z\":-0.0,\"b\":[1.00,1e3,1.2300e-2],\"a\":\"中文/\\n\"}", "{\"a\":\"中文/\\n\",\"b\":[1,1000,0.0123],\"z\":0}")]
    [InlineData("{\"\\ue000\":1,\"\\ud800\\udc00\":2}", "{\"𐀀\":2,\"\":1}")]
    [InlineData("[1e-3,1000e-3,-0e4,0.00100,1.000e3]", "[0.001,1,0,0.001,1000]")]
    public void CanonicalBytesMatchPythonVectors(string source, string expected)
        => Assert.Equal(expected, Yolo26CanonicalJson.Normalize(source, 1048576));

    [Theory]
    [InlineData("{\"a\":1,\"a\":2}")]
    [InlineData("{\"a\":{\"b\":1,\"b\":2}}")]
    [InlineData("NaN")]
    [InlineData("1e1025")]
    [InlineData("\"\\ud800\"")]
    public void CanonicalizationRejectsAmbiguousOrUnboundedJson(string source)
        => Assert.ThrowsAny<Exception>(() => Yolo26CanonicalJson.Normalize(source, 1048576));

    [Fact]
    public void InspectionReadsCompleteContractWithoutNativeDependencies()
    {
        Yolo26OnnxInspectionResult result = Inspect(Model());
        Assert.True(result.IsCompatible, string.Join(";", result.Diagnostics.Select(x => x.Message)));
        Assert.Equal("detect", result.Contract!.Task);
        Assert.Equal(4, result.Contract.Outputs.Count);
        Assert.Equal(100, result.Contract.Outputs[1].Dimensions[1] is string value ? int.Parse(value, CultureInfo.InvariantCulture) : 0);
        Assert.Equal(64, result.OnnxSha256.Length);
        Assert.Contains("ai.onnx::Identity", result.Operators);
    }

    [Fact]
    public void ContractHashesIncludePreservedUnknownFields()
    {
        JsonObject contract = Contract();
        contract["extension"] = new JsonObject { ["z"] = 1, ["a"] = "retained" };
        var result = Inspect(Model(contract));
        Assert.True(result.IsCompatible);
        Assert.Contains("\"extension\":{\"a\":\"retained\",\"z\":1}", result.Contract!.CanonicalJson);
    }

    [Theory]
    [InlineData("score_threshold", "FLOAT", 1, true)]
    [InlineData("requested_max_detections", "INT32", 1, true)]
    [InlineData("target_size", "INT32", 2, true)]
    [InlineData("top_k", "INT32", 1, false)]
    [InlineData("mask_threshold", "FLOAT", 1, false)]
    [InlineData("score_threshold", "INT32", 1, false)]
    [InlineData("target_size", "INT32", 1, false)]
    public void DetectionControlInputsMustMatchTaskTypeAndShape(string name, string dtype, int count, bool compatible)
    {
        JsonObject contract = Contract();
        contract["inputs"]!.AsArray().Add(new JsonObject {
            ["name"] = name, ["dtype"] = dtype, ["shape"] = new JsonArray(count),
            ["maximumElements"] = count, ["maximumBytes"] = count * 4 });
        if (name == "target_size") contract["profile"]!["target_size"] = new JsonObject {
            ["min"] = new JsonArray(32, 32), ["opt"] = new JsonArray(640, 640), ["max"] = new JsonArray(1280, 1280) };
        var result = Inspect(Model(contract), new Yolo26OnnxInspectionOptions { MaxInputBytes = 12582920 });
        Assert.Equal(compatible, result.IsCompatible);
        if (!compatible) Assert.Equal("OutputContractMismatch", Assert.Single(result.Diagnostics).Code);
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("length")]
    [InlineData("order")]
    [InlineData("unbounded")]
    [InlineData("default")]
    public void TargetSizeRequiresAnExplicitBoundedValueProfile(string mutation)
    {
        var contract = Contract();
        contract["inputs"]!.AsArray().Add(new JsonObject { ["name"] = "target_size", ["dtype"] = "INT32", ["shape"] = new JsonArray(2) });
        if (mutation != "missing") contract["profile"]!["target_size"] = new JsonObject {
            ["min"] = new JsonArray(32, 32), ["opt"] = new JsonArray(640, 640), ["max"] = new JsonArray(1280, 1280) };
        if (mutation == "length") contract["profile"]!["target_size"]!["min"] = new JsonArray(32);
        if (mutation == "order") contract["profile"]!["target_size"]!["min"]![0] = 641;
        if (mutation == "unbounded") contract["profile"]!["target_size"]!["max"]![1] = 999999;
        if (mutation == "default") contract["preprocess"]!["targetWidth"] = 320;
        var result = Inspect(Model(contract), new Yolo26OnnxInspectionOptions { MaxInputBytes = 12582920 });
        Assert.Equal("InputShapeOutsideProfile", Assert.Single(result.Diagnostics).Code);
    }

    [Fact]
    public void InspectorInputBudgetIncludesTheControlPayload()
    {
        var contract = Contract();
        contract["inputs"]!.AsArray().Add(new JsonObject { ["name"] = "score_threshold", ["dtype"] = "FLOAT", ["shape"] = new JsonArray(1) });
        byte[] model = Model(contract);
        Assert.Equal("ResourceLimitExceeded", Assert.Single(Inspect(model).Diagnostics).Code);
        Assert.True(Inspect(model, new Yolo26OnnxInspectionOptions { MaxInputBytes = 12582916 }).IsCompatible);
    }

    [Theory]
    [InlineData("coordinates", "normalized")]
    [InlineData("boxFormat", "cxcywh")]
    [InlineData("scoreThreshold", "out-of-range")]
    [InlineData("padding", "nonzero")]
    public void ResultSemanticsCannotConflictWithTheTypedResultApi(string key, string invalid)
    {
        JsonObject contract = Contract();
        if (key == "scoreThreshold") contract[key] = 2;
        else if (key == "padding") contract[key]!["classId"] = 0;
        else contract[key] = invalid;
        var result = Inspect(Model(contract));
        Assert.False(result.IsCompatible);
        Assert.Equal("OutputContractMismatch", Assert.Single(result.Diagnostics).Code);
    }

    [Theory]
    [InlineData("version", "ContractVersionUnsupported")]
    [InlineData("hash", "OutputContractMismatch")]
    [InlineData("missing", "ContractMissing")]
    [InlineData("duplicate", "OnnxMalformed")]
    [InlineData("domain", "PluginRequiredButUnavailable")]
    [InlineData("external", "OnnxExternalDataMissing")]
    [InlineData("dtype", "InputDataTypeMismatch")]
    [InlineData("symbol", "ResourceLimitExceeded")]
    [InlineData("capacity", "ResourceLimitExceeded")]
    [InlineData("outputBytes", "OutputContractMismatch")]
    [InlineData("profile", "InputShapeOutsideProfile")]
    [InlineData("nms", "OutputContractMismatch")]
    public void MalformedOrIncompatibleModelsFailClosed(string mutation, string expected)
    {
        JsonObject contract = Contract();
        if (mutation == "symbol") contract["outputs"]![1]!["shape"]![2] = "anonymous";
        if (mutation == "capacity") contract["maxDetCapacity"] = 301;
        if (mutation == "outputBytes") contract["outputs"]![1]!["maximumBytes"] = 1;
        if (mutation == "profile") contract["profile"]!["images"]!["max"]![1] = 999999;
        var result = Inspect(Model(contract, mutation));
        Assert.False(result.IsCompatible);
        Assert.Null(result.Contract);
        Assert.Equal(expected, Assert.Single(result.Diagnostics).Code);
    }

    [Fact]
    public void LimitsRejectBeforeModelOrOutputAllocation()
    {
        byte[] model = Model();
        foreach (Yolo26OnnxInspectionOptions options in new[] {
            new Yolo26OnnxInspectionOptions { MaxOnnxBytes = 1 },
            new Yolo26OnnxInspectionOptions { MaxMetadataValueBytes = 8 },
            new Yolo26OnnxInspectionOptions { MaxOutputs = 1 },
            new Yolo26OnnxInspectionOptions { MaxTensorNameBytes = 3 },
            new Yolo26OnnxInspectionOptions { MaxHostResultBytes = 1 },
            new Yolo26OnnxInspectionOptions { MaxDeviceOutputBytes = 1 },
            new Yolo26OnnxInspectionOptions { MaxRank = 1 } })
        {
            var result = Inspect(model, options);
            Assert.False(result.IsCompatible);
            Assert.Equal("ResourceLimitExceeded", Assert.Single(result.Diagnostics).Code);
        }
    }

    [Theory]
    [InlineData(new byte[] { 58, 255, 255, 255, 255, 127 })]
    [InlineData(new byte[] { 0 })]
    [InlineData(new byte[] { 58, 1, 255 })]
    [InlineData(new byte[] { 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 })]
    public void CorruptWireLengthsDoNotEscapeStructuredDiagnostics(byte[] bytes)
        => Assert.Equal("OnnxMalformed", Assert.Single(Inspect(bytes).Diagnostics).Code);

    private Yolo26OnnxInspectionResult Inspect(byte[] bytes, Yolo26OnnxInspectionOptions? options = null)
    {
        string path = Path.Combine(temporary, Guid.NewGuid().ToString("N") + ".onnx");
        File.WriteAllBytes(path, bytes);
        return Yolo26OnnxInspector.Inspect(path, options);
    }

    private static JsonObject Contract()
    {
        JsonArray Shape(params object[] values) => new JsonArray(values.Select(x => JsonValue.Create(x)).Cast<JsonNode?>().ToArray());
        JsonObject Tensor(string name, string type, long elements, params object[] shape) => new JsonObject {
            ["name"] = name, ["dtype"] = type, ["shape"] = Shape(shape),
            ["maximumElements"] = elements, ["maximumBytes"] = elements * (type == "UINT8" ? 1 : 4) };
        return new JsonObject {
            ["name"] = "jyppx.yolo26.e2e", ["version"] = 1, ["task"] = "detect", ["classCount"] = 80,
            ["maxDetCapacity"] = 100, ["topKCapacity"] = 5, ["keypointCount"] = 0,
            ["nmsMode"] = "none-native-e2e", ["plugins"] = new JsonArray(),
            ["coordinates"] = "source-pixel", ["boxFormat"] = "xyxy", ["scoreThreshold"] = .25,
            ["padding"] = new JsonObject { ["classId"] = -1, ["score"] = 0, ["other"] = 0 },
            ["labels"] = new JsonArray(Enumerable.Range(0, 80).Select(i => (JsonNode?)JsonValue.Create("label" + i)).ToArray()),
            ["pixels"] = new JsonObject { ["layout"] = "NHWC", ["colorOrder"] = "RGB", ["range"] = Shape(0, 255), ["decoded"] = true },
            ["preprocess"] = new JsonObject { ["type"] = "letterbox", ["targetHeight"] = 640, ["targetWidth"] = 640 },
            ["profile"] = new JsonObject { ["images"] = new JsonObject { ["min"] = Shape(1, 32, 32, 3), ["opt"] = Shape(1, 640, 640, 3), ["max"] = Shape(1, 2048, 2048, 3) } },
            ["inputs"] = new JsonArray(Tensor("images", "UINT8", 12582912, 1, "source_height", "source_width", 3)),
            ["outputs"] = new JsonArray(Tensor("num_detections", "INT32", 1, 1), Tensor("boxes", "FLOAT", 400, 1, 100, 4),
                Tensor("scores", "FLOAT", 100, 1, 100), Tensor("class_ids", "INT32", 100, 1, 100)) };
    }

    private static byte[] Model(JsonObject? contract = null, string mutation = "")
    {
        contract ??= Contract();
        string canonical = Yolo26CanonicalJson.Normalize(contract.ToJsonString(), 1048576);
        string Hash(string value) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
        var metadata = new Dictionary<string, string> {
            ["jyppx.contract.name"] = "jyppx.yolo26.e2e", ["jyppx.contract.version"] = mutation == "version" ? "2" : "1",
            ["jyppx.contract.json"] = canonical, ["jyppx.contract.sha256"] = mutation == "hash" ? new string('0', 64) : Hash(canonical),
            ["jyppx.model.family"] = "ultralytics-yolo26", ["jyppx.model.task"] = "detect", ["jyppx.model.end2end"] = "true",
            ["jyppx.model.nms_mode"] = "none-native-e2e", ["jyppx.upstream.version"] = "8.4.120",
            ["jyppx.upstream.commit"] = "b103ba8d0944bfd8de69bfded9778ac5daadd956", ["jyppx.export.opset"] = "20",
            ["jyppx.export.wrapper.version"] = "test", ["jyppx.export.environment_sha256"] = new string('1', 64),
            ["jyppx.export.command_sha256"] = new string('2', 64),
            ["jyppx.labels.sha256"] = Hash(Yolo26CanonicalJson.Normalize(contract["labels"]!.ToJsonString(), 1048576)) };
        if (mutation == "missing") metadata.Remove("jyppx.contract.json");
        var graph = new List<byte>();
        byte[] node = Message(Text(1, "images"), Text(2, "boxes"), Text(4, mutation == "nms" ? "NonMaxSuppression" : "Identity"), Text(7, mutation == "domain" ? "unapproved" : ""));
        graph.AddRange(Field(1, node));
        if (mutation == "external")
        {
            byte[] tensor = Message(Text(8, "weight"), Number(14, 1), Field(13, Message(Text(1, "location"), Text(2, "missing.bin"))));
            graph.AddRange(Field(5, tensor));
        }
        foreach ((string key, int field) in new[] { ("inputs", 11), ("outputs", 12) })
            foreach (JsonNode? item in contract[key]!.AsArray())
            {
                var shape = new List<byte>();
                foreach (JsonNode? dim in item!["shape"]!.AsArray())
                {
                    byte[] dimension = dim!.GetValueKind() == JsonValueKind.String ? Text(2, dim.GetValue<string>()) : Number(1, (ulong)dim.GetValue<int>());
                    shape.AddRange(Field(1, dimension));
                }
                int dtype = item["dtype"]!.GetValue<string>() == "UINT8" ? 2 : item["dtype"]!.GetValue<string>() == "FLOAT" ? 1 : 6;
                if (mutation == "dtype" && key == "inputs") dtype = 1;
                graph.AddRange(Field(field, Message(Text(1, item["name"]!.GetValue<string>()), Field(2, Field(1, Message(Number(1, (ulong)dtype), Field(2, shape.ToArray())))))));
            }
        var model = new List<byte>(Message(Number(1, 10), Field(7, graph.ToArray()), Field(8, Number(2, 20))));
        foreach (var entry in metadata) model.AddRange(Field(14, Message(Text(1, entry.Key), Text(2, entry.Value))));
        if (mutation == "duplicate") model.AddRange(Field(14, Message(Text(1, "jyppx.model.task"), Text(2, "detect"))));
        return model.ToArray();
    }

    private static byte[] Message(params byte[][] fields) => fields.SelectMany(x => x).ToArray();
    private static byte[] Text(int number, string text) => Field(number, Encoding.UTF8.GetBytes(text));
    private static byte[] Field(int number, byte[] content) => Message(Varint((ulong)(number * 8 + 2)), Varint((ulong)content.Length), content);
    private static byte[] Number(int number, ulong value) => Message(Varint((ulong)(number * 8)), Varint(value));
    private static byte[] Varint(ulong value)
    {
        var bytes = new List<byte>();
        do { byte part = (byte)(value & 127); value >>= 7; bytes.Add((byte)(part | (value == 0 ? 0 : 128))); } while (value != 0);
        return bytes.ToArray();
    }

    public void Dispose()
    {
        string absolute = Path.GetFullPath(temporary);
        if (!absolute.StartsWith(Path.GetFullPath(Path.GetTempPath()), StringComparison.OrdinalIgnoreCase) ||
            !Path.GetFileName(absolute).StartsWith("TensorRtSharp401-inspector-", StringComparison.Ordinal))
            throw new InvalidOperationException("Unexpected temporary test path.");
        Directory.Delete(absolute, true);
    }
}
