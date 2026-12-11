using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

/// <summary>Reads bounded ONNX protobuf and its self-describing YOLO26 contract without Python or model execution.</summary>
public static class Yolo26OnnxInspector
{
    /// <summary>Inspects a caller-trusted deployment model before any TensorRT Parser or cache operation.</summary>
    /// <param name="onnxPath">The single self-contained ONNX file.</param>
    /// <param name="options">Hard resource limits, snapshotted at entry.</param>
    /// <returns>Static compatibility and structured diagnostics; runtime qualification is separate.</returns>
    public static Yolo26OnnxInspectionResult Inspect(string onnxPath, Yolo26OnnxInspectionOptions? options = null)
    {
        if (onnxPath == null) throw new ArgumentNullException(nameof(onnxPath));
        Yolo26OnnxInspectionOptions limits = (options ?? new Yolo26OnnxInspectionOptions()).Snapshot();
        var diagnostics = new List<Yolo26ContractDiagnostic>();
        var proto = new Yolo26OnnxProtoReader(limits);
        string sha = "";
        Yolo26ModelContract? contract = null;
        try
        {
            using var file = new FileStream(onnxPath, FileMode.Open, FileAccess.Read, FileShare.Read);
            if (file.Length == 0) Fail("OnnxMalformed", "ONNX file is empty.");
            if (file.Length > limits.MaxOnnxBytes) Fail("ResourceLimitExceeded", "ONNX bytes exceed MaxOnnxBytes before allocating a model buffer.");
            byte[] bytes = new byte[checked((int)file.Length)];
            file.ReadExactly(bytes);
            if (file.ReadByte() != -1) Fail("OnnxMalformed", "ONNX length changed during inspection; use an immutable deployment asset.");
            sha = Hash(bytes);
            proto.Read(bytes);
            if (proto.HasExternalData) Fail("OnnxExternalDataMissing", "Contract version 1 requires one self-contained ONNX; inline external tensor data.");
            foreach (var opset in proto.Opsets)
                if ((opset.Key != "" && opset.Key != "ai.onnx") || opset.Value != 20)
                    Fail("UnsupportedOperator", "Only the WP0-verified standard ONNX opset 20 is admitted; unsupported import: " + opset.Key + "=" + opset.Value);
            foreach (string op in proto.Operators)
            {
                if (!op.StartsWith("ai.onnx::", StringComparison.Ordinal))
                    Fail("PluginRequiredButUnavailable", "Custom operator is not in the approved empty plugin allowlist: " + op);
                if (op == "ai.onnx::NonMaxSuppression")
                    Fail("OutputContractMismatch", "Native e2e YOLO26 forbids an additional NonMaxSuppression operation.");
            }
            contract = ValidateContract(proto, limits);
        }
        catch (Yolo26InspectionException error) { diagnostics.Add(new Yolo26ContractDiagnostic(error.Code, error.Message)); }
        catch (OverflowException) { diagnostics.Add(new Yolo26ContractDiagnostic("ResourceLimitExceeded", "Checked tensor/offset arithmetic overflow; reduce graph, Profile or output capacities.")); }
        catch (Exception error) when (error is JsonException || error is DecoderFallbackException || error is InvalidOperationException || error is FormatException || error is KeyNotFoundException || error is ArgumentException)
        { diagnostics.Add(new Yolo26ContractDiagnostic("OnnxMalformed", "Malformed ONNX or contract JSON: " + error.Message)); }
        catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
        { diagnostics.Add(new Yolo26ContractDiagnostic("OnnxMalformed", "Cannot read the deployment ONNX: " + error.Message)); }
        return new Yolo26OnnxInspectionResult(sha, contract, diagnostics, proto.Opsets, proto.Operators.OrderBy(x => x, StringComparer.Ordinal).ToList());
    }

    private static Yolo26ModelContract ValidateContract(Yolo26OnnxProtoReader proto, Yolo26OnnxInspectionOptions limits)
    {
        string Metadata(string key)
        {
            if (!proto.Metadata.TryGetValue(key, out string? value)) Fail("ContractMissing", "Required ONNX metadata is missing: " + key);
            return value!;
        }
        void MetadataEquals(string key, string expected)
        {
            if (Metadata(key) != expected) Fail("OutputContractMismatch", "Metadata " + key + " must equal " + expected + ".");
        }
        MetadataEquals("jyppx.contract.name", "jyppx.yolo26.e2e");
        if (Metadata("jyppx.contract.version") != "1") Fail("ContractVersionUnsupported", "Only YOLO26 contract version 1 is supported.");
        MetadataEquals("jyppx.model.family", "ultralytics-yolo26");
        MetadataEquals("jyppx.model.end2end", "true");
        MetadataEquals("jyppx.model.nms_mode", "none-native-e2e");
        MetadataEquals("jyppx.upstream.version", "8.4.120");
        MetadataEquals("jyppx.upstream.commit", "b103ba8d0944bfd8de69bfded9778ac5daadd956");
        MetadataEquals("jyppx.export.opset", "20");
        if (Metadata("jyppx.export.wrapper.version").Length == 0) Fail("ContractMissing", "Export wrapper version is empty.");
        foreach (string key in new[] { "jyppx.export.environment_sha256", "jyppx.export.command_sha256", "jyppx.contract.sha256" })
            if (!IsHash(Metadata(key))) Fail("OnnxMalformed", "Invalid SHA256 metadata: " + key);
        string json = Yolo26CanonicalJson.Normalize(Metadata("jyppx.contract.json"), limits.MaxContractBytes);
        string hash = Hash(Encoding.UTF8.GetBytes(json));
        if (hash != Metadata("jyppx.contract.sha256")) Fail("OutputContractMismatch", "Canonical contract SHA256 does not match metadata; regenerate the deployment artifact.");
        using JsonDocument document = JsonDocument.Parse(json, new JsonDocumentOptions { MaxDepth = 32 });
        JsonElement root = document.RootElement;
        Equal(root, "name", "jyppx.yolo26.e2e");
        if (root.GetProperty("version").GetInt32() != 1) Fail("ContractVersionUnsupported", "Unsupported JSON contract version.");
        string task = root.GetProperty("task").GetString()!;
        if (!new[] { "detect", "segment", "semantic", "depth", "classify", "pose", "obb" }.Contains(task))
            Fail("OutputContractMismatch", "Unknown YOLO26 task: " + task);
        MetadataEquals("jyppx.model.task", task);
        Equal(root, "nmsMode", "none-native-e2e");
        if (root.GetProperty("plugins").GetArrayLength() != 0)
            Fail("PluginRequiredButUnavailable", "No plugin was required by the verified WP0 graphs; this runtime admits an empty plugin list only.");
        JsonElement pixels = root.GetProperty("pixels");
        Equal(pixels, "layout", "NHWC");
        string color = pixels.GetProperty("colorOrder").GetString()!;
        if (color != "RGB" && color != "BGR") Fail("InputDataTypeMismatch", "Pixel colorOrder must be RGB or BGR.");
        if (!pixels.GetProperty("decoded").GetBoolean() || pixels.GetProperty("range")[0].GetInt32() != 0 || pixels.GetProperty("range")[1].GetInt32() != 255)
            Fail("InputDataTypeMismatch", "images must contain decoded UInt8 pixels in [0,255].");
        int classCount = Integer(root, "classCount", 1, 65536);
        int capacity = Integer(root, "maxDetCapacity", 1, 300);
        int topK = Integer(root, "topKCapacity", 1, 1000);
        if (task == "classify" && topK > classCount) Fail("ResourceLimitExceeded", "Classification topKCapacity exceeds classCount.");
        int keypoints = Integer(root, "keypointCount", 0, 1024);
        if (task == "pose" && keypoints == 0) Fail("OutputContractMismatch", "Pose keypointCount must be positive.");
        bool sparseTask = task == "detect" || task == "segment" || task == "pose" || task == "obb";
        if (sparseTask)
        {
            Equal(root, "coordinates", "source-pixel");
            Equal(root, "boxFormat", task == "obb" ? "cxcywh-angle" : "xyxy");
            Probability(root, "scoreThreshold");
        }
        if (task == "segment") Probability(root, "maskThreshold");
        JsonElement padding = root.GetProperty("padding");
        if (padding.GetProperty("classId").GetInt32() != -1 || padding.GetProperty("score").GetDouble() != 0 || padding.GetProperty("other").GetDouble() != 0)
            Fail("OutputContractMismatch", "Padding must use classId=-1 and zero score/coordinates/masks/keypoints.");
        JsonElement labels = root.GetProperty("labels");
        if (labels.GetArrayLength() != classCount || labels.EnumerateArray().Any(x => x.ValueKind != JsonValueKind.String))
            Fail("OutputContractMismatch", "Embedded labels must contain exactly classCount strings.");
        string labelJson = Yolo26CanonicalJson.Normalize(labels.GetRawText(), limits.MaxContractBytes);
        if (Hash(Encoding.UTF8.GetBytes(labelJson)) != Metadata("jyppx.labels.sha256"))
            Fail("OutputContractMismatch", "Embedded label SHA256 mismatch.");
        JsonElement preprocessing = root.GetProperty("preprocess");
        Equal(preprocessing, "type", task == "classify" ? "resize-center-crop" : "letterbox");
        Integer(preprocessing, "targetHeight", 1, limits.MaxSourceHeight);
        Integer(preprocessing, "targetWidth", 1, limits.MaxSourceWidth);
        if (task == "depth")
        {
            JsonElement depth = root.GetProperty("depth");
            Equal(depth, "unit", "meter");
            if (!depth.TryGetProperty("invalidValues", out _) || !depth.TryGetProperty("calibrationScale", out _) || !depth.TryGetProperty("calibrationLogOffset", out _))
                Fail("OutputContractMismatch", "Depth calibration and invalid-value policy must be explicit.");
        }
        if (task == "obb")
        {
            Equal(root.GetProperty("angle"), "unit", "radian");
            Equal(root.GetProperty("angle"), "width", "longer-side");
            Equal(root.GetProperty("angle"), "range", "[0,pi)");
            Equal(root.GetProperty("angle"), "direction", "clockwise");
            Equal(root.GetProperty("angle"), "period", "pi");
        }
        JsonElement imageProfile = root.GetProperty("profile").GetProperty("images");
        int[] minimum = ImageShape(imageProfile.GetProperty("min"), limits);
        int[] optimum = ImageShape(imageProfile.GetProperty("opt"), limits);
        int[] maximum = ImageShape(imageProfile.GetProperty("max"), limits);
        for (int i = 0; i < 4; i++)
            if (minimum[i] > optimum[i] || optimum[i] > maximum[i]) Fail("InputShapeOutsideProfile", "Image Profile must satisfy min <= opt <= max for every dimension.");
        var inputs = Tensors(root.GetProperty("inputs"), proto.Inputs, maximum, limits, false);
        var outputs = Tensors(root.GetProperty("outputs"), proto.Outputs, maximum, limits, true);
        var expectedInputs = new Dictionary<string, (string Type, string[] Dims)>(StringComparer.Ordinal)
        { ["images"] = ("UINT8", new[] { "1", "source_height", "source_width", "3" }) };
        foreach (Yolo26TensorContract tensor in inputs)
            if (tensor.Name != "images")
            {
                string dtype = tensor.Name == "score_threshold" || tensor.Name == "mask_threshold" ? "FLOAT" : "INT32";
                if (!new[] { "target_size", "score_threshold", "requested_max_detections", "mask_threshold", "top_k" }.Contains(tensor.Name))
                    Fail("OutputContractMismatch", "Unsupported public control input: " + tensor.Name);
                bool sparse = task == "detect" || task == "segment" || task == "pose" || task == "obb";
                if ((tensor.Name == "score_threshold" || tensor.Name == "requested_max_detections") && !sparse ||
                    tensor.Name == "mask_threshold" && task != "segment" || tensor.Name == "top_k" && task != "classify")
                    Fail("OutputContractMismatch", "Control input is not valid for this task: " + tensor.Name);
                expectedInputs.Add(tensor.Name, (dtype, new[] { tensor.Name == "target_size" ? "2" : "1" }));
            }
        MatchSchema(inputs, expectedInputs);
        if (inputs.Any(x => x.Name == "target_size")) Yolo26Controls.ValidateTargetProfile(root, limits);
        long inputBytes = inputs.Aggregate(0L, (total, tensor) => checked(total + tensor.MaximumBytes));
        if (inputBytes > limits.MaxInputBytes) Fail("ResourceLimitExceeded", "Maximum combined image/control payload " + inputBytes + " exceeds MaxInputBytes=" + limits.MaxInputBytes + ".");
        var expected = new Dictionary<string, (string Type, string[] Dims)>(StringComparer.Ordinal);
        string m = capacity.ToString(CultureInfo.InvariantCulture), k = topK.ToString(CultureInfo.InvariantCulture);
        if (task == "semantic") expected.Add("class_map", ("INT32", new[] { "1", "source_height", "source_width" }));
        else if (task == "depth")
        {
            expected.Add("depth_map", ("FLOAT", new[] { "1", "source_height", "source_width" }));
            if (outputs.Any(x => x.Name == "valid_mask")) expected.Add("valid_mask", ("UINT8", new[] { "1", "source_height", "source_width" }));
        }
        else if (task == "classify")
        {
            expected.Add("topk_count", ("INT32", new[] { "1" }));
            expected.Add("class_ids", ("INT32", new[] { "1", k }));
            expected.Add("scores", ("FLOAT", new[] { "1", k }));
        }
        else
        {
            expected.Add("num_detections", ("INT32", new[] { "1" }));
            expected.Add(task == "obb" ? "obb_boxes" : "boxes", ("FLOAT", new[] { "1", m, task == "obb" ? "5" : "4" }));
            expected.Add("scores", ("FLOAT", new[] { "1", m }));
            expected.Add("class_ids", ("INT32", new[] { "1", m }));
            if (task == "pose") expected.Add("keypoints", ("FLOAT", new[] { "1", m, keypoints.ToString(CultureInfo.InvariantCulture), "3" }));
            if (task == "segment") expected.Add("masks", ("UINT8", new[] { "1", m, "source_height", "source_width" }));
        }
        MatchSchema(outputs, expected);
        long totalOutput = outputs.Aggregate(0L, (total, tensor) => checked(total + tensor.MaximumBytes));
        if (totalOutput > limits.MaxDeviceOutputBytes || totalOutput > limits.MaxHostResultBytes)
            Fail("ResourceLimitExceeded", "Declared maximum output payload " + totalOutput + " exceeds Device/Host output budget; reduce Profile or capacity.");
        return new Yolo26ModelContract(task, json, hash, root, inputs, outputs, minimum, optimum, maximum);
    }

    private static List<Yolo26TensorContract> Tensors(JsonElement declared, List<Yolo26OnnxProtoReader.Tensor> actual,
        int[] maximum, Yolo26OnnxInspectionOptions limits, bool output)
    {
        if (declared.GetArrayLength() != actual.Count) Fail("OutputContractMismatch", "Graph I/O count differs from contract.");
        var result = new List<Yolo26TensorContract>();
        var names = new HashSet<string>(StringComparer.Ordinal);
        int index = 0;
        foreach (JsonElement tensor in declared.EnumerateArray())
        {
            var graph = actual[index++];
            string name = tensor.GetProperty("name").GetString()!;
            string dtype = tensor.GetProperty("dtype").GetString()!;
            if (!names.Add(name) || name != graph.Name) Fail("OutputContractMismatch", "Duplicate or reordered tensor name: " + name);
            int expectedType = dtype == "FLOAT" ? 1 : dtype == "UINT8" ? 2 : dtype == "INT32" ? 6 : 0;
            if (expectedType == 0 || graph.DataType != expectedType) Fail("InputDataTypeMismatch", "Graph/contract dtype differs for " + name);
            var dimensions = new List<string>();
            long elements = 1;
            foreach (JsonElement dim in tensor.GetProperty("shape").EnumerateArray())
            {
                string text = dim.ValueKind == JsonValueKind.String ? dim.GetString()! : dim.GetInt64().ToString(CultureInfo.InvariantCulture);
                dimensions.Add(text);
                long bound = text == "source_height" ? maximum[1] : text == "source_width" ? maximum[2]
                    : long.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out long size) ? size : -1;
                if (bound <= 0 || bound > limits.MaxDimension) Fail("ResourceLimitExceeded", "Unknown or out-of-budget dimension for " + name + ": " + text);
                elements = checked(elements * bound);
                if (elements > limits.MaxTensorElements) Fail("ResourceLimitExceeded", "MaxTensorElements exceeded for " + name);
            }
            if (!dimensions.SequenceEqual(graph.Dimensions)) Fail("OutputContractMismatch", "Graph/contract rank or dimensions differ for " + name);
            long bytes = checked(elements * (expectedType == 2 ? 1 : 4));
            if (output && (tensor.GetProperty("maximumElements").GetInt64() != elements || tensor.GetProperty("maximumBytes").GetInt64() != bytes))
                Fail("OutputContractMismatch", "Declared maximum output bytes do not match checked Profile/capacity formula for " + name);
            result.Add(new Yolo26TensorContract(name, dtype, dimensions.ToArray(), bytes));
        }
        return result;
    }

    private static void MatchSchema(List<Yolo26TensorContract> tensors, Dictionary<string, (string Type, string[] Dims)> expected)
    {
        if (tensors.Count != expected.Count) Fail("OutputContractMismatch", "Task has missing or unexpected public tensors.");
        foreach (Yolo26TensorContract tensor in tensors)
            if (!expected.TryGetValue(tensor.Name, out var schema) || tensor.DataType != schema.Type || !tensor.Dimensions.SequenceEqual(schema.Dims))
                Fail("OutputContractMismatch", "Task tensor schema mismatch for " + tensor.Name);
    }

    private static int[] ImageShape(JsonElement value, Yolo26OnnxInspectionOptions limits)
    {
        int[] shape = value.EnumerateArray().Select(x => x.GetInt32()).ToArray();
        if (shape.Length != 4 || shape[0] != 1 || shape[3] != 3 || shape[1] <= 0 || shape[2] <= 0 || shape[1] > limits.MaxSourceHeight || shape[2] > limits.MaxSourceWidth)
            Fail("InputShapeOutsideProfile", "Image Profile requires bounded [1,H,W,3] within source limits.");
        return shape;
    }
    private static int Integer(JsonElement value, string key, int minimum, int maximum)
    {
        int number = value.GetProperty(key).GetInt32();
        if (number < minimum || number > maximum) Fail("ResourceLimitExceeded", key + " must be in [" + minimum + "," + maximum + "].");
        return number;
    }
    private static void Equal(JsonElement value, string key, string expected)
    {
        if (value.GetProperty(key).GetString() != expected) Fail("OutputContractMismatch", "Contract " + key + " must equal " + expected + ".");
    }
    private static void Probability(JsonElement value, string key)
    {
        double probability = value.GetProperty(key).GetDouble();
        if (!double.IsFinite(probability) || probability < 0 || probability > 1)
            Fail("OutputContractMismatch", key + " must be a finite probability in [0,1].");
    }
    private static bool IsHash(string value) => value.Length == 64 && value.All(c => c >= '0' && c <= '9' || c >= 'a' && c <= 'f');
    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    private static void Fail(string code, string message) => throw new Yolo26InspectionException(code, message);
}
