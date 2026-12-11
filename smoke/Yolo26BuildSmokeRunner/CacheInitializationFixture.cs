using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

// A small, image-dependent graph for real Parser/Builder/cache regression only.
// Its contract-shaped outputs are synthetic; this is not YOLO accuracy evidence.
internal static class CacheInitializationFixture
{
    internal static byte[] Create(bool semantic = false)
    {
        JsonArray Shape(params object[] values) => new(values.Select(x => JsonValue.Create(x)).Cast<JsonNode?>().ToArray());
        JsonObject Tensor(string name, string dtype, long count, params object[] shape) => new() {
            ["name"] = name, ["dtype"] = dtype, ["shape"] = Shape(shape),
            ["maximumElements"] = count, ["maximumBytes"] = count * (dtype == "UINT8" ? 1 : 4) };
        var contract = new JsonObject {
            ["name"] = "jyppx.yolo26.e2e", ["version"] = 1, ["task"] = "detect", ["classCount"] = 80,
            ["maxDetCapacity"] = 100, ["topKCapacity"] = 5, ["keypointCount"] = 0,
            ["nmsMode"] = "none-native-e2e", ["plugins"] = new JsonArray(),
            ["coordinates"] = "source-pixel", ["boxFormat"] = "xyxy", ["scoreThreshold"] = .25,
            ["padding"] = new JsonObject { ["classId"] = -1, ["score"] = 0, ["other"] = 0 },
            ["labels"] = new JsonArray(Enumerable.Range(0, 80).Select(i => (JsonNode?)JsonValue.Create("label" + i)).ToArray()),
            ["pixels"] = new JsonObject { ["layout"] = "NHWC", ["colorOrder"] = "RGB", ["range"] = Shape(0, 255), ["decoded"] = true },
            ["preprocess"] = new JsonObject { ["type"] = "letterbox", ["targetHeight"] = 640, ["targetWidth"] = 640 },
            ["profile"] = new JsonObject { ["images"] = new JsonObject {
                ["min"] = Shape(1, 32, 32, 3), ["opt"] = Shape(1, 64, 64, 3), ["max"] = Shape(1, 128, 128, 3) } },
            ["inputs"] = new JsonArray(Tensor("images", "UINT8", 49152, 1, "source_height", "source_width", 3)),
            ["outputs"] = new JsonArray(Tensor("num_detections", "INT32", 1, 1), Tensor("boxes", "FLOAT", 400, 1, 100, 4),
                Tensor("scores", "FLOAT", 100, 1, 100), Tensor("class_ids", "INT32", 100, 1, 100)) };
        if (semantic)
        {
            contract["task"] = "semantic";
            contract["classCount"] = 2;
            contract["labels"] = new JsonArray("zero", "one");
            contract["semantic"] = new JsonObject { ["ignoreIndex"] = 255 };
            contract["outputs"] = new JsonArray(Tensor("class_map", "INT32", 16384, 1, "source_height", "source_width"));
        }
        string canonical = Sort(contract).ToJsonString();
        string Hash(string value) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
        var metadata = new Dictionary<string, string> {
            ["jyppx.contract.name"] = "jyppx.yolo26.e2e", ["jyppx.contract.version"] = "1",
            ["jyppx.contract.json"] = canonical, ["jyppx.contract.sha256"] = Hash(canonical),
            ["jyppx.model.family"] = "ultralytics-yolo26", ["jyppx.model.task"] = semantic ? "semantic" : "detect", ["jyppx.model.end2end"] = "true",
            ["jyppx.model.nms_mode"] = "none-native-e2e", ["jyppx.upstream.version"] = "8.4.120",
            ["jyppx.upstream.commit"] = "b103ba8d0944bfd8de69bfded9778ac5daadd956", ["jyppx.export.opset"] = "20",
            ["jyppx.export.wrapper.version"] = "synthetic-cache-regression-only", ["jyppx.export.environment_sha256"] = new string('1', 64),
            ["jyppx.export.command_sha256"] = new string('2', 64), ["jyppx.labels.sha256"] = Hash(contract["labels"]!.ToJsonString()) };
        byte[] Attribute(string name, ulong value) => Message(Text(1, name), Number(3, value), Number(20, 2));
        byte[] Node(string operation, string output, string[] inputs, params byte[][] attributes) => Message(
            Message(inputs.Select(x => Text(1, x)).ToArray()), Text(2, output), Text(3, output + "-node"), Text(4, operation),
            Message(attributes.Select(x => Field(5, x)).ToArray()));
        byte[] Initializer(string name, ulong dtype, int[] shape, byte[] raw) => Field(5, Message(
            Message(shape.Select(x => Number(1, (ulong)x)).ToArray()), Number(2, dtype), Text(8, name), Field(9, raw)));
        var graph = new List<byte>(Text(2, "synthetic-cache-initialization-regression"));
        byte[][] nodes = semantic ? new[] {
            Node("Cast", "float_pixels", new[] { "images" }, Attribute("to", 1)),
            Node("ReduceMean", "mean", new[] { "float_pixels", "axes" }, Attribute("keepdims", 0)),
            Node("Cast", "class_map", new[] { "mean" }, Attribute("to", 6)) } : new[] {
            Node("Cast", "float_pixels", new[] { "images" }, Attribute("to", 1)),
            Node("ReduceMean", "mean", new[] { "float_pixels", "axes" }, Attribute("keepdims", 0)),
            Node("Expand", "boxes", new[] { "mean", "box_shape" }),
            Node("Identity", "num_detections", new[] { "base_count" }),
            Node("Identity", "scores", new[] { "base_scores" }),
            Node("Identity", "class_ids", new[] { "base_classes" }) };
        foreach (byte[] node in nodes) graph.AddRange(Field(1, node));
        long[] axes = semantic ? new long[] { 3 } : new long[] { 1, 2, 3 };
        graph.AddRange(Initializer("axes", 7, new[] { axes.Length }, axes.SelectMany(BitConverter.GetBytes).ToArray()));
        if (!semantic)
        {
            graph.AddRange(Initializer("box_shape", 7, new[] { 3 }, new long[] { 1, 100, 4 }.SelectMany(BitConverter.GetBytes).ToArray()));
            graph.AddRange(Initializer("base_count", 6, new[] { 1 }, new byte[4]));
            graph.AddRange(Initializer("base_scores", 1, new[] { 1, 100 }, new byte[400]));
            graph.AddRange(Initializer("base_classes", 6, new[] { 1, 100 }, Enumerable.Repeat(-1, 100).SelectMany(BitConverter.GetBytes).ToArray()));
        }
        foreach ((string kind, int field) in new[] { ("inputs", 11), ("outputs", 12) })
            foreach (JsonNode? tensor in contract[kind]!.AsArray())
            {
                byte[] shape = Message(tensor!["shape"]!.AsArray().Select(dim => Field(1,
                    dim!.GetValueKind() == System.Text.Json.JsonValueKind.String ? Text(2, dim.GetValue<string>()) : Number(1, (ulong)dim.GetValue<int>()))).ToArray());
                ulong dtype = tensor["dtype"]!.GetValue<string>() switch { "UINT8" => 2, "FLOAT" => 1, _ => 6 };
                graph.AddRange(Field(field, Message(Text(1, tensor["name"]!.GetValue<string>()), Field(2, Field(1, Message(Number(1, dtype), Field(2, shape)))))));
            }
        return Message(Number(1, 10), Text(2, "TensorRtSharp-cache-regression"), Field(7, graph.ToArray()), Field(8, Number(2, 20)),
            Message(metadata.Select(x => Field(14, Message(Text(1, x.Key), Text(2, x.Value)))).ToArray()));
    }

    private static JsonNode Sort(JsonNode value) => value switch {
        JsonObject obj => new JsonObject(obj.OrderBy(x => x.Key, StringComparer.Ordinal).Select(x =>
            new KeyValuePair<string, JsonNode?>(x.Key, x.Value == null ? null : Sort(x.Value)))),
        JsonArray array => new JsonArray(array.Select(x => x == null ? null : Sort(x)).ToArray()),
        _ => value.DeepClone()
    };
    private static byte[] Message(params byte[][] fields) => fields.SelectMany(x => x).ToArray();
    private static byte[] Text(int field, string value) => Field(field, Encoding.UTF8.GetBytes(value));
    private static byte[] Field(int field, byte[] value) => Message(Varint((ulong)(field * 8 + 2)), Varint((ulong)value.Length), value);
    private static byte[] Number(int field, ulong value) => Message(Varint((ulong)(field * 8)), Varint(value));
    private static byte[] Varint(ulong value)
    {
        var bytes = new List<byte>();
        while (value >= 128) { bytes.Add((byte)((value & 127) | 128)); value >>= 7; }
        bytes.Add((byte)value);
        return bytes.ToArray();
    }
}
