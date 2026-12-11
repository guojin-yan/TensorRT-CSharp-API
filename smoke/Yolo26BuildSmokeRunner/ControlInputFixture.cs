using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

// Tiny image/control-dependent graphs. These prove I/O contracts, not YOLO accuracy.
internal static class ControlInputFixture
{
    internal static byte[] Create(string task, int maxTargetHeight = 12, string violation = "")
    {
        JsonArray Shape(params object[] values) => new(values.Select(x => JsonValue.Create(x)).Cast<JsonNode?>().ToArray());
        JsonObject Tensor(string name, string dtype, long count, params object[] shape) => new() {
            ["name"] = name, ["dtype"] = dtype, ["shape"] = Shape(shape), ["maximumElements"] = count,
            ["maximumBytes"] = count * (dtype == "UINT8" ? 1 : 4) };
        bool sparse = task is "detect" or "segment" or "pose" or "obb";
        var inputs = new JsonArray(Tensor("images", "UINT8", 768, 1, "source_height", "source_width", 3), Tensor("target_size", "INT32", 2, 2));
        if (sparse) { inputs.Add(Tensor("score_threshold", "FLOAT", 1, 1)); inputs.Add(Tensor("requested_max_detections", "INT32", 1, 1)); }
        if (task == "segment") inputs.Add(Tensor("mask_threshold", "FLOAT", 1, 1));
        if (task == "classify") inputs.Add(Tensor("top_k", "INT32", 1, 1));
        var outputs = new JsonArray();
        if (task == "semantic") outputs.Add(Tensor("class_map", "INT32", 256, 1, "source_height", "source_width"));
        else if (task == "depth") outputs.Add(Tensor("depth_map", "FLOAT", 256, 1, "source_height", "source_width"));
        else
        {
            outputs.Add(Tensor(task == "classify" ? "topk_count" : "num_detections", "INT32", 1, 1));
            if (sparse) outputs.Add(Tensor(task == "obb" ? "obb_boxes" : "boxes", "FLOAT", task == "obb" ? 15 : 12, 1, 3, task == "obb" ? 5 : 4));
            outputs.Add(Tensor("scores", "FLOAT", 3, 1, 3)); outputs.Add(Tensor("class_ids", "INT32", 3, 1, 3));
            if (task == "segment") outputs.Add(Tensor("masks", "UINT8", 768, 1, 3, "source_height", "source_width"));
            if (task == "pose") outputs.Add(Tensor("keypoints", "FLOAT", 9, 1, 3, 1, 3));
        }
        var contract = new JsonObject {
            ["name"] = "jyppx.yolo26.e2e", ["version"] = 1, ["task"] = task, ["classCount"] = 3,
            ["maxDetCapacity"] = 3, ["topKCapacity"] = 3, ["keypointCount"] = task == "pose" ? 1 : 0,
            ["nmsMode"] = "none-native-e2e", ["plugins"] = new JsonArray(), ["coordinates"] = "source-pixel",
            ["boxFormat"] = task == "obb" ? "cxcywh-angle" : "xyxy", ["scoreThreshold"] = .25, ["maskThreshold"] = .5,
            ["padding"] = new JsonObject { ["classId"] = -1, ["score"] = 0, ["other"] = 0 },
            ["labels"] = new JsonArray("zero", "one", "two"),
            ["pixels"] = new JsonObject { ["layout"] = "NHWC", ["colorOrder"] = "RGB", ["range"] = Shape(0, 255), ["decoded"] = true },
            ["preprocess"] = new JsonObject { ["type"] = task == "classify" ? "resize-center-crop" : "letterbox", ["targetHeight"] = 8, ["targetWidth"] = 8 },
            ["profile"] = new JsonObject {
                ["images"] = new JsonObject { ["min"] = Shape(1, 4, 4, 3), ["opt"] = Shape(1, 8, 8, 3), ["max"] = Shape(1, 16, 16, 3) },
                ["target_size"] = new JsonObject { ["min"] = Shape(4, 6), ["opt"] = Shape(8, 8), ["max"] = Shape(maxTargetHeight, 16) } },
            ["semantic"] = new JsonObject { ["ignoreIndex"] = 255 },
            ["depth"] = new JsonObject { ["unit"] = "meter", ["invalidValues"] = "none", ["calibrationScale"] = 1, ["calibrationLogOffset"] = 0 },
            ["angle"] = new JsonObject { ["unit"] = "radian", ["width"] = "longer-side", ["range"] = "[0,pi)", ["direction"] = "clockwise", ["period"] = "pi" },
            ["inputs"] = inputs, ["outputs"] = outputs };
        var graph = new List<byte>(Text(2, "synthetic-optional-controls"));
        void Node(string op, string output, string[] names, params byte[][] attributes) => graph.AddRange(Field(1, Message(
            Message(names.Select(x => Text(1, x)).ToArray()), Text(2, output), Text(3, output + "-node"), Text(4, op),
            Message(attributes.Select(x => Field(5, x)).ToArray()))));
        void Init(string name, int dtype, int[] shape, byte[] raw) => graph.AddRange(Field(5, TensorBytes(name, dtype, shape, raw)));
        void Floats(string name, float[] values, params int[] shape) => Init(name, 1, shape, values.SelectMany(BitConverter.GetBytes).ToArray());
        void Ints(string name, int[] values, params int[] shape) => Init(name, 6, shape, values.SelectMany(BitConverter.GetBytes).ToArray());
        void Longs(string name, long[] values, params int[] shape) => Init(name, 7, shape, values.SelectMany(BitConverter.GetBytes).ToArray());
        void Cast(string output, string input, int dtype) => Node("Cast", output, new[] { input }, Attribute("to", dtype));
        Longs("all_axes", new long[] { 0, 1, 2, 3 }, 4); Longs("plane_axes", new long[] { 0, 1 }, 2);
        Longs("source_axes", new long[] { 0, 1, 2 }, 3); Longs("hw_axes", new long[] { 1, 2 }, 2);
        Longs("row_axes", new long[] { 1 }, 1); Longs("unsqueeze_box", new long[] { 2 }, 1);
        Longs("unsqueeze_plane", new long[] { 2, 3 }, 2); Longs("mask_prefix", new long[] { 1, 3 }, 2);
        Floats("area_scale", new[] { 65536f }); Floats("pixel_scale", new[] { 1000000f });
        Floats("zero", new[] { 0f }); Floats("one", new[] { 1f }); Floats("semantic_limit", new[] { 60f });
        Floats("depth_scale", new[] { 64f }); Floats("depth_pixel_scale", new[] { 255f });
        Ints("index", new[] { 0, 1, 2 }, 1, 3); Ints("padding_id", new[] { -1 }); Ints("full_count", new[] { 3 }, 1);
        Floats("fixed_threshold", new[] { .25f }, 1);
        Cast("float_pixels", "images", 1);
        Node("ReduceMean", "pixel_mean", new[] { "float_pixels", "all_axes" }, Attribute("keepdims", 0));
        Cast("target_long", "target_size", 7);
        Node("ConstantOfShape", "target_plane", new[] { "target_long" }, Message(Text(1, "value"), Field(5, TensorBytes("", 1, new[] { 1 }, BitConverter.GetBytes(1f))), Number(20, 4)));
        Node("ReduceSum", "area", new[] { "target_plane", "plane_axes" }, Attribute("keepdims", 0));
        Node("Div", "area_delta", new[] { "area", "area_scale" }); Node("Div", "pixel_delta", new[] { "pixel_mean", "pixel_scale" });
        Node("Add", "normal_delta", new[] { "area_delta", "pixel_delta" });
        string delta = "normal_delta";
        if (violation.Length != 0)
        {
            string ignored = violation == "score" ? "score_threshold" : violation == "count" ? "requested_max_detections" : "top_k";
            if (violation == "score") Node("Identity", "ignored_float", new[] { ignored }); else Cast("ignored_float", ignored, 1);
            Node("Div", "ignored_delta", new[] { "ignored_float", "pixel_scale" });
            Node("Add", "fault_delta", new[] { "normal_delta", "ignored_delta" }); delta = "fault_delta";
        }
        Node("Shape", "source_shape", new[] { "images" });
        Node("Gather", "dense_shape", new[] { "source_shape", "source_axes" }, Attribute("axis", 0));
        if (task == "semantic")
        {
            Node("Add", "semantic_value", new[] { "area", "pixel_mean" });
            Node("Greater", "semantic_bool", new[] { "semantic_value", "semantic_limit" }); Cast("semantic_int", "semantic_bool", 6);
            Node("Expand", "class_map", new[] { "semantic_int", "dense_shape" });
        }
        else if (task == "depth")
        {
            Node("Div", "depth_area", new[] { "area", "depth_scale" }); Node("Div", "depth_pixels", new[] { "pixel_mean", "depth_pixel_scale" });
            Node("Add", "depth_base", new[] { "depth_area", "depth_pixels" }); Node("Add", "depth_value", new[] { "depth_base", "one" });
            Node("Expand", "depth_map", new[] { "depth_value", "dense_shape" });
        }
        else
        {
            Floats("base_scores", task == "classify" ? new[] { .5f, .3f, .1f } : new[] { .9f, .7f, .4f }, 1, 3);
            Node("Add", "candidate_scores", new[] { "base_scores", delta });
            Node("Less", "within_count", new[] { "index", task == "classify" ? violation == "topk" ? "full_count" : "top_k" : violation == "count" ? "full_count" : "requested_max_detections" });
            if (sparse)
            {
                Node("Greater", "above_threshold", new[] { "candidate_scores", violation == "score" ? "fixed_threshold" : "score_threshold" });
                Node("And", "active", new[] { "within_count", "above_threshold" });
                Cast("active_int", "active", 6);
                Node("ReduceSum", "num_detections", new[] { "active_int", "row_axes" }, Attribute("keepdims", 0));
            }
            else { Node("Identity", "active", new[] { "within_count" }); Node("Identity", "topk_count", new[] { violation == "topk" ? "full_count" : "top_k" }); }
            Node("Where", "scores", new[] { "active", "candidate_scores", "zero" }); Node("Where", "class_ids", new[] { "active", "index", "padding_id" });
            if (sparse)
            {
                Cast("active_float", "active", 1); Node("Unsqueeze", "box_valid", new[] { "active_float", "unsqueeze_box" });
                int stride = task == "obb" ? 5 : 4;
                float[] box = task == "obb" ? new[] { .5f, .5f, 1f, .5f, 0f } : new[] { 0f, 0f, 1f, 1f };
                Floats("base_boxes", Enumerable.Range(0, 3).SelectMany(_ => box).ToArray(), 1, 3, stride);
                Node("Mul", task == "obb" ? "obb_boxes" : "boxes", new[] { "base_boxes", "box_valid" });
                if (task is "segment" or "pose") Node("Unsqueeze", "plane_valid", new[] { "active", "unsqueeze_plane" });
                if (task == "pose")
                {
                    Floats("base_keypoints", Enumerable.Repeat(new[] { .25f, .75f, .8f }, 3).SelectMany(x => x).ToArray(), 1, 3, 1, 3);
                    Cast("point_valid", "plane_valid", 1); Node("Mul", "keypoints", new[] { "base_keypoints", "point_valid" });
                }
                if (task == "segment")
                {
                    Floats("mask_probability", new[] { .6f, .8f, .4f }, 1, 3, 1, 1);
                    Node("Greater", "binary_mask", new[] { "mask_probability", "mask_threshold" }); Node("And", "valid_mask", new[] { "binary_mask", "plane_valid" });
                    Cast("float_mask", "valid_mask", 1);
                    Node("Gather", "hw_shape", new[] { "source_shape", "hw_axes" }, Attribute("axis", 0));
                    Node("Concat", "mask_shape", new[] { "mask_prefix", "hw_shape" }, Attribute("axis", 0)); Node("Expand", "expanded_mask", new[] { "float_mask", "mask_shape" });
                    Cast("masks", "expanded_mask", 2);
                }
            }
        }
        foreach ((string kind, int field) in new[] { ("inputs", 11), ("outputs", 12) })
            foreach (JsonNode? tensor in contract[kind]!.AsArray())
            {
                byte[] shape = Message(tensor!["shape"]!.AsArray().Select(dim => Field(1,
                    dim!.GetValueKind() == System.Text.Json.JsonValueKind.String ? Text(2, dim.GetValue<string>()) : Number(1, (ulong)dim.GetValue<int>()))).ToArray());
                ulong dtype = tensor["dtype"]!.GetValue<string>() switch { "UINT8" => 2, "FLOAT" => 1, _ => 6 };
                graph.AddRange(Field(field, Message(Text(1, tensor["name"]!.GetValue<string>()), Field(2, Field(1, Message(Number(1, dtype), Field(2, shape)))))));
            }
        string canonical = Sort(contract).ToJsonString();
        string Hash(string value) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
        var metadata = new Dictionary<string, string> {
            ["jyppx.contract.name"] = "jyppx.yolo26.e2e", ["jyppx.contract.version"] = "1", ["jyppx.contract.json"] = canonical, ["jyppx.contract.sha256"] = Hash(canonical),
            ["jyppx.model.family"] = "ultralytics-yolo26", ["jyppx.model.task"] = task, ["jyppx.model.end2end"] = "true", ["jyppx.model.nms_mode"] = "none-native-e2e",
            ["jyppx.upstream.version"] = "8.4.120", ["jyppx.upstream.commit"] = "b103ba8d0944bfd8de69bfded9778ac5daadd956", ["jyppx.export.opset"] = "20",
            ["jyppx.export.wrapper.version"] = "synthetic-controls-regression-only", ["jyppx.export.environment_sha256"] = new string('1', 64),
            ["jyppx.export.command_sha256"] = new string('2', 64), ["jyppx.labels.sha256"] = Hash(contract["labels"]!.ToJsonString()) };
        return Message(Number(1, 10), Text(2, "TensorRtSharp-optional-control-regression"), Field(7, graph.ToArray()), Field(8, Number(2, 20)),
            Message(metadata.Select(x => Field(14, Message(Text(1, x.Key), Text(2, x.Value)))).ToArray()));
    }
    private static JsonNode Sort(JsonNode value) => value switch {
        JsonObject obj => new JsonObject(obj.OrderBy(x => x.Key, StringComparer.Ordinal).Select(x => new KeyValuePair<string, JsonNode?>(x.Key, x.Value == null ? null : Sort(x.Value)))),
        JsonArray array => new JsonArray(array.Select(x => x == null ? null : Sort(x)).ToArray()), _ => value.DeepClone() };
    private static byte[] TensorBytes(string name, int dtype, int[] shape, byte[] raw) => Message(Message(shape.Select(x => Number(1, (ulong)x)).ToArray()), Number(2, (ulong)dtype), Text(8, name), Field(9, raw));
    private static byte[] Attribute(string name, int value) => Message(Text(1, name), Number(3, (ulong)value), Number(20, 2));
    private static byte[] Message(params byte[][] fields) => fields.SelectMany(x => x).ToArray();
    private static byte[] Text(int field, string value) => Field(field, Encoding.UTF8.GetBytes(value));
    private static byte[] Field(int field, byte[] value) => Message(Varint((ulong)(field * 8 + 2)), Varint((ulong)value.Length), value);
    private static byte[] Number(int field, ulong value) => Message(Varint((ulong)(field * 8)), Varint(value));
    private static byte[] Varint(ulong value) { var bytes = new List<byte>(); while (value >= 128) { bytes.Add((byte)((value & 127) | 128)); value >>= 7; } bytes.Add((byte)value); return bytes.ToArray(); }
}
