using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

public sealed partial class Yolo26Session
{
    internal static Yolo26Result Materialize(Yolo26ModelContract contract, IReadOnlyDictionary<string, TensorRtHostTensor> tensors, int width, int height, Stopwatch elapsed,
        Yolo26EffectiveControls? controls = null)
    {
        if (tensors.Count != contract.Outputs.Count) Invalid("Final output count differs from the graph contract.");
        foreach (var expected in contract.Outputs)
        {
            if (!tensors.TryGetValue(expected.Name, out var tensor)) Invalid("Missing final output " + expected.Name);
            int[] shape = expected.Dimensions.Select(dim => dim == "source_height" ? height : dim == "source_width" ? width : int.Parse(dim, CultureInfo.InvariantCulture)).ToArray();
            TensorRtDataType dtype = expected.DataType == "UINT8" ? TensorRtDataType.UInt8 : expected.DataType == "INT32" ? TensorRtDataType.Int32 : TensorRtDataType.Float;
            if (tensor!.DataType != dtype || !tensor.Shape.Values.SequenceEqual(shape)) Invalid("Final output dtype/shape mismatch: " + expected.Name);
            if (dtype == TensorRtDataType.Float && tensor.GetValues<float>().Any(x => !float.IsFinite(x)))
                throw new Yolo26Exception("NonFiniteOutput", "Graph returned non-finite values in " + expected.Name);
        }
        int classes = contract.Data.GetProperty("classCount").GetInt32();
        if (contract.Task == "semantic")
        {
            int[] pixels = tensors["class_map"].GetValues<int>();
            int ignore = contract.Data.GetProperty("semantic").GetProperty("ignoreIndex").GetInt32();
            if (pixels.Any(x => (x < 0 || x >= classes) && x != ignore)) Invalid("Semantic class ID is outside the declared label/ignore range.");
            return new Yolo26SemanticSegmentationResult(width, height, elapsed.Elapsed, pixels);
        }
        if (contract.Task == "depth")
        {
            float[] pixels = tensors["depth_map"].GetValues<float>();
            byte[]? mask = tensors.TryGetValue("valid_mask", out var valid) ? valid.GetValues<byte>() : null;
            if (mask != null && mask.Any(x => x > 1)) Invalid("Depth valid mask is not binary.");
            for (int i = 0; i < pixels.Length; i++) if ((mask == null || mask[i] == 1) && pixels[i] <= 0) Invalid("Valid metric depth must be positive.");
            return new Yolo26DepthResult(width, height, elapsed.Elapsed, pixels, mask);
        }
        float[] scores = tensors["scores"].GetValues<float>();
        int[] ids = tensors["class_ids"].GetValues<int>();
        int count = tensors[contract.Task == "classify" ? "topk_count" : "num_detections"].GetValues<int>()[0];
        if (count < 0 || count > scores.Length) Invalid("Final result count exceeds capacity.");
        if (contract.Task != "classify" && count > (controls?.RequestedMaxDetections ?? scores.Length))
            Invalid("Graph result count exceeds requested_max_detections.");
        float scoreThreshold = contract.Task == "classify" ? -1 : controls?.ScoreThreshold ?? contract.Data.GetProperty("scoreThreshold").GetSingle();
        for (int i = 0; i < scores.Length; i++)
        {
            if (i < count)
            {
                if (ids[i] < 0 || ids[i] >= classes || scores[i] < 0 || scores[i] > 1 || i != 0 && scores[i] > scores[i - 1])
                    Invalid("Graph result has invalid class/score/order.");
                if (scores[i] <= scoreThreshold) Invalid("An active graph result does not exceed the effective score threshold.");
            }
            else if (ids[i] != -1 || scores[i] != 0) Invalid("Graph result padding is not canonical.");
        }
        if (contract.Task == "classify")
        {
            if (count != (controls?.TopK ?? scores.Length) || ids.Take(count).Distinct().Count() != count || scores.Sum(x => (double)x) > 1.00001) Invalid("Classification Top-K probabilities/IDs are invalid.");
            return new Yolo26ClassificationResult(width, height, elapsed.Elapsed,
                Enumerable.Range(0, count).Select(i => new Yolo26Classification(ids[i], scores[i])).ToArray());
        }
        if (contract.Task == "obb")
        {
            float[] boxes = tensors["obb_boxes"].GetValues<float>();
            var results = new Yolo26OrientedBox[count];
            for (int i = 0; i < scores.Length; i++)
            {
                int j = i * 5;
                if (i >= count) { if (boxes.AsSpan(j, 5).IndexOfAnyExcept(0f) >= 0) Invalid("OBB padding must be zero."); continue; }
                if (boxes[j + 2] < boxes[j + 3] || boxes[j + 3] < 0 || boxes[j + 4] < 0 || boxes[j + 4] >= MathF.PI)
                    Invalid("OBB long-side width/angle contract mismatch.");
                results[i] = new Yolo26OrientedBox(boxes[j], boxes[j + 1], boxes[j + 2], boxes[j + 3], boxes[j + 4], scores[i], ids[i]);
            }
            return new Yolo26ObbResult(width, height, elapsed.Elapsed, results);
        }
        float[] horizontal = tensors["boxes"].GetValues<float>();
        var detections = new Yolo26Detection[count];
        for (int i = 0; i < scores.Length; i++)
        {
            int j = i * 4;
            if (i >= count) { if (horizontal.AsSpan(j, 4).IndexOfAnyExcept(0f) >= 0) Invalid("Box padding must be zero."); continue; }
            float x1 = horizontal[j], y1 = horizontal[j+1], x2 = horizontal[j+2], y2 = horizontal[j+3];
            if (x1 < 0 || y1 < 0 || x2 > width || y2 > height || x2 < x1 || y2 < y1) Invalid("Horizontal box is outside source coordinate bounds.");
            detections[i] = new Yolo26Detection(new Yolo26Box(x1, y1, x2, y2), scores[i], ids[i]);
        }
        if (contract.Task == "detect") return new Yolo26DetectionResult(width, height, elapsed.Elapsed, detections);
        if (contract.Task == "pose")
        {
            int k = contract.Data.GetProperty("keypointCount").GetInt32();
            float[] points = tensors["keypoints"].GetValues<float>();
            var results = new Yolo26Pose[count];
            for (int i = 0; i < scores.Length; i++)
            {
                if (i >= count) { if (points.AsSpan(i * k * 3, k * 3).IndexOfAnyExcept(0f) >= 0) Invalid("Keypoint padding must be zero."); continue; }
                var keypoints = new Yolo26Keypoint[k];
                for (int p = 0; p < k; p++)
                {
                    int j = (i * k + p) * 3;
                    if (points[j] < 0 || points[j] > width || points[j+1] < 0 || points[j+1] > height || points[j+2] < 0 || points[j+2] > 1) Invalid("Keypoint coordinate/confidence range is invalid.");
                    keypoints[p] = new Yolo26Keypoint(points[j], points[j+1], points[j+2]);
                }
                results[i] = new Yolo26Pose(detections[i], keypoints);
            }
            return new Yolo26PoseResult(width, height, elapsed.Elapsed, results);
        }
        if (contract.Task == "segment")
        {
            byte[] masks = tensors["masks"].GetValues<byte>();
            if (masks.Any(x => x > 1)) Invalid("Instance masks must be graph-finalized binary bytes.");
            int pixels = checked(width * height);
            if (masks.AsSpan(count * pixels).IndexOfAnyExcept((byte)0) >= 0) Invalid("Instance mask padding must be zero.");
            var results = new Yolo26Instance[count];
            for (int i = 0; i < count; i++) results[i] = new Yolo26Instance(detections[i], new Yolo26DenseMap<byte>(width, height, masks, checked(i * pixels)));
            return new Yolo26InstanceSegmentationResult(width, height, elapsed.Elapsed, results);
        }
        throw new Yolo26Exception("OutputContractMismatch", "Unknown result task.");
    }

    private static void Invalid(string message) => throw new Yolo26Exception("OutputContractMismatch", message);
}
