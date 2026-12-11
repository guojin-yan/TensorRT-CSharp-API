using System.Diagnostics;
using System.Text.Json;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

// These tests exercise final-tensor validation, independently of any model accuracy claim.
public sealed class Yolo26ResultValidationTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(99)]
    [InlineData(100)]
    public void SparseCountsAcceptZeroOneAndCapacity(int count)
    {
        var tensors = Sparse("detect", count, 100);
        var result = Assert.IsType<Yolo26DetectionResult>(Read("detect", tensors));
        Assert.Equal(count, result.Detections.Count);
        if (count != 0) Assert.Equal(MathF.BitIncrement(.25f), result.Detections[0].Score);
    }

    [Theory]
    [InlineData(.24999999f)]
    [InlineData(.25f)]
    public void AnActiveScoreMustExceedTheGraphThreshold(float score)
    {
        var tensors = Sparse("detect");
        tensors["scores"] = Tensor("scores", new[] { score, 0f }, 1, 2);
        Reject("detect", tensors);
    }

    [Theory]
    [InlineData("nan", "NonFiniteOutput")]
    [InlineData("infinity", "NonFiniteOutput")]
    [InlineData("negative-count", "OutputContractMismatch")]
    [InlineData("over-capacity", "OutputContractMismatch")]
    [InlineData("class", "OutputContractMismatch")]
    [InlineData("score-order", "OutputContractMismatch")]
    [InlineData("score-padding", "OutputContractMismatch")]
    [InlineData("class-padding", "OutputContractMismatch")]
    [InlineData("box-padding", "OutputContractMismatch")]
    [InlineData("box-bounds", "OutputContractMismatch")]
    public void DetectionRejectsCorruptFinalTensors(string fault, string code)
    {
        var t = Sparse("detect");
        switch (fault)
        {
            case "nan": t["scores"] = Tensor("scores", new[] { float.NaN, 0f }, 1, 2); break;
            case "infinity": t["boxes"] = Tensor("boxes", new[] { 0f, 0, float.PositiveInfinity, 2, 0, 0, 0, 0 }, 1, 2, 4); break;
            case "negative-count": t["num_detections"] = Tensor("num_detections", new[] { -1 }, 1); break;
            case "over-capacity": t["num_detections"] = Tensor("num_detections", new[] { 3 }, 1); break;
            case "class": t["class_ids"] = Tensor("class_ids", new[] { 3, -1 }, 1, 2); break;
            case "score-order": t = Sparse("detect", 2); t["scores"] = Tensor("scores", new[] { .5f, .75f }, 1, 2); break;
            case "score-padding": t["scores"] = Tensor("scores", new[] { .5f, .01f }, 1, 2); break;
            case "class-padding": t["class_ids"] = Tensor("class_ids", new[] { 1, 0 }, 1, 2); break;
            case "box-padding": t["boxes"] = Tensor("boxes", new[] { 0f, 0, 2, 2, 1, 0, 0, 0 }, 1, 2, 4); break;
            case "box-bounds": t["boxes"] = Tensor("boxes", new[] { 0f, 0, 3, 2, 0, 0, 0, 0 }, 1, 2, 4); break;
        }
        Reject("detect", t, code);
    }

    [Theory]
    [InlineData("dtype")]
    [InlineData("shape")]
    [InlineData("missing")]
    public void FinalTensorMetadataMustMatchBeforeReading(string fault)
    {
        var tensors = Sparse("detect");
        var contract = Contract("detect", tensors);
        if (fault == "dtype") tensors["scores"] = Tensor("scores", new[] { 1, 0 }, 1, 2);
        if (fault == "shape") tensors["scores"] = Tensor("scores", new[] { .5f, 0f }, 2);
        if (fault == "missing") tensors.Remove("scores");
        Assert.Equal("OutputContractMismatch", Assert.Throws<Yolo26Exception>(() =>
            Yolo26Session.Materialize(contract, tensors, 2, 2, Stopwatch.StartNew())).Code);
    }

    [Theory]
    [InlineData("mask-values")]
    [InlineData("mask-padding")]
    public void InstanceMasksMustBeBinaryAndPaddingMustBeZero(string fault)
    {
        var tensors = Sparse("segment");
        byte[] masks = new byte[8];
        masks[fault == "mask-values" ? 0 : 4] = fault == "mask-values" ? (byte)2 : (byte)1;
        tensors["masks"] = Tensor("masks", masks, 1, 2, 2, 2);
        Reject("segment", tensors);
    }

    [Theory]
    [InlineData("range")]
    [InlineData("confidence")]
    [InlineData("padding")]
    public void KeypointsRespectCoordinatesConfidenceAndPadding(string fault)
    {
        var tensors = Sparse("pose");
        float[] points = new float[6];
        if (fault == "range") points[0] = 3;
        if (fault == "confidence") points[2] = 1.1f;
        if (fault == "padding") points[3] = 1;
        tensors["keypoints"] = Tensor("keypoints", points, 1, 2, 1, 3);
        Reject("pose", tensors);
    }

    [Theory]
    [InlineData("long-side")]
    [InlineData("angle")]
    [InlineData("padding")]
    public void OrientedBoxesRespectLongSideAngleAndPadding(string fault)
    {
        var tensors = Sparse("obb");
        float[] boxes = { 1, 1, 2, 1, 0, 0, 0, 0, 0, 0 };
        if (fault == "long-side") boxes[2] = .5f;
        if (fault == "angle") boxes[4] = MathF.PI;
        if (fault == "padding") boxes[5] = 1;
        tensors["obb_boxes"] = Tensor("obb_boxes", boxes, 1, 2, 5);
        Reject("obb", tensors);
    }

    [Fact]
    public void SemanticIgnoreIndexIsAllowedButUnknownClassesAreRejected()
    {
        var tensors = new Dictionary<string, TensorRtHostTensor> { ["class_map"] = Tensor("class_map", new[] { 0, 1, -1, 2 }, 1, 2, 2) };
        Assert.IsType<Yolo26SemanticSegmentationResult>(Read("semantic", tensors));
        tensors["class_map"] = Tensor("class_map", new[] { 0, 1, -1, 3 }, 1, 2, 2);
        Reject("semantic", tensors);
    }

    [Theory]
    [InlineData("nonpositive")]
    [InlineData("mask")]
    [InlineData("nan")]
    public void MetricDepthRequiresFinitePositiveValidPixelsAndBinaryMask(string fault)
    {
        float[] values = { 1, 2, 3, 4 };
        byte[] mask = { 1, 1, 1, 1 };
        if (fault == "nonpositive") values[0] = 0;
        if (fault == "mask") mask[0] = 2;
        if (fault == "nan") { values[0] = float.NaN; mask[0] = 0; }
        var tensors = new Dictionary<string, TensorRtHostTensor> { ["depth_map"] = Tensor("depth_map", values, 1, 2, 2), ["valid_mask"] = Tensor("valid_mask", mask, 1, 2, 2) };
        Reject("depth", tensors, fault == "nan" ? "NonFiniteOutput" : "OutputContractMismatch");
    }

    [Theory]
    [InlineData("duplicates")]
    [InlineData("probability")]
    [InlineData("count")]
    public void ClassificationRequiresDistinctIdsProbabilitiesAndFullTopK(string fault)
    {
        var tensors = new Dictionary<string, TensorRtHostTensor> {
            ["scores"] = Tensor("scores", fault == "probability" ? new[] { .8f, .7f } : new[] { .6f, .3f }, 1, 2),
            ["class_ids"] = Tensor("class_ids", fault == "duplicates" ? new[] { 1, 1 } : new[] { 1, 0 }, 1, 2),
            ["topk_count"] = Tensor("topk_count", new[] { fault == "count" ? 1 : 2 }, 1) };
        Reject("classify", tensors);
    }

    private static Yolo26Result Read(string task, Dictionary<string, TensorRtHostTensor> tensors)
        => Yolo26Session.Materialize(Contract(task, tensors), tensors, 2, 2, Stopwatch.StartNew());

    [Fact]
    public void SparseResultsMustRespectTheEffectiveThresholdAndRequestedCount()
    {
        var tensors = Sparse("detect", 2);
        var contract = Contract("detect", tensors);
        var tooMany = new Yolo26EffectiveControls(Array.Empty<TensorRtHostTensor>(), .25f, 1, 1);
        var belowThreshold = new Yolo26EffectiveControls(Array.Empty<TensorRtHostTensor>(), .5f, 2, 1);
        foreach (var controls in new[] { tooMany, belowThreshold })
            Assert.Equal("OutputContractMismatch", Assert.Throws<Yolo26Exception>(() => Yolo26Session.Materialize(contract, tensors, 2, 2, Stopwatch.StartNew(), controls)).Code);
        var permitted = new Yolo26EffectiveControls(Array.Empty<TensorRtHostTensor>(), .1f, 2, 1);
        Assert.Equal(2, Assert.IsType<Yolo26DetectionResult>(Yolo26Session.Materialize(contract, tensors, 2, 2, Stopwatch.StartNew(), permitted)).Detections.Count);
    }

    [Fact]
    public void VariableTopKRequiresExactActiveCountDistinctIdsAndCanonicalPadding()
    {
        var tensors = new Dictionary<string, TensorRtHostTensor> {
            ["scores"] = Tensor("scores", new[] { .6f, 0f, 0f }, 1, 3),
            ["class_ids"] = Tensor("class_ids", new[] { 1, -1, -1 }, 1, 3),
            ["topk_count"] = Tensor("topk_count", new[] { 1 }, 1) };
        var contract = Contract("classify", tensors);
        var controls = new Yolo26EffectiveControls(Array.Empty<TensorRtHostTensor>(), 0, 1, 1);
        Assert.Single(Assert.IsType<Yolo26ClassificationResult>(Yolo26Session.Materialize(contract, tensors, 2, 2, Stopwatch.StartNew(), controls)).Classes);
        var wrongCount = new Yolo26EffectiveControls(Array.Empty<TensorRtHostTensor>(), 0, 1, 2);
        Assert.Throws<Yolo26Exception>(() => Yolo26Session.Materialize(contract, tensors, 2, 2, Stopwatch.StartNew(), wrongCount));
        tensors["scores"] = Tensor("scores", new[] { .6f, 0f, .1f }, 1, 3);
        Assert.Throws<Yolo26Exception>(() => Yolo26Session.Materialize(contract, tensors, 2, 2, Stopwatch.StartNew(), controls));
    }

    private static void Reject(string task, Dictionary<string, TensorRtHostTensor> tensors, string code = "OutputContractMismatch")
        => Assert.Equal(code, Assert.Throws<Yolo26Exception>(() => Read(task, tensors)).Code);

    private static TensorRtHostTensor Tensor<T>(string name, T[] values, params int[] shape) where T : unmanaged
        => TensorRtHostTensor.FromArray(name, values, new TensorRtDims(shape));

    private static Dictionary<string, TensorRtHostTensor> Sparse(string task, int count = 1, int capacity = 2)
    {
        var scores = new float[capacity]; var ids = Enumerable.Repeat(-1, capacity).ToArray();
        for (int i = 0; i < count; i++) { scores[i] = MathF.BitIncrement(.25f); ids[i] = 1; }
        var tensors = new Dictionary<string, TensorRtHostTensor> {
            ["num_detections"] = Tensor("num_detections", new[] { count }, 1),
            ["scores"] = Tensor("scores", scores, 1, capacity), ["class_ids"] = Tensor("class_ids", ids, 1, capacity) };
        if (task == "obb") tensors["obb_boxes"] = Tensor("obb_boxes", new float[capacity * 5], 1, capacity, 5);
        else tensors["boxes"] = Tensor("boxes", new float[capacity * 4], 1, capacity, 4);
        if (task == "segment") tensors["masks"] = Tensor("masks", new byte[capacity * 4], 1, capacity, 2, 2);
        if (task == "pose") tensors["keypoints"] = Tensor("keypoints", new float[capacity * 3], 1, capacity, 1, 3);
        return tensors;
    }

    private static Yolo26ModelContract Contract(string task, Dictionary<string, TensorRtHostTensor> tensors)
    {
        using var data = JsonDocument.Parse("{\"classCount\":3,\"keypointCount\":1,\"scoreThreshold\":0.25,\"semantic\":{\"ignoreIndex\":-1}}");
        var outputs = tensors.Select(pair => new Yolo26TensorContract(pair.Key,
            pair.Value.DataType == TensorRtDataType.UInt8 ? "UINT8" : pair.Value.DataType == TensorRtDataType.Int32 ? "INT32" : "FLOAT",
            pair.Value.Shape.Values.Select(x => x.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray(), pair.Value.SizeInBytes)).ToList();
        int[] shape = { 1, 2, 2, 3 };
        return new Yolo26ModelContract(task, data.RootElement.GetRawText(), "", data.RootElement, new(), outputs, shape, shape, shape);
    }
}
