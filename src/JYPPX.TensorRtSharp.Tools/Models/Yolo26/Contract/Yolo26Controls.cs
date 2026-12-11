using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

// Shared by inspection, build/cache identity and both synchronous Run paths.
// These values are graph inputs; this class never filters or transforms results.
internal static class Yolo26Controls
{
    internal static void ValidateTargetProfile(JsonElement root, Yolo26OnnxInspectionOptions limits)
    {
        if (!root.GetProperty("profile").TryGetProperty("target_size", out var profile))
            throw new Yolo26InspectionException("InputShapeOutsideProfile", "Declared target_size requires profile.target_size min/opt/max values in [H,W] order.");
        var values = new[] { Read(profile, "min"), Read(profile, "opt"), Read(profile, "max") };
        for (int i = 0; i < 2; i++)
            if (values[0][i] < 1 || values[0][i] > values[1][i] || values[1][i] > values[2][i] ||
                values[2][i] > (i == 0 ? limits.MaxSourceHeight : limits.MaxSourceWidth) || values[2][i] > limits.MaxDimension)
                throw new Yolo26InspectionException("InputShapeOutsideProfile", "target_size values must be positive, bounded and min <= opt <= max.");
        var preprocess = root.GetProperty("preprocess");
        if (values[1][0] != preprocess.GetProperty("targetHeight").GetInt32() || values[1][1] != preprocess.GetProperty("targetWidth").GetInt32())
            throw new Yolo26InspectionException("InputShapeOutsideProfile", "preprocess targetHeight/targetWidth defaults must equal profile.target_size.opt.");
    }

    private static int[] Read(JsonElement profile, string selector)
    {
        if (!profile.TryGetProperty(selector, out var value) || value.ValueKind != JsonValueKind.Array || value.GetArrayLength() != 2)
            throw new Yolo26InspectionException("InputShapeOutsideProfile", "target_size " + selector + " must contain exactly two Int32 values.");
        return value.EnumerateArray().Select(x => x.GetInt32()).ToArray();
    }

    internal static (int[] Min, int[] Opt, int[] Max) IntegerProfile(Yolo26ModelContract contract, string name)
    {
        if (name == "target_size")
        {
            var profile = contract.Data.GetProperty("profile").GetProperty(name);
            return (Read(profile, "min"), Read(profile, "opt"), Read(profile, "max"));
        }
        int capacity = contract.Data.GetProperty(name == "top_k" ? "topKCapacity" : "maxDetCapacity").GetInt32();
        return (new[] { 1 }, new[] { capacity }, new[] { capacity });
    }

    internal static object[] Identity(Yolo26ModelContract contract) => contract.Inputs.Where(x => x.Name != "images").Select(input => {
        if (input.DataType == "FLOAT") return (object)new { name = input.Name, dtype = input.DataType,
            minimum = new[] { 0f }, optimum = new[] { contract.Data.GetProperty(input.Name == "score_threshold" ? "scoreThreshold" : "maskThreshold").GetSingle() }, maximum = new[] { 1f } };
        var values = IntegerProfile(contract, input.Name);
        return new { name = input.Name, dtype = input.DataType, minimum = values.Min, optimum = values.Opt, maximum = values.Max };
    }).ToArray();

    internal static Yolo26EffectiveControls Resolve(Yolo26ModelContract contract, Yolo26RunOptions? options)
    {
        // Read each caller-mutable option once before validating or uploading anything.
        int? width = options?.TargetWidth, height = options?.TargetHeight, requested = options?.RequestedMaxDetections, topK = options?.TopK;
        float? score = options?.ScoreThreshold, mask = options?.MaskThreshold;
        var declared = new HashSet<string>(contract.Inputs.Select(x => x.Name), StringComparer.Ordinal);
        void Require(string name, bool supplied)
        {
            if (supplied && !declared.Contains(name))
                throw new Yolo26Exception("OutputContractMismatch", "Run option requires graph-declared input '" + name + "'.");
        }
        Require("target_size", width.HasValue || height.HasValue);
        Require("score_threshold", score.HasValue); Require("mask_threshold", mask.HasValue);
        Require("requested_max_detections", requested.HasValue); Require("top_k", topK.HasValue);
        if (width.HasValue != height.HasValue)
            throw new Yolo26Exception("InputShapeOutsideProfile", "TargetHeight and TargetWidth must be supplied together.");
        var inputs = new List<TensorRtHostTensor>();
        float effectiveScore = score ?? (contract.Data.TryGetProperty("scoreThreshold", out var threshold) ? threshold.GetSingle() : 0);
        int effectiveRequested = requested ?? contract.Data.GetProperty("maxDetCapacity").GetInt32();
        int effectiveTopK = topK ?? contract.Data.GetProperty("topKCapacity").GetInt32();
        foreach (var input in contract.Inputs.Where(x => x.Name != "images"))
        {
            if (input.DataType == "FLOAT")
            {
                float value = input.Name == "score_threshold" ? effectiveScore : mask ?? contract.Data.GetProperty("maskThreshold").GetSingle();
                if (!float.IsFinite(value) || value < 0 || value > 1)
                    throw new Yolo26Exception("InputDataTypeMismatch", input.Name + " must be a finite probability in [0,1].");
                inputs.Add(TensorRtHostTensor.FromArray(input.Name, new[] { value }, new TensorRtDims(new[] { 1 })));
            }
            else
            {
                var profile = IntegerProfile(contract, input.Name);
                int[] values = input.Name == "target_size" ? (height.HasValue ? new[] { height.Value, width!.Value } : profile.Opt)
                    : new[] { input.Name == "top_k" ? effectiveTopK : effectiveRequested };
                for (int i = 0; i < values.Length; i++)
                    if (values[i] < profile.Min[i] || values[i] > profile.Max[i])
                        throw new Yolo26Exception("InputShapeOutsideProfile", input.Name + " lies outside its declared value Profile/capacity.");
                inputs.Add(TensorRtHostTensor.FromArray(input.Name, values, new TensorRtDims(new[] { values.Length })));
            }
        }
        return new Yolo26EffectiveControls(inputs, effectiveScore, effectiveRequested, effectiveTopK);
    }
}

internal sealed class Yolo26EffectiveControls
{
    internal Yolo26EffectiveControls(IReadOnlyList<TensorRtHostTensor> inputs, float score, int requested, int topK)
    { Inputs = inputs; ScoreThreshold = score; RequestedMaxDetections = requested; TopK = topK; }
    internal IReadOnlyList<TensorRtHostTensor> Inputs { get; }
    internal float ScoreThreshold { get; }
    internal int RequestedMaxDetections { get; }
    internal int TopK { get; }
}
