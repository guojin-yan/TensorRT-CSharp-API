using System;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Classification output for the ten MNIST logits.
/// 十个 MNIST logits 的分类结果。
/// </summary>
public sealed class MnistClassification
{
    /// <summary>Creates mnist classification from the supplied values.</summary>
    public MnistClassification(float[] probabilities, int predictedDigit, float confidence)
    {
        Probabilities = probabilities ?? throw new ArgumentNullException(nameof(probabilities));
        PredictedDigit = predictedDigit;
        Confidence = confidence;
    }

    /// <summary>Gets probabilities.</summary>
    public float[] Probabilities { get; }

    /// <summary>Gets predicted digit.</summary>
    public int PredictedDigit { get; }

    /// <summary>Gets confidence.</summary>
    public float Confidence { get; }
}
