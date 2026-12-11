using System;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// One binary PGM image used by the TensorRT MNIST sample.
/// TensorRT MNIST 样例使用的一张二进制 PGM 图像。
/// </summary>
public sealed class MnistPgmImage
{
    /// <summary>Creates mnist pgm image from the supplied values.</summary>
    public MnistPgmImage(int width, int height, int maxValue, byte[] pixels)
    {
        Width = width;
        Height = height;
        MaxValue = maxValue;
        Pixels = pixels ?? throw new ArgumentNullException(nameof(pixels));
    }

    /// <summary>Gets width.</summary>
    public int Width { get; }

    /// <summary>Gets height.</summary>
    public int Height { get; }

    /// <summary>Gets max value.</summary>
    public int MaxValue { get; }

    /// <summary>Gets pixels.</summary>
    public byte[] Pixels { get; }
}
