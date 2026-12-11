using System;
using System.Collections.Generic;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

/// <summary>Lists the seven contract tasks.</summary>
public enum Yolo26Task
{
    /// <summary>Horizontal object detection. 水平框目标检测。</summary>
    Detect,
    /// <summary>Instance segmentation. 实例分割。</summary>
    Segment,
    /// <summary>Per-pixel semantic classification. 逐像素语义分类。</summary>
    Semantic,
    /// <summary>Metric monocular depth. 米制单目深度。</summary>
    Depth,
    /// <summary>Image classification. 图像分类。</summary>
    Classify,
    /// <summary>Source-space keypoint poses. 原图空间关键点姿态。</summary>
    Pose,
    /// <summary>Oriented object detection. 旋转框目标检测。</summary>
    Obb
}

/// <summary>Contains an immutable source-space horizontal box.</summary>
public readonly record struct Yolo26Box(float X1, float Y1, float X2, float Y2);
/// <summary>Contains an immutable detection.</summary>
public readonly record struct Yolo26Detection(Yolo26Box Box, float Score, int ClassId);
/// <summary>Contains an immutable source-space keypoint.</summary>
public readonly record struct Yolo26Keypoint(float X, float Y, float Confidence);
/// <summary>Contains an immutable top-K class probability.</summary>
public readonly record struct Yolo26Classification(int ClassId, float Score);
/// <summary>Contains an immutable source-space rotated box. Width is the longer side; clockwise angle is in [0,pi).</summary>
public readonly record struct Yolo26OrientedBox(float CenterX, float CenterY, float Width, float Height, float Angle, float Score, int ClassId);

/// <summary>Owns a dense immutable map; no session buffer or writable array is exposed.</summary>
public sealed class Yolo26DenseMap<T> where T : unmanaged
{
    private readonly T[] values;
    private readonly int offset;
    internal Yolo26DenseMap(int width, int height, T[] ownedValues, int offset = 0)
    {
        if (offset < 0 || ownedValues.Length - offset < checked(width * height)) throw new ArgumentException("Dense map shape differs from payload.");
        Width = width; Height = height; values = ownedValues; this.offset = offset;
    }
    /// <summary>Gets the source image width.</summary>
    public int Width { get; }
    /// <summary>Gets the source image height.</summary>
    public int Height { get; }
    /// <summary>Gets a source-space pixel.</summary>
    public T this[int x, int y] => x < 0 || x >= Width || y < 0 || y >= Height ? throw new ArgumentOutOfRangeException(nameof(x)) : values[checked(offset + y * Width + x)];
    /// <summary>Returns an independently owned row-major copy.</summary>
    public T[] ToArray() => values.AsSpan(offset, checked(Width * Height)).ToArray();
    /// <summary>Copies all pixels into caller-owned storage.</summary>
    public void CopyTo(Span<T> destination) => values.AsSpan(offset, checked(Width * Height)).CopyTo(destination);
}

/// <summary>Contains an independently owned, synchronously completed YOLO26 result.</summary>
public abstract class Yolo26Result
{
    private protected Yolo26Result(Yolo26Task task, int width, int height, TimeSpan duration)
    { Task = task; Width = width; Height = height; InferenceDuration = duration; }
    /// <summary>Gets the task contract.</summary>
    public Yolo26Task Task { get; }
    /// <summary>Gets source image width.</summary>
    public int Width { get; }
    /// <summary>Gets source image height.</summary>
    public int Height { get; }
    /// <summary>Gets synchronous enqueue, readback and result validation duration.</summary>
    public TimeSpan InferenceDuration { get; }
}

/// <summary>Contains source-space detections.</summary>
public sealed class Yolo26DetectionResult : Yolo26Result
{
    internal Yolo26DetectionResult(int w, int h, TimeSpan duration, Yolo26Detection[] items) : base(Yolo26Task.Detect, w, h, duration) { Detections = Array.AsReadOnly(items); }
    /// <summary>Gets detections in the graph's score order.</summary>
    public IReadOnlyList<Yolo26Detection> Detections { get; }
}
/// <summary>Contains one detection and immutable instance mask.</summary>
public sealed class Yolo26Instance
{
    internal Yolo26Instance(Yolo26Detection detection, Yolo26DenseMap<byte> mask) { Detection = detection; Mask = mask; }
    /// <summary>Gets the source-space detection.</summary>
    public Yolo26Detection Detection { get; }
    /// <summary>Gets its source-size binary mask.</summary>
    public Yolo26DenseMap<byte> Mask { get; }
}
/// <summary>Contains source-space final instance masks and detections.</summary>
public sealed class Yolo26InstanceSegmentationResult : Yolo26Result
{
    internal Yolo26InstanceSegmentationResult(int w, int h, TimeSpan duration, Yolo26Instance[] items) : base(Yolo26Task.Segment, w, h, duration) { Instances = Array.AsReadOnly(items); }
    /// <summary>Gets score-ordered instances.</summary>
    public IReadOnlyList<Yolo26Instance> Instances { get; }
}
/// <summary>Contains one source-space pose.</summary>
public sealed class Yolo26Pose
{
    internal Yolo26Pose(Yolo26Detection detection, Yolo26Keypoint[] points) { Detection = detection; Keypoints = Array.AsReadOnly(points); }
    /// <summary>Gets the source-space detection.</summary>
    public Yolo26Detection Detection { get; }
    /// <summary>Gets final coordinates and confidence, in contract skeleton order.</summary>
    public IReadOnlyList<Yolo26Keypoint> Keypoints { get; }
}
/// <summary>Contains source-space poses.</summary>
public sealed class Yolo26PoseResult : Yolo26Result
{
    internal Yolo26PoseResult(int w, int h, TimeSpan duration, Yolo26Pose[] poses) : base(Yolo26Task.Pose, w, h, duration) { Poses = Array.AsReadOnly(poses); }
    /// <summary>Gets poses in score order.</summary>
    public IReadOnlyList<Yolo26Pose> Poses { get; }
}
/// <summary>Contains source-size semantic class IDs.</summary>
public sealed class Yolo26SemanticSegmentationResult : Yolo26Result
{
    internal Yolo26SemanticSegmentationResult(int w, int h, TimeSpan duration, int[] pixels) : base(Yolo26Task.Semantic, w, h, duration) { ClassMap = new Yolo26DenseMap<int>(w, h, pixels); }
    /// <summary>Gets one final class ID per source pixel.</summary>
    public Yolo26DenseMap<int> ClassMap { get; }
}
/// <summary>Contains source-size metric depth.</summary>
public sealed class Yolo26DepthResult : Yolo26Result
{
    internal Yolo26DepthResult(int w, int h, TimeSpan duration, float[] pixels, byte[]? valid) : base(Yolo26Task.Depth, w, h, duration)
    { DepthMap = new Yolo26DenseMap<float>(w, h, pixels); ValidMask = valid == null ? null : new Yolo26DenseMap<byte>(w, h, valid); }
    /// <summary>Gets depth in meters, as declared by the verified graph.</summary>
    public Yolo26DenseMap<float> DepthMap { get; }
    /// <summary>Gets the optional graph-defined validity mask.</summary>
    public Yolo26DenseMap<byte>? ValidMask { get; }
}
/// <summary>Contains final top-K probabilities.</summary>
public sealed class Yolo26ClassificationResult : Yolo26Result
{
    internal Yolo26ClassificationResult(int w, int h, TimeSpan duration, Yolo26Classification[] items) : base(Yolo26Task.Classify, w, h, duration) { Classes = Array.AsReadOnly(items); }
    /// <summary>Gets class IDs and probabilities in graph order.</summary>
    public IReadOnlyList<Yolo26Classification> Classes { get; }
}
/// <summary>Contains final source-space rotated boxes.</summary>
public sealed class Yolo26ObbResult : Yolo26Result
{
    internal Yolo26ObbResult(int w, int h, TimeSpan duration, Yolo26OrientedBox[] items) : base(Yolo26Task.Obb, w, h, duration) { Boxes = Array.AsReadOnly(items); }
    /// <summary>Gets long-side canonical boxes in score order.</summary>
    public IReadOnlyList<Yolo26OrientedBox> Boxes { get; }
}
