using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Threading;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

/// <summary>Identifies decoded three-channel pixel order.</summary>
public enum Yolo26PixelFormat
{
    /// <summary>Interleaved red, green, blue bytes. 交错红、绿、蓝字节。</summary>
    Rgb24,
    /// <summary>Interleaved blue, green, red bytes. 交错蓝、绿、红字节。</summary>
    Bgr24
}

/// <summary>Describes decoded Host pixels, including explicit row padding.</summary>
public readonly struct Yolo26ImageInput
{
    /// <summary>Creates a borrowed Host image description retained until Run completes.</summary>
    public Yolo26ImageInput(ReadOnlyMemory<byte> pixels, int width, int height, int rowStrideInBytes, Yolo26PixelFormat pixelFormat)
    { Pixels = pixels; Width = width; Height = height; RowStrideInBytes = rowStrideInBytes; PixelFormat = pixelFormat; }
    /// <summary>Gets the decoded byte storage.</summary>
    public ReadOnlyMemory<byte> Pixels { get; }
    /// <summary>Gets the source width.</summary>
    public int Width { get; }
    /// <summary>Gets the source height.</summary>
    public int Height { get; }
    /// <summary>Gets the byte stride between rows.</summary>
    public int RowStrideInBytes { get; }
    /// <summary>Gets declared RGB/BGR channel order.</summary>
    public Yolo26PixelFormat PixelFormat { get; }
}

/// <summary>Describes caller-owned contiguous decoded Device pixels.</summary>
public readonly struct Yolo26DeviceImageInput
{
    /// <summary>Creates a borrowed Device image description; memory and Stream remain leased through synchronous completion.</summary>
    public Yolo26DeviceImageInput(CudaMemory pixels, int width, int height, Yolo26PixelFormat pixelFormat)
    { Pixels = pixels ?? throw new ArgumentNullException(nameof(pixels)); Width = width; Height = height; PixelFormat = pixelFormat; }
    /// <summary>Gets caller-owned contiguous NHWC device memory.</summary>
    public CudaMemory Pixels { get; }
    /// <summary>Gets source width.</summary>
    public int Width { get; }
    /// <summary>Gets source height.</summary>
    public int Height { get; }
    /// <summary>Gets channel order.</summary>
    public Yolo26PixelFormat PixelFormat { get; }
}

/// <summary>Requests only controls explicitly exposed by the graph.</summary>
public sealed class Yolo26RunOptions
{
    /// <summary>Gets or sets a graph-declared target width. 获取或设置图内声明的目标宽度。</summary>
    public int? TargetWidth { get; set; }
    /// <summary>Gets or sets a graph-declared target height. 获取或设置图内声明的目标高度。</summary>
    public int? TargetHeight { get; set; }
    /// <summary>Gets or sets a graph-declared score threshold. 获取或设置图内声明的分数阈值。</summary>
    public float? ScoreThreshold { get; set; }
    /// <summary>Gets or sets a graph-declared result count limit. 获取或设置图内声明的结果数量上限。</summary>
    public int? RequestedMaxDetections { get; set; }
    /// <summary>Gets or sets a graph-declared mask threshold. 获取或设置图内声明的 Mask 阈值。</summary>
    public float? MaskThreshold { get; set; }
    /// <summary>Gets or sets a graph-declared Top-K value. 获取或设置图内声明的 Top-K。</summary>
    public int? TopK { get; set; }
}

/// <summary>Defines hard per-call input/output budgets.</summary>
public sealed class Yolo26SessionOptions
{
    /// <summary>Gets or sets output allocation budget, including alignment and growth peaks.</summary>
    public long MaxDeviceOutputBytes { get; set; } = 536870912;
    /// <summary>Gets or sets managed result payload budget.</summary>
    public long MaxHostResultBytes { get; set; } = 536870912;
    /// <summary>Gets or sets the combined decoded image and graph-declared control payload budget.</summary>
    public long MaxInputBytes { get; set; } = 12582912;
}

/// <summary>Reports a contract or completion failure with an actionable code.</summary>
public sealed class Yolo26Exception : InvalidOperationException
{
    internal Yolo26Exception(string code, string message, Exception? inner = null) : base(message, inner) { Code = code; }
    /// <summary>Gets the stable error category.</summary>
    public string Code { get; }
}

/// <summary>Runs seven full-graph tasks synchronously with independently owned final results.</summary>
public sealed partial class Yolo26Session : IDisposable
{
    private readonly object gate = new object();
    private readonly TensorRtLogger logger;
    private readonly TensorRtRuntime runtime;
    private readonly TensorRtEngine engine;
    private readonly TensorRtDynamicOutputSession session;
    private readonly long hostBudget;
    private readonly long deviceBudget;
    private readonly long inputBudget;
    private readonly int[] minimum;
    private readonly int[] maximum;
    private bool running;
    private int runThread;
    private bool disposed;

    /// <summary>Creates an independent Session from verified engine bytes produced by Yolo26EngineBuilder.</summary>
    public Yolo26Session(Yolo26EngineBuildResult built, Yolo26SessionOptions? options = null)
    {
        if (built == null) throw new ArgumentNullException(nameof(built));
        Contract = built.Contract;
        options ??= new Yolo26SessionOptions();
        hostBudget = options.MaxHostResultBytes; deviceBudget = options.MaxDeviceOutputBytes; inputBudget = options.MaxInputBytes;
        if (hostBudget <= 0 || hostBudget > int.MaxValue || deviceBudget <= 0 || inputBudget <= 0 || inputBudget > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(options));
        using JsonDocument identity = JsonDocument.Parse(built.CanonicalIdentityJson);
        minimum = identity.RootElement.GetProperty("profile").GetProperty("min").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        maximum = identity.RootElement.GetProperty("profile").GetProperty("max").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        try
        {
            runtime = new TensorRtRuntime(logger);
            engine = runtime.Deserialize(built.Cache.GetEngineBytes());
            var budgets = new Dictionary<string, long>(StringComparer.Ordinal);
            Yolo26TensorContract largest = Contract.Outputs.OrderByDescending(x => x.MaximumBytes).First();
            long reserved = 0;
            foreach (var output in Contract.Outputs.Where(x => x != largest))
            {
                long size = checked(output.MaximumBytes * 2 + 8192);
                budgets.Add(output.Name, size); reserved = checked(reserved + size);
            }
            if (reserved >= deviceBudget) throw new ArgumentOutOfRangeException(nameof(options), string.Format(CultureInfo.InvariantCulture,
                "Output budgets leave no space for the largest tensor '{0}': reservedBytes={1}, MaxDeviceOutputBytes={2}.", largest.Name, reserved, deviceBudget));
            budgets.Add(largest.Name, deviceBudget - reserved);
            session = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(deviceBudget, hostBudget, inputBudget, budgets));
        }
        catch
        {
            engine?.Dispose(); runtime?.Dispose(); logger.Dispose(); throw;
        }
    }

    /// <summary>Gets the immutable validated model contract.</summary>
    public Yolo26ModelContract Contract { get; }

    /// <summary>Gets copied output allocation snapshots from the latest completed Run or Dispose. 获取最近完成 Run 或 Dispose 的输出分配快照副本。</summary>
    /// <returns>Pointer-free diagnostics keyed by graph output name; vendor Context/Engine allocations are outside this counter. 按图输出名称索引的无指针诊断；计数不包含厂商 Context/Engine 内部分配。</returns>
    public IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> GetOutputAllocationSnapshots()
        => session.GetOutputAllocationSnapshots();

    /// <summary>Gets actual synchronous and asynchronous output allocator callback counts. 获取实际同步及异步输出分配回调次数。</summary>
    /// <returns>Copied per-output counters available after Run or Dispose. Run 或 Dispose 后可用的各输出计数副本。</returns>
    public IReadOnlyDictionary<string, TensorRtDynamicOutputCallbackCounts> GetOutputCallbackCounts()
        => session.GetOutputCallbackCounts();

    /// <summary>Uploads decoded pixels and returns only after GPU execution, D2H and contract validation complete.</summary>
    public Yolo26Result Run(Yolo26ImageInput input, Yolo26RunOptions? options = null)
    {
        Enter();
        try
        {
            var controls = Yolo26Controls.Resolve(Contract, options);
            ValidateInput(input.Width, input.Height, input.PixelFormat);
            int rowBytes = checked(input.Width * 3);
            if (input.RowStrideInBytes < rowBytes || input.Pixels.Length < checked((long)(input.Height - 1) * input.RowStrideInBytes + rowBytes))
                throw new Yolo26Exception("InputDataTypeMismatch", "Decoded pixel capacity/stride is smaller than the declared image.");
            byte[] pixels = new byte[checked(rowBytes * input.Height)];
            for (int row = 0; row < input.Height; row++) input.Pixels.Span.Slice(checked(row * input.RowStrideInBytes), rowBytes).CopyTo(pixels.AsSpan(row * rowBytes, rowBytes));
            Stopwatch elapsed = Stopwatch.StartNew();
            var inputs = new List<TensorRtHostTensor>(controls.Inputs) { TensorRtHostTensor.FromArray("images", pixels, new TensorRtDims(new[] { 1, input.Height, input.Width, 3 })) };
            var outputs = session.Run(inputs);
            return Materialize(Contract, outputs, input.Width, input.Height, elapsed, controls);
        }
        catch (Exception error) when (error is not Yolo26Exception) { throw Translate(error); }
        finally { Exit(); }
    }

    /// <summary>Borrows contiguous Device pixels and an exclusively borrowed caller Stream until complete result readback.</summary>
    public Yolo26Result Run(Yolo26DeviceImageInput input, CudaStream stream, Yolo26RunOptions? options = null)
    {
        Enter();
        try
        {
            var controls = Yolo26Controls.Resolve(Contract, options);
            ValidateInput(input.Width, input.Height, input.PixelFormat);
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            Stopwatch elapsed = Stopwatch.StartNew();
            var tensor = TensorRtDeviceTensor.FromMemory<byte>("images", input.Pixels, new TensorRtDims(new[] { 1, input.Height, input.Width, 3 }));
            var outputs = controls.Inputs.Count == 0 ? session.RunDevice(new[] { tensor }, stream) : session.RunMixed(controls.Inputs, new[] { tensor }, stream);
            return Materialize(Contract, outputs, input.Width, input.Height, elapsed, controls);
        }
        catch (Exception error) when (error is not Yolo26Exception) { throw Translate(error); }
        finally { Exit(); }
    }

    private void ValidateInput(int width, int height, Yolo26PixelFormat format)
    {
        if (width < minimum[2] || width > maximum[2] || height < minimum[1] || height > maximum[1])
            throw new Yolo26Exception("InputShapeOutsideProfile", "Image H/W lies outside the verified engine Profile.");
        string color = Contract.Data.GetProperty("pixels").GetProperty("colorOrder").GetString()!;
        if (!Enum.IsDefined(format) || (color == "RGB" ? format != Yolo26PixelFormat.Rgb24 : format != Yolo26PixelFormat.Bgr24))
            throw new Yolo26Exception("InputDataTypeMismatch", "Decoded channel order must match the graph contract; the graph owns preprocessing.");
        long inputBytes = checked((long)width * height * 3 + Contract.Inputs.Where(x => x.Name != "images").Sum(x => x.MaximumBytes));
        if (inputBytes > inputBudget) throw new Yolo26Exception("ResourceLimitExceeded", string.Format(CultureInfo.InvariantCulture,
            "Combined image/control input exceeds MaxInputBytes before upload: requiredBytes={0}, MaxInputBytes={1}, images=[1,{2},{3},3].", inputBytes, inputBudget, height, width));
        long outputBytes = 0;
        foreach (var output in Contract.Outputs)
        {
            long elements = 1;
            foreach (string dim in output.Dimensions)
                elements = checked(elements * (dim == "source_height" ? height : dim == "source_width" ? width : long.Parse(dim, CultureInfo.InvariantCulture)));
            outputBytes = checked(outputBytes + elements * (output.DataType == "UINT8" ? 1 : 4));
        }
        long minimumDeviceBytes = checked(outputBytes + Contract.Outputs.Count * 1024L);
        if (outputBytes > hostBudget || minimumDeviceBytes > deviceBudget)
            throw new Yolo26Exception("ResourceLimitExceeded", string.Format(CultureInfo.InvariantCulture,
                "Final graph output exceeds Device/Host budgets before enqueue: outputPayloadBytes={0}, MaxHostResultBytes={1}, minimumDeviceBytes={2}, MaxDeviceOutputBytes={3}, images=[1,{4},{5},3].",
                outputBytes, hostBudget, minimumDeviceBytes, deviceBudget, height, width));
    }

    private void Enter()
    {
        lock (gate)
        {
            if (disposed) throw new ObjectDisposedException(nameof(Yolo26Session));
            if (running) throw new Yolo26Exception("ExecutionAlreadyInFlight", "Use a separate Session for parallel requests.");
            running = true; runThread = Environment.CurrentManagedThreadId;
        }
    }
    private void Exit() { lock (gate) { running = false; runThread = 0; Monitor.PulseAll(gate); } }
    private static Yolo26Exception Translate(Exception error)
    {
        string code = error.Message.Contains("context mismatch", StringComparison.OrdinalIgnoreCase) || error.Message.Contains("device/context", StringComparison.OrdinalIgnoreCase) ? "DeviceContextMismatch"
            : error.Message.Contains("budget", StringComparison.OrdinalIgnoreCase) ? "ResourceLimitExceeded"
            : error is ArgumentException || error is ObjectDisposedException ? "InputDataTypeMismatch" : "ExecutionCompletionFailed";
        return new Yolo26Exception(code, error.Message, error);
    }
    /// <summary>Waits for the active Run and disposes outputs, context, engine and runtime in dependency order. Completion failures remain retryable.</summary>
    public void Dispose()
    {
        lock (gate)
        {
            if (disposed) return;
            if (running && runThread == Environment.CurrentManagedThreadId) throw new InvalidOperationException("Cannot dispose from inside the active Run.");
            while (running) Monitor.Wait(gate);
            session.Dispose(); engine.Dispose(); runtime.Dispose(); logger.Dispose(); disposed = true;
        }
    }
}
