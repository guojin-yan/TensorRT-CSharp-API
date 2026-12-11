using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Threading;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Internal.Handles;
using JYPPX.TensorRtSharp.Internal.Interop;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp;

/// <summary>A synchronous host/device input session with native-owned dynamic outputs. 支持主机与 Device 输入以及原生动态输出的同步 Session。</summary>
/// <remarks>
/// Run completes enqueue and D2H before returning independent managed arrays. Concurrent Run fails; Dispose waits for Run.
/// Run 返回前完成 Enqueue 和 D2H，返回独立托管数组；并发 Run 失败，Dispose 等待当前 Run。
/// Requires TensorRT 10 and a Bridge with the 4.0.1 dynamic readback ABI. Borrowed inputs and streams are leased through synchronous completion.
/// 需要 TensorRT 10 及具备 4.0.1 动态读回 ABI 的 Bridge；借用输入与 Stream 由租约保护至同步完成。
/// </remarks>
public sealed class TensorRtDynamicOutputSession : IDisposable
{
    private readonly object _gate = new object();
    private readonly Dictionary<string, TensorRtOutputAllocatorCallbackOwner> _owners = new Dictionary<string, TensorRtOutputAllocatorCallbackOwner>(StringComparer.Ordinal);
    private readonly Dictionary<string, TensorRtEngineTensorBinding> _tensors = new Dictionary<string, TensorRtEngineTensorBinding>(StringComparer.Ordinal);
    private readonly Dictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> _snapshots = new Dictionary<string, TensorRtOutputAllocatorRuntimeSnapshot>(StringComparer.Ordinal);
    private readonly Dictionary<string, TensorRtDynamicOutputCallbackCounts> _callbackCounts = new Dictionary<string, TensorRtDynamicOutputCallbackCounts>(StringComparer.Ordinal);
    private readonly Dictionary<string, HostShapeInput> _hostShapeInputs = new Dictionary<string, HostShapeInput>(StringComparer.Ordinal);
    private readonly TensorRtDynamicOutputSessionOptions _options;
    private TensorRtExecutionContext? _context;
    private TensorRtInferenceBindings? _bindings;
    private CudaStream? _stream;
    private SafeTensorRtObjectHandleLease? _engineLease;
    private bool _initialized;
    private bool _disposed;
    private bool _faulted;
    private int _running;
    private int _runThread;
    private CudaStream? _failedRunStream;
    private TensorRtAuxiliaryStreamHandleLease? _failedStreamLease;
    private List<TensorRtDeviceMemoryHandleLease>? _failedMemoryLeases;

    /// <summary>Creates a session that borrows the engine lifetime and owns its context, stream, and tensor buffers. 借用引擎生命周期并拥有 Context、Stream 和张量缓冲。</summary>
    /// <param name="engine">The engine created in the current CUDA device/context. 在当前 CUDA Device/Context 创建的引擎。</param>
    /// <param name="options">Optional immutable resource limits. 可选不可变资源上限。</param>
    public TensorRtDynamicOutputSession(TensorRtEngine engine, TensorRtDynamicOutputSessionOptions? options = null)
    {
        if (engine == null) throw new ArgumentNullException(nameof(engine));
        if (engine.Line != TensorRtApiLine.TensorRt10) throw new NotSupportedException("Dynamic output sessions currently require TensorRT 10.");
        if (engine.IOTensorCount <= 0 || engine.IOTensorCount > 128) throw new NotSupportedException("Session tensor count must be in [1,128].");
        _options = options ?? new TensorRtDynamicOutputSessionOptions();
        try
        {
            _engineLease = SafeTensorRtObjectHandleLease.Create(engine.Handle);
            _stream = new CudaStream();
            DeviceOrdinal = CudaDevice.Current;
            _context = engine.CreateExecutionContext();
            _bindings = new TensorRtInferenceBindings(engine, _context);
            var outputNames = new List<string>();
            int inputCount = 0;
            foreach (TensorRtEngineTensorBinding tensor in _bindings.Report.Tensors)
            {
                ValidateTensor(tensor);
                _tensors.Add(tensor.Name, tensor);
                if (tensor.Location == TensorRtTensorLocation.Host)
                {
                    int count = TensorRtHostTensor.CountElements(tensor.EngineShape, allowZero: false);
                    long[] minimum = ProfileValues(engine, tensor.Name, TensorRtOptimizationProfileSelector.Min, count);
                    long[] maximum = ProfileValues(engine, tensor.Name, TensorRtOptimizationProfileSelector.Max, count);
                    if (minimum.Length != count || maximum.Length != count)
                        throw new NotSupportedException($"Host shape input '{tensor.Name}' requires complete profile value bounds.");
                    for (int i = 0; i < count; i++)
                        if (minimum[i] > maximum[i]) throw new NotSupportedException($"Host shape input '{tensor.Name}' has invalid profile value bounds.");
                    _hostShapeInputs.Add(tensor.Name, new HostShapeInput(minimum, maximum));
                }
                if (tensor.IOMode == TensorRtIOMode.Output) outputNames.Add(tensor.Name);
                else if (tensor.IOMode == TensorRtIOMode.Input) inputCount++;
                else throw new NotSupportedException("Session tensors must have explicit input/output modes.");
            }
            if (inputCount == 0 || inputCount > 64) throw new NotSupportedException("Session input count must be in [1,64].");
            Dictionary<string, long> budgets = _options.ResolveBudgets(outputNames);
            foreach (string name in outputNames)
            {
                var owner = new TensorRtOutputAllocatorCallbackOwner(engine.Line, static request => true);
                _owners.Add(name, owner);
                NativeBridgeApi.ConfigureDynamicReadback(owner.NativeHandle, budgets[name]);
                _context.SetOutputAllocator(name, owner);
            }
            NativeBridgeApi.ValidateDynamicReadbackStream(FirstOwner().NativeHandle, _stream);
            NativeBridgeApi.GetDynamicCallbackCounts(FirstOwner().NativeHandle);
            _initialized = true;
        }
        catch (EntryPointNotFoundException exception)
        {
            ReleaseResources(switchContext: false);
            throw new NotSupportedException("Dynamic output sessions require a matching Bridge with the 4.0.1 dynamic readback ABI; existing 4.0.0 APIs remain available.", exception);
        }
        catch
        {
            ReleaseResources(switchContext: false);
            throw;
        }
    }

    /// <summary>Gets the CUDA device captured at session creation. 获取创建 Session 时捕获的 CUDA 设备。</summary>
    public int DeviceOrdinal { get; }
    /// <summary>Gets whether a synchronous Run is currently active. 获取是否存在正在执行的同步 Run。</summary>
    public bool IsRunning => Volatile.Read(ref _running) != 0;
    /// <summary>Gets whether disposal completed or was requested after the active Run. 获取活动 Run 完成后是否已请求或完成释放。</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed);

    /// <summary>Gets copied native allocation diagnostics from the latest completed operation, including disposal. 获取最近完成操作及释放后的原生分配诊断副本。</summary>
    /// <returns>Pointer-free snapshots keyed by output name. 按输出名称索引的无指针快照。</returns>
    public IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> GetOutputAllocationSnapshots()
    {
        lock (_gate) return new ReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot>(
            new Dictionary<string, TensorRtOutputAllocatorRuntimeSnapshot>(_snapshots, StringComparer.Ordinal));
    }

    /// <summary>Gets copied counts for actual synchronous and asynchronous allocator methods. 获取实际同步及异步 allocator 方法调用次数副本。</summary>
    /// <returns>Counts keyed by output name, available after Run or Dispose. 按输出名称索引、Run 或 Dispose 后可读的次数。</returns>
    public IReadOnlyDictionary<string, TensorRtDynamicOutputCallbackCounts> GetOutputCallbackCounts()
    {
        lock (_gate) return new ReadOnlyDictionary<string, TensorRtDynamicOutputCallbackCounts>(
            new Dictionary<string, TensorRtDynamicOutputCallbackCounts>(_callbackCounts, StringComparer.Ordinal));
    }

    /// <summary>Runs all named host inputs and synchronously reads every output using its notified shape. 提交全部命名主机输入，并按通知 Shape 同步读回所有输出。</summary>
    /// <param name="inputs">Complete named UInt8, Int32, or Float32 inputs, retained and unmodified until return. 保持有效且不变直至返回的完整命名输入。</param>
    /// <returns>Independent managed output tensors whose arrays survive later runs and session disposal. 独立托管输出张量，数组在后续运行及 Session 释放后仍有效。</returns>
    public IReadOnlyDictionary<string, TensorRtHostTensor> Run(IReadOnlyList<TensorRtHostTensor> inputs)
        => Run(inputs, null);

    /// <summary>Runs named host inputs on a caller stream and waits for execution and readback. 在调用方 Stream 上运行命名主机输入，并等待执行及读回。</summary>
    /// <param name="inputs">Complete named host inputs retained through return. 保持有效至返回的完整命名主机输入。</param>
    /// <param name="stream">Optional borrowed stream in the session CUDA context; null uses the private stream. 同 Session Context 的可选借用 Stream，null 使用私有 Stream。</param>
    /// <returns>Independent managed output tensors. 独立托管输出张量。</returns>
    /// <remarks>The caller must not submit concurrent work or change capture state on this stream during Run. Run 期间调用方不得在此 Stream 并发提交工作或改变图捕获状态。</remarks>
    public IReadOnlyDictionary<string, TensorRtHostTensor> Run(IReadOnlyList<TensorRtHostTensor> inputs, CudaStream? stream)
        => RunCore(inputs, null, stream);

    /// <summary>Runs named caller-owned device inputs synchronously, leasing allocations and stream until readback completes. 同步运行命名调用方 Device 输入，分配及 Stream 租约保护至读回完成。</summary>
    /// <param name="inputs">Complete typed device inputs in the session CUDA device/context. 同 Session CUDA Device/Context 的完整类型化 Device 输入。</param>
    /// <param name="stream">Optional borrowed stream; queued producers on this stream complete before inference. 可选借用 Stream，其上已提交的数据生产在推理前完成。</param>
    /// <returns>Independent managed output tensors. 独立托管输出张量。</returns>
    /// <remarks>Inputs produced on other streams require caller synchronization first. Concurrent input mutation, stream submission or capture-state changes are unsupported. 其他 Stream 生产的输入须由调用方先同步，不支持并发修改输入、提交 Stream 工作或改变图捕获状态。</remarks>
    public IReadOnlyDictionary<string, TensorRtHostTensor> RunDevice(IReadOnlyList<TensorRtDeviceTensor> inputs, CudaStream? stream = null)
        => RunCore(null, inputs ?? throw new ArgumentNullException(nameof(inputs)), stream);

    /// <summary>Combines named Host inputs with borrowed Device inputs and waits for execution and readback. 组合命名 Host 输入与借用 Device 输入，等待执行及读回完成。</summary>
    /// <param name="hostInputs">Typed arrays retained until Run returns; their payloads are uploaded. 保持有效至 Run 返回的类型化数组，其载荷会上传。</param>
    /// <param name="deviceInputs">Caller-owned Device inputs leased until completion. 租用至完成的调用方 Device 输入。</param>
    /// <param name="stream">Optional caller Stream borrowed exclusively through completion. 可选调用方 Stream，独占借用至完成。</param>
    /// <returns>Independent named Host outputs. 独立的命名 Host 输出。</returns>
    /// <remarks>
    /// Each engine input must appear exactly once across both lists. The combined payload shares MaxInputBytes.
    /// Int32 Host shape-inference inputs use private pinned storage and must be submitted in hostInputs within their profile value bounds.
    /// Queued producers on the caller Stream complete before Host upload; other Streams require caller synchronization. Do not mutate inputs or submit concurrent work on the borrowed Stream.
    /// 所有引擎输入须在两个列表中合计恰好出现一次，合计载荷受 MaxInputBytes 限制。
    /// Int32 Host Shape 输入使用私有锁页缓冲，须经 hostInputs 提交且值位于 Profile 范围内。
    /// 调用方 Stream 上的已排队生产在 Host 上传前完成；其他 Stream 须由调用方同步。借用期间不得修改输入或并发提交 Stream 工作。
    /// </remarks>
    public IReadOnlyDictionary<string, TensorRtHostTensor> RunMixed(IReadOnlyList<TensorRtHostTensor> hostInputs,
        IReadOnlyList<TensorRtDeviceTensor> deviceInputs, CudaStream? stream = null)
        => RunCore(hostInputs ?? throw new ArgumentNullException(nameof(hostInputs)),
            deviceInputs ?? throw new ArgumentNullException(nameof(deviceInputs)), stream);

    private IReadOnlyDictionary<string, TensorRtHostTensor> RunCore(IReadOnlyList<TensorRtHostTensor>? hostInputs,
        IReadOnlyList<TensorRtDeviceTensor>? deviceInputs, CudaStream? callerStream)
    {
        if (!Monitor.TryEnter(_gate)) throw new InvalidOperationException("Concurrent Run is not supported on one dynamic-output session.");
        try
        {
            if (_disposed) throw new ObjectDisposedException(nameof(TensorRtDynamicOutputSession));
            if (_faulted) throw new InvalidOperationException("The session is faulted; dispose it and create a new session.");
            if (_running != 0) throw new InvalidOperationException("Reentrant Run is not supported.");
            ValidateInputs(hostInputs, deviceInputs);
            CudaStream executionStream = callerStream ?? _stream!;
            TensorRtAuxiliaryStreamHandleLease streamLease = TensorRtAuxiliaryStreamHandleLease.Create(new[] { executionStream.Handle });
            var memoryLeases = new List<TensorRtDeviceMemoryHandleLease>();
            bool workMayBeInFlight = false;
            try
            {
                if (deviceInputs != null)
                    foreach (TensorRtDeviceTensor input in deviceInputs)
                        memoryLeases.Add(TensorRtDeviceMemoryHandleLease.Create(input.Memory.Handle, input.Memory.SizeInBytes));
                // Affinity checks happen before uploading or changing input shapes.
                TensorRtOutputAllocatorCallbackOwner firstOwner = FirstOwner();
                NativeBridgeApi.ValidateDynamicReadbackStream(firstOwner.NativeHandle, executionStream);
                if (deviceInputs != null)
                    foreach (TensorRtDeviceTensor input in deviceInputs) NativeBridgeApi.ValidateDynamicReadbackInput(firstOwner.NativeHandle, input);
                foreach (TensorRtOutputAllocatorCallbackOwner owner in _owners.Values)
                    NativeBridgeApi.BeginDynamicReadback(owner.NativeHandle, executionStream);
                Volatile.Write(ref _running, 1);
                Volatile.Write(ref _runThread, Thread.CurrentThread.ManagedThreadId);
                try
                {
                    if (hostInputs != null)
                    {
                        if (callerStream != null && hostInputs.Count != 0) executionStream.Synchronize();
                        foreach (TensorRtHostTensor input in hostInputs)
                        {
                            if (_hostShapeInputs.TryGetValue(input.Name, out HostShapeInput? shapeInput))
                            {
                                if (shapeInput.Memory == null) shapeInput.Memory = new CudaPinnedMemory(checked((int)input.SizeInBytes));
                                Marshal.Copy(input.GetValues<int>(), 0, shapeInput.Memory.Pointer, input.ElementCount);
                                NativeBridgeApi.SetHostShapeInput(_context!.Handle, input.Name, shapeInput.Memory, input.ElementCount);
                            }
                            else input.Upload(_bindings!);
                        }
                    }
                    if (deviceInputs != null) foreach (TensorRtDeviceTensor input in deviceInputs)
                    {
                        TensorRtEngineTensorBinding tensor = _tensors[input.Name];
                        foreach (int dimension in tensor.EngineShape.Values)
                            if (dimension < 0) { _context!.SetInputShape(input.Name, input.Shape); break; }
                        _bindings!.AttachBorrowedInput(tensor, input.Memory, input.Shape, checked((int)input.SizeInBytes));
                    }
                    _bindings!.BindAll();
                    workMayBeInFlight = true;
                    _context!.EnqueueAsync(executionStream);
                    NativeBridgeApi.CompleteDynamicReadback(firstOwner.NativeHandle);
                    workMayBeInFlight = false;
                    var shapes = new Dictionary<string, TensorRtDims>(StringComparer.Ordinal);
                    var generations = new Dictionary<string, ulong>(StringComparer.Ordinal);
                    long hostBytes = 0;
                    foreach (KeyValuePair<string, TensorRtOutputAllocatorCallbackOwner> pair in _owners)
                    {
                        TensorRtDims shape = NativeBridgeApi.GetDynamicReadbackShape(pair.Value.NativeHandle, out ulong generation);
                        int count = TensorRtHostTensor.CountElements(shape, allowZero: true);
                        hostBytes = checked(hostBytes + (long)count * (_tensors[pair.Key].DataType == TensorRtDataType.UInt8 ? 1 : 4));
                        if (hostBytes > _options.MaxHostOutputBytes) throw new InvalidOperationException(string.Format(CultureInfo.InvariantCulture,
                            "Host output budget exceeded before allocating result arrays: requiredAtLeastBytes={0}, MaxHostOutputBytes={1}, tensor='{2}'.",
                            hostBytes, _options.MaxHostOutputBytes, pair.Key));
                        shapes.Add(pair.Key, shape);
                        generations.Add(pair.Key, generation);
                    }
                    var results = new Dictionary<string, TensorRtHostTensor>(StringComparer.Ordinal);
                    foreach (KeyValuePair<string, TensorRtOutputAllocatorCallbackOwner> pair in _owners)
                    {
                        TensorRtDims shape = shapes[pair.Key];
                        int count = TensorRtHostTensor.CountElements(shape, allowZero: true);
                        TensorRtDataType type = _tensors[pair.Key].DataType;
                        Array values;
                        switch (type)
                        {
                            case TensorRtDataType.Float: values = Read<float>(pair.Value, generations[pair.Key], count); break;
                            case TensorRtDataType.Int32: values = Read<int>(pair.Value, generations[pair.Key], count); break;
                            case TensorRtDataType.UInt8: values = Read<byte>(pair.Value, generations[pair.Key], count); break;
                            default: throw new NotSupportedException("Unsupported typed output.");
                        }
                        results.Add(pair.Key, TensorRtHostTensor.Output(pair.Key, values, shape, type));
                    }
                    CaptureSnapshots();
                    return new ReadOnlyDictionary<string, TensorRtHostTensor>(results);
                }
                catch (Exception exception)
                {
                    _faulted = true;
                    try { NativeBridgeApi.CompleteDynamicReadback(firstOwner.NativeHandle); workMayBeInFlight = false; }
                    catch { /* Preserve resources until Dispose can establish completion. */ }
                    CaptureSnapshots();
                    string diagnostics = string.Empty;
                    foreach (TensorRtOutputAllocatorRuntimeSnapshot snapshot in _snapshots.Values) diagnostics += snapshot.Diagnostic + " ";
                    throw new InvalidOperationException("Synchronous dynamic inference failed; session is faulted. " + exception.Message + " " + diagnostics, exception);
                }
                finally
                {
                    Volatile.Write(ref _runThread, 0);
                    Volatile.Write(ref _running, 0);
                }
            }
            finally
            {
                _bindings?.ForgetBorrowedInputs();
                if (workMayBeInFlight)
                {
                    _failedRunStream = executionStream;
                    _failedStreamLease = streamLease;
                    _failedMemoryLeases = memoryLeases;
                }
                else
                {
                    for (int i = memoryLeases.Count - 1; i >= 0; --i) memoryLeases[i].Dispose();
                    streamLease.Dispose();
                }
            }
        }
        finally { Monitor.Exit(_gate); }
    }

    /// <summary>Waits for active Run, then releases private context, allocations, stream and engine lease. 等待活动 Run 后释放私有 Context、分配、Stream 和引擎租约。</summary>
    public void Dispose()
    {
        if (IsRunning && Volatile.Read(ref _runThread) == Thread.CurrentThread.ManagedThreadId)
            throw new InvalidOperationException("Dispose cannot run reentrantly inside this session's Run.");
        lock (_gate)
        {
            if (_disposed) return;
            ReleaseResources(switchContext: _initialized);
            _disposed = true;
        }
        GC.SuppressFinalize(this);
    }

    /// <summary>Attempts to release an undisposed session in its captured CUDA context. 尝试在捕获的 CUDA Context 中释放未显式释放的 Session。</summary>
    ~TensorRtDynamicOutputSession()
    {
        if (!_initialized) return;
        try { Dispose(); } catch { /* SafeHandle owners retain failed native resources rather than expose freed output memory. */ }
    }

    private static T[] Read<T>(TensorRtOutputAllocatorCallbackOwner owner, ulong generation, int count) where T : unmanaged
    {
        var values = new T[count];
        NativeBridgeApi.CopyDynamicReadback(owner.NativeHandle, generation, values);
        return values;
    }

    private void ValidateInputs(IReadOnlyList<TensorRtHostTensor>? hostInputs, IReadOnlyList<TensorRtDeviceTensor>? deviceInputs)
    {
        if (hostInputs == null && deviceInputs == null) throw new ArgumentNullException("inputs");
        var names = new HashSet<string>(StringComparer.Ordinal);
        long bytes = 0;
        if (hostInputs != null) foreach (TensorRtHostTensor input in hostInputs)
        {
            if (input == null || !names.Add(input.Name)) throw new ArgumentException("Inputs must be nonnull and have unique names.", "inputs");
            if (!_tensors.TryGetValue(input.Name, out TensorRtEngineTensorBinding? tensor) || tensor.IOMode != TensorRtIOMode.Input)
                throw new ArgumentException($"Unknown input '{input.Name}'.", "inputs");
            if (input.DataType != tensor.DataType) throw new NotSupportedException($"Input '{input.Name}' dtype does not match {tensor.DataType}.");
            int required = TensorRtInferenceBindings.ValidateTypedShape(tensor, input.Shape);
            if (required != input.SizeInBytes) throw new ArgumentException($"Input '{input.Name}' length does not match its shape.", "inputs");
            if (_hostShapeInputs.TryGetValue(input.Name, out HostShapeInput? shapeInput))
            {
                int[] values = input.GetValues<int>();
                for (int i = 0; i < input.ElementCount; i++)
                    if (values[i] < shapeInput.Minimum[i] || values[i] > shapeInput.Maximum[i])
                        throw new ArgumentOutOfRangeException("inputs", string.Format(CultureInfo.InvariantCulture,
                            "Host shape input '{0}' value[{1}]={2} is outside profile [{3},{4}].",
                            input.Name, i, values[i], shapeInput.Minimum[i], shapeInput.Maximum[i]));
            }
            bytes = checked(bytes + input.SizeInBytes);
        }
        if (deviceInputs != null) ValidateDeviceInputs(deviceInputs, names, ref bytes);
        foreach (TensorRtEngineTensorBinding tensor in _tensors.Values)
            if (tensor.IOMode == TensorRtIOMode.Input && !names.Contains(tensor.Name)) throw new ArgumentException($"Missing input '{tensor.Name}'.", "inputs");
        if (bytes > _options.MaxInputBytes) throw new ArgumentOutOfRangeException("inputs", string.Format(CultureInfo.InvariantCulture,
            deviceInputs == null ? "Host input payload budget exceeded: requiredBytes={0}, MaxInputBytes={1}." :
                "Input payload budget exceeded: requiredBytes={0}, MaxInputBytes={1}.", bytes, _options.MaxInputBytes));
    }

    private TensorRtOutputAllocatorCallbackOwner FirstOwner()
    {
        foreach (TensorRtOutputAllocatorCallbackOwner owner in _owners.Values) return owner;
        throw new InvalidOperationException("Session has no output allocator.");
    }

    private void ValidateDeviceInputs(IReadOnlyList<TensorRtDeviceTensor> inputs, HashSet<string> names, ref long bytes)
    {
        foreach (TensorRtDeviceTensor input in inputs)
        {
            if (input == null || !names.Add(input.Name)) throw new ArgumentException("Device inputs must be nonnull and have unique names.", nameof(inputs));
            if (!_tensors.TryGetValue(input.Name, out TensorRtEngineTensorBinding? tensor) || tensor.IOMode != TensorRtIOMode.Input)
                throw new ArgumentException($"Unknown input '{input.Name}'.", nameof(inputs));
            if (input.DataType != tensor.DataType) throw new NotSupportedException($"Input '{input.Name}' dtype does not match {tensor.DataType}.");
            if (tensor.Location != TensorRtTensorLocation.Device)
                throw new NotSupportedException($"Input '{input.Name}' requires Host shape values; submit it in the Host input list.");
            int required = TensorRtInferenceBindings.ValidateTypedShape(tensor, input.Shape);
            if (required != input.SizeInBytes || required > input.Memory.SizeInBytes)
                throw new ArgumentException($"Device input '{input.Name}' capacity or shape is invalid.", nameof(inputs));
            bytes = checked(bytes + required);
        }
    }

    private static void ValidateTensor(TensorRtEngineTensorBinding tensor)
    {
        if (tensor.Location == TensorRtTensorLocation.Host)
        {
            if (!BitConverter.IsLittleEndian || tensor.IOMode != TensorRtIOMode.Input || !tensor.IsShapeInferenceIO ||
                tensor.DataType != TensorRtDataType.Int32 || tensor.Format != TensorRtTensorFormat.Linear ||
                tensor.VectorizedDimension >= 0 || tensor.EffectiveComponentsPerElement != 1 || tensor.EffectiveBytesPerComponent != 4 ||
                tensor.EngineShape.Values.Length > 1 || TensorRtHostTensor.CountElements(tensor.EngineShape, allowZero: false) > 64)
                throw new NotSupportedException($"Host tensor '{tensor.Name}' must be a scalar or vector Int32 shape-inference input with at most 64 values.");
            return;
        }
        switch (tensor.DataType)
        {
            case TensorRtDataType.Float: TensorRtInferenceBindings.ValidateTypedTensor<float>(tensor, tensor.IOMode); break;
            case TensorRtDataType.Int32: TensorRtInferenceBindings.ValidateTypedTensor<int>(tensor, tensor.IOMode); break;
            case TensorRtDataType.UInt8: TensorRtInferenceBindings.ValidateTypedTensor<byte>(tensor, tensor.IOMode); break;
            default: throw new NotSupportedException($"Tensor '{tensor.Name}' dtype {tensor.DataType} is not supported by typed sessions.");
        }
    }

    private static long[] ProfileValues(TensorRtEngine engine, string name, TensorRtOptimizationProfileSelector selector, int count)
    {
        long[] values = engine.GetProfileTensorValuesV2(name, 0, selector, count);
        // TensorRT 10.11 exposes only the matching getter for setShapeValues / setShapeValuesV2.
        if (values.Length != 0) return values;
        int[] legacy = engine.GetProfileTensorValues(name, 0, selector, count);
        values = new long[legacy.Length];
        for (int i = 0; i < legacy.Length; i++) values[i] = legacy[i];
        return values;
    }

    private void CaptureSnapshots()
    {
        foreach (KeyValuePair<string, TensorRtOutputAllocatorCallbackOwner> pair in _owners)
        {
            _snapshots[pair.Key] = pair.Value.GetRuntimeSnapshot();
            if (_initialized) _callbackCounts[pair.Key] = NativeBridgeApi.GetDynamicCallbackCounts(pair.Value.NativeHandle);
        }
    }

    private void ReleaseResources(bool switchContext)
    {
        bool pushed = false;
        if (switchContext)
            foreach (TensorRtOutputAllocatorCallbackOwner owner in _owners.Values)
            {
                NativeBridgeApi.PushDynamicReadbackContext(owner.NativeHandle);
                pushed = true;
                break;
            }
        try
        {
            // A failed synchronization may leave GPU work holding caller resources.
            // If retry also fails, leave all resources leased for a later Dispose attempt.
            if (_failedRunStream != null) NativeBridgeApi.CompleteDynamicReadback(FirstOwner().NativeHandle);
            _context?.Dispose();
            _bindings?.Dispose();
            foreach (HostShapeInput input in _hostShapeInputs.Values) input.Memory?.Dispose();
            CaptureSnapshots();
            if (_failedMemoryLeases != null)
            {
                for (int i = _failedMemoryLeases.Count - 1; i >= 0; --i) _failedMemoryLeases[i].Dispose();
                _failedMemoryLeases = null;
            }
            _failedStreamLease?.Dispose();
            _failedStreamLease = null;
            _failedRunStream = null;
            foreach (TensorRtOutputAllocatorCallbackOwner owner in _owners.Values) owner.Dispose();
            _stream?.Dispose();
            _engineLease?.Dispose();
        }
        finally { if (pushed) NativeBridgeApi.PopDynamicReadbackContext(); }
    }

    private sealed class HostShapeInput
    {
        internal HostShapeInput(long[] minimum, long[] maximum) { Minimum = minimum; Maximum = maximum; }
        internal readonly long[] Minimum;
        internal readonly long[] Maximum;
        internal CudaPinnedMemory? Memory;
    }
}
