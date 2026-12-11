using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace JYPPX.TensorRtSharp;

/// <summary>Hard payload and native allocation limits for a synchronous dynamic-output session. 同步动态输出 Session 的载荷及原生分配硬上限。</summary>
public sealed class TensorRtDynamicOutputSessionOptions
{
    /// <summary>Creates immutable session limits. 创建不可变 Session 上限。</summary>
    /// <param name="maxDeviceOutputBytes">Total native output budget, including padding and growth peaks. 包含对齐和扩容峰值的原生输出总预算。</param>
    /// <param name="maxHostOutputBytes">Total managed output payload budget per Run. 每次 Run 的托管输出载荷总预算。</param>
    /// <param name="maxInputBytes">Total active host or device input payload budget per Run. 每次 Run 的有效主机或 Device 输入载荷总预算。</param>
    /// <param name="deviceOutputBudgets">Optional named output budgets; remaining bytes are shared equally by other outputs. 可选命名输出预算，其余输出均分剩余预算。</param>
    public TensorRtDynamicOutputSessionOptions(long maxDeviceOutputBytes = 256L * 1024 * 1024,
        long maxHostOutputBytes = 256L * 1024 * 1024, long maxInputBytes = 256L * 1024 * 1024,
        IReadOnlyDictionary<string, long>? deviceOutputBudgets = null)
    {
        if (maxDeviceOutputBytes <= 0) throw new ArgumentOutOfRangeException(nameof(maxDeviceOutputBytes));
        if (maxHostOutputBytes < 0 || maxHostOutputBytes > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(maxHostOutputBytes));
        if (maxInputBytes <= 0 || maxInputBytes > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(maxInputBytes));
        MaxDeviceOutputBytes = maxDeviceOutputBytes;
        MaxHostOutputBytes = maxHostOutputBytes;
        MaxInputBytes = maxInputBytes;
        var copy = new Dictionary<string, long>(StringComparer.Ordinal);
        long total = 0;
        if (deviceOutputBudgets != null)
            foreach (KeyValuePair<string, long> pair in deviceOutputBudgets)
            {
                if (string.IsNullOrWhiteSpace(pair.Key) || pair.Value <= 0) throw new ArgumentException("Output budgets require nonempty names and positive byte limits.", nameof(deviceOutputBudgets));
                total = checked(total + pair.Value);
                if (total > maxDeviceOutputBytes) throw new ArgumentOutOfRangeException(nameof(deviceOutputBudgets), "Named budgets exceed the total device output budget.");
                copy.Add(pair.Key, pair.Value);
            }
        DeviceOutputBudgets = new ReadOnlyDictionary<string, long>(copy);
    }

    /// <summary>Gets the total native output budget. 获取原生输出总预算。</summary>
    public long MaxDeviceOutputBytes { get; }
    /// <summary>Gets the managed output payload budget. 获取托管输出载荷预算。</summary>
    public long MaxHostOutputBytes { get; }
    /// <summary>Gets the active input payload budget. 获取有效输入载荷预算。</summary>
    public long MaxInputBytes { get; }
    /// <summary>Gets the explicitly assigned native output budgets. 获取显式指定的原生输出预算。</summary>
    public IReadOnlyDictionary<string, long> DeviceOutputBudgets { get; }

    internal Dictionary<string, long> ResolveBudgets(IReadOnlyList<string> outputs)
    {
        if (outputs.Count == 0 || outputs.Count > 64) throw new NotSupportedException("A dynamic-output session requires 1 to 64 outputs.");
        var result = new Dictionary<string, long>(StringComparer.Ordinal);
        long remaining = MaxDeviceOutputBytes;
        foreach (KeyValuePair<string, long> pair in DeviceOutputBudgets)
        {
            bool found = false;
            foreach (string name in outputs) if (name == pair.Key) found = true;
            if (!found) throw new ArgumentException($"Output budget names unknown tensor '{pair.Key}'.");
            result.Add(pair.Key, pair.Value);
            remaining -= pair.Value;
        }
        int unassigned = outputs.Count - result.Count;
        long share = unassigned == 0 ? 0 : remaining / unassigned;
        if (unassigned != 0 && share <= 0) throw new ArgumentException("The device budget leaves no bytes for unassigned outputs.");
        foreach (string name in outputs) if (!result.ContainsKey(name)) result.Add(name, share);
        return result;
    }
}
