using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Associates a TensorRT memory-pool name with a byte limit.</summary>
public sealed class TrtexecLikeMemoryPoolSize
{
    /// <summary>Creates trtexec like memory pool size from the supplied values.</summary>
    public TrtexecLikeMemoryPoolSize(string name, ulong sizeMiB)
    {
        Name = string.IsNullOrWhiteSpace(name) ? throw new ArgumentException("Memory pool name is required.", nameof(name)) : name.Trim();
        SizeMiB = sizeMiB;
        SizeBytes = checked(sizeMiB * 1024UL * 1024UL);
    }

    /// <summary>Gets name.</summary>
    public string Name { get; }

    /// <summary>Gets size mib.</summary>
    public ulong SizeMiB { get; }

    /// <summary>Gets size bytes.</summary>
    public ulong SizeBytes { get; }

    /// <summary>
    /// Resolves the trtexec pool token to the typed TensorRT memory-pool enum.
    /// 将 trtexec memory-pool token 解析为强类型 TensorRT memory-pool 枚举。
    /// </summary>
    public TensorRtMemoryPoolType ToTensorRtMemoryPoolType()
    {
        string normalized = Name
            .Replace("-", string.Empty, StringComparison.Ordinal)
            .Replace("_", string.Empty, StringComparison.Ordinal)
            .Replace(" ", string.Empty, StringComparison.Ordinal)
            .ToLowerInvariant();

        return normalized switch
        {
            "workspace" => TensorRtMemoryPoolType.Workspace,
            "dlasram" or "dlamanagedsram" => TensorRtMemoryPoolType.DlaManagedSram,
            "dlalocaldram" => TensorRtMemoryPoolType.DlaLocalDram,
            "dlaglobaldram" => TensorRtMemoryPoolType.DlaGlobalDram,
            "tacticdram" => TensorRtMemoryPoolType.TacticDram,
            "tacticsharedmem" or "tacticsharedmemory" => TensorRtMemoryPoolType.TacticSharedMemory,
            _ => throw new ArgumentException(
                $"Unsupported TensorRT memory pool '{Name}'. Supported pools: workspace, dlaSRAM, dlaLocalDRAM, dlaGlobalDRAM, tacticDRAM, tacticSharedMem.",
                nameof(Name))
        };
    }

    /// <summary>Formats this memory-pool limit as a command argument.</summary>
    public string ToArgumentSegment()
    {
        return Name + ":" + SizeMiB.ToString(CultureInfo.InvariantCulture);
    }
}
