using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using System.Threading;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Controls whether a verified engine cache may build or replace entries.</summary>
public enum EngineArtifactCachePolicy
{
    /// <summary>Reads verified entries and builds on a miss or corruption.</summary>
    ReadWrite,
    /// <summary>Requires an existing verified entry; no build or repair is performed.</summary>
    ReadOnly,
    /// <summary>Rebuilds under the key lock and atomically replaces the old entry.</summary>
    Rebuild
}

/// <summary>Reports a cache failure with a stable diagnostic code.</summary>
public sealed class EngineArtifactCacheException : IOException
{
    internal EngineArtifactCacheException(string code, string message, Exception? inner = null) : base(message, inner) { Code = code; }
    /// <summary>Gets the cache diagnostic category.</summary>
    public string Code { get; }
}

/// <summary>Contains bytes verified under the cache lock, independent of later file modifications.</summary>
public sealed class EngineArtifactCacheResult
{
    private readonly byte[] bytes;
    internal EngineArtifactCacheResult(string path, string sha256, bool hit, string reason, byte[] bytes)
    { EnginePath = path; EngineSha256 = sha256; CacheHit = hit; Reason = reason; this.bytes = bytes; }
    /// <summary>Gets the engine location for diagnostics.</summary>
    public string EnginePath { get; }
    /// <summary>Gets the verified serialized engine hash.</summary>
    public string EngineSha256 { get; }
    /// <summary>Gets whether a complete verified entry was reused.</summary>
    public bool CacheHit { get; }
    /// <summary>Gets the hit, miss, explicit rebuild or corruption reason.</summary>
    public string Reason { get; }
    /// <summary>Returns independently owned engine bytes verified before releasing the key lock.</summary>
    public byte[] GetEngineBytes() => (byte[])bytes.Clone();
}

/// <summary>Provides per-key cross-process locking, complete-entry hashing and same-filesystem atomic publication.</summary>
public sealed class EngineArtifactCache
{
    private static readonly string[] Required = { "model.engine", "identity.json", "build-report.json" };
    private static readonly HashSet<string> Allowed = new HashSet<string>(Required.Concat(new[] {
        "contract.snapshot.json", "layer-info.json", "timing.cache", "timing-cache.manifest.json" }), StringComparer.Ordinal);
    private readonly string root;
    private readonly TimeSpan timeout;
    private readonly long maximumEngineBytes;
    private readonly EngineArtifactCachePolicy policy;

    /// <summary>Creates a cache for caller-trusted deployment assets. Identity must include all build/environment fingerprints.</summary>
    /// <param name="cacheRoot">A caller-owned cache directory.</param>
    /// <param name="lockTimeout">Maximum time to wait for a per-key cross-process lock.</param>
    /// <param name="policy">Read/write, read-only or explicit rebuild.</param>
    /// <param name="maxEngineBytes">Hard bound on serialized engine bytes.</param>
    public EngineArtifactCache(string cacheRoot, TimeSpan lockTimeout, EngineArtifactCachePolicy policy = EngineArtifactCachePolicy.ReadWrite,
        long maxEngineBytes = 536870912)
    {
        root = Path.GetFullPath(cacheRoot ?? throw new ArgumentNullException(nameof(cacheRoot)));
        if (lockTimeout <= TimeSpan.Zero || lockTimeout > TimeSpan.FromHours(24)) throw new ArgumentOutOfRangeException(nameof(lockTimeout));
        if (maxEngineBytes <= 0 || maxEngineBytes > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(maxEngineBytes));
        if (!Enum.IsDefined(policy)) throw new ArgumentOutOfRangeException(nameof(policy));
        timeout = lockTimeout;
        maximumEngineBytes = maxEngineBytes;
        this.policy = policy;
    }

    /// <summary>Reuses a verified engine or invokes one builder under the key lock.</summary>
    /// <param name="key">Lowercase SHA256 of the exact canonical identity.json bytes.</param>
    /// <param name="build">Writes model.engine, identity.json and build-report.json to the supplied unique staging directory.</param>
    /// <param name="cancellationToken">Cancels lock waiting and publication checks; native build cancellation is owned by the callback.</param>
    /// <returns>Verified engine bytes; incomplete and corrupt entries are never returned as hits.</returns>
    /// <remarks>Read/write policies recover owned staging and retired entries under the key lock. Unowned or unrecognized retired assets remain available for caller review; read-only access never collects them.</remarks>
    public EngineArtifactCacheResult GetOrBuild(string key, Action<string> build, CancellationToken cancellationToken = default)
    {
        if (!IsHash(key)) throw new ArgumentException("Cache key must be lowercase SHA256.", nameof(key));
        if (build == null) throw new ArgumentNullException(nameof(build));
        EnsureNoLinks(root);
        if (policy != EngineArtifactCachePolicy.ReadOnly) Directory.CreateDirectory(Path.Combine(root, ".locks"));
        string lockPath = Path.Combine(root, ".locks", key + ".lock");
        EnsureNoLinks(lockPath);
        using FileStream keyLock = Lock(lockPath, cancellationToken);
        if (policy != EngineArtifactCachePolicy.ReadOnly)
        {
            RecoverStaging(key);
            RecoverReplaced(key);
        }
        string entry = Path.Combine(root, key);
        string reason = policy == EngineArtifactCachePolicy.Rebuild ? "explicit-rebuild" : "miss";
        bool previousVerified = false;
        if (Directory.Exists(entry))
        {
            try
            {
                EngineArtifactCacheResult cached = Verify(entry, key, true, "verified-hit");
                previousVerified = true;
                if (policy != EngineArtifactCachePolicy.Rebuild) return cached;
            }
            catch (Exception error) when (error is IOException || error is InvalidDataException || error is JsonException || error is InvalidOperationException || error is KeyNotFoundException || error is FormatException || error is ArgumentException)
            {
                if (policy == EngineArtifactCachePolicy.ReadOnly)
                    throw new EngineArtifactCacheException("EngineCacheCorrupted", "Read-only cache entry failed integrity checks: " + entry, error);
                reason = "corrupt-entry-rebuilt";
            }
        }
        if (policy == EngineArtifactCachePolicy.ReadOnly)
            throw new EngineArtifactCacheException("EngineCacheIncompatible", "Read-only cache has no compatible complete entry for " + key);
        string staging = Path.Combine(root, "." + key + ".build-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(staging);
        File.WriteAllText(Path.Combine(staging, ".owner"), key);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            build(staging);
            cancellationToken.ThrowIfCancellationRequested();
            EnsureNoLinks(staging);
            if (!HasOwner(staging, key)) throw new EngineArtifactCacheException("EngineCacheCorrupted", "Builder changed the staging ownership marker.");
            var files = new SortedDictionary<string, string>(StringComparer.Ordinal);
            foreach (string path in Directory.EnumerateFiles(staging))
            {
                string name = Path.GetFileName(path);
                if (name == ".owner") continue;
                if (!Allowed.Contains(name)) throw new EngineArtifactCacheException("EngineCacheCorrupted", "Builder produced an unexpected cache asset: " + name);
                CheckLength(path, name == "model.engine" || name == "timing.cache" ? maximumEngineBytes : 16777216);
                files.Add(name, HashFile(path));
                using var durable = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read);
                durable.Flush(true);
            }
            foreach (string required in Required)
                if (!files.ContainsKey(required)) throw new EngineArtifactCacheException("EngineCacheCorrupted", "Builder omitted " + required);
            if (files["identity.json"] != key) throw new EngineArtifactCacheException("EngineCacheIncompatible", "identity.json SHA256 differs from the cache key.");
            if (Directory.EnumerateDirectories(staging).Any()) throw new EngineArtifactCacheException("EngineCacheCorrupted", "Cache assets must be flat files.");
            byte[] manifest = JsonSerializer.SerializeToUtf8Bytes(new { schemaVersion = 1, key, files });
            DurableWrite(Path.Combine(staging, "engine-manifest.json"), manifest);
            DurableWrite(Path.Combine(staging, "complete.sha256"), System.Text.Encoding.ASCII.GetBytes(Hash(manifest)));
            Verify(staging, key, false, reason);
            cancellationToken.ThrowIfCancellationRequested();
            string? replaced = null;
            if (Directory.Exists(entry))
            {
                EnsureNoLinks(entry);
                // Older complete entries did not retain the owner marker. Only a
                // fully verified old entry can acquire one for automatic retirement.
                if (previousVerified && !File.Exists(Path.Combine(entry, ".owner")))
                    DurableWrite(Path.Combine(entry, ".owner"), System.Text.Encoding.ASCII.GetBytes(key));
                replaced = Path.Combine(root, "." + key + ".replaced-" + Guid.NewGuid().ToString("N"));
                Directory.Move(entry, replaced);
            }
            Directory.Move(staging, entry);
            // Retain .owner so interrupted replacement and damaged manifests can
            // be collected without assuming that arbitrary old directories are ours.
            EngineArtifactCacheResult published = Verify(entry, key, false, reason);
            if (replaced != null) TryDeleteReplaced(replaced, key);
            return published;
        }
        finally
        {
            if (Directory.Exists(staging)) DeleteOwned(staging, key);
        }
    }

    private EngineArtifactCacheResult Verify(string directory, string key, bool hit, string reason)
    {
        EnsureNoLinks(directory);
        string complete = Path.Combine(directory, "complete.sha256"), manifestPath = Path.Combine(directory, "engine-manifest.json");
        CheckLength(complete, 64);
        CheckLength(manifestPath, 1048576);
        byte[] manifest = ReadBounded(manifestPath, 1048576);
        if (File.ReadAllText(complete) != Hash(manifest)) throw new InvalidDataException("Completion/manifest SHA256 mismatch.");
        using JsonDocument document = JsonDocument.Parse(manifest, new JsonDocumentOptions { MaxDepth = 4 });
        JsonElement data = document.RootElement;
        if (data.GetProperty("schemaVersion").GetInt32() != 1 || data.GetProperty("key").GetString() != key) throw new InvalidDataException("Cache manifest identity/version mismatch.");
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonProperty file in data.GetProperty("files").EnumerateObject())
        {
            if (!Allowed.Contains(file.Name) || !names.Add(file.Name)) throw new InvalidDataException("Cache manifest contains a duplicate or unapproved path.");
            string path = Path.Combine(directory, file.Name);
            CheckLength(path, file.Name == "model.engine" || file.Name == "timing.cache" ? maximumEngineBytes : 16777216);
            if (HashFile(path) != file.Value.GetString()) throw new InvalidDataException("Cache asset SHA256 mismatch: " + file.Name);
        }
        if (Required.Any(name => !names.Contains(name))) throw new InvalidDataException("Cache manifest misses required assets.");
        foreach (string path in Directory.EnumerateFileSystemEntries(directory))
        {
            EnsureNoLinks(path);
            string name = Path.GetFileName(path);
            if (Directory.Exists(path) || name != ".owner" && name != "engine-manifest.json" && name != "complete.sha256" && !names.Contains(name))
                throw new InvalidDataException("Cache entry contains an unlisted asset: " + name);
            if (name == ".owner" && !HasOwner(directory, key)) throw new InvalidDataException("Cache ownership marker mismatch.");
        }
        if (HashFile(Path.Combine(directory, "identity.json")) != key) throw new InvalidDataException("Cache identity hash differs from key.");
        string engine = Path.Combine(directory, "model.engine");
        byte[] bytes = ReadBounded(engine, maximumEngineBytes);
        string sha = Hash(bytes);
        if (sha != data.GetProperty("files").GetProperty("model.engine").GetString()) throw new InvalidDataException("Engine changed while reading; refusing deserialization.");
        return new EngineArtifactCacheResult(engine, sha, hit, reason, bytes);
    }

    private FileStream Lock(string path, CancellationToken cancellation)
    {
        Stopwatch watch = Stopwatch.StartNew();
        while (true)
        {
            cancellation.ThrowIfCancellationRequested();
            try { return new FileStream(path, policy == EngineArtifactCachePolicy.ReadOnly ? FileMode.Open : FileMode.OpenOrCreate,
                policy == EngineArtifactCachePolicy.ReadOnly ? FileAccess.Read : FileAccess.ReadWrite, FileShare.None); }
            catch (IOException error)
            {
                if (policy == EngineArtifactCachePolicy.ReadOnly && !File.Exists(path))
                    throw new EngineArtifactCacheException("EngineCacheIncompatible", "Read-only key lock is missing.", error);
                if (watch.Elapsed >= timeout) throw new EngineArtifactCacheException("EngineCacheLockTimeout", "Timed out waiting for engine cache key lock: " + path, error);
                cancellation.WaitHandle.WaitOne(TimeSpan.FromMilliseconds(Math.Min(50, (timeout - watch.Elapsed).TotalMilliseconds)));
            }
        }
    }

    private void RecoverStaging(string key)
    {
        foreach (string path in Directory.EnumerateDirectories(root, "." + key + ".build-*")) DeleteOwned(path, key);
    }
    private void RecoverReplaced(string key)
    {
        foreach (string path in Directory.EnumerateDirectories(root, "." + key + ".replaced-*")) TryDeleteReplaced(path, key);
    }
    private static bool HasOwner(string directory, string key)
    {
        string marker = Path.Combine(directory, ".owner");
        try
        {
            EnsureNoLinks(marker);
            return File.Exists(marker) && new FileInfo(marker).Length == 64 && File.ReadAllText(marker) == key;
        }
        catch (IOException) { return false; }
        catch (UnauthorizedAccessException) { return false; }
    }
    private static bool TryDeleteReplaced(string directory, string key)
    {
        if (!HasOwner(directory, key)) return false;
        string[] paths = Directory.EnumerateFileSystemEntries(directory).ToArray();
        foreach (string path in paths)
        {
            string name = Path.GetFileName(path);
            if (Directory.Exists(path) || name != ".owner" && name != "engine-manifest.json" && name != "complete.sha256" && !Allowed.Contains(name))
                return false;
            EnsureNoLinks(path);
        }
        // Preserve the ownership marker until all other files are gone, so an I/O
        // failure leaves enough information for the next process to retry safely.
        foreach (string path in paths.Where(path => Path.GetFileName(path) != ".owner")) File.Delete(path);
        File.Delete(Path.Combine(directory, ".owner"));
        Directory.Delete(directory);
        return true;
    }
    private static void DeleteOwned(string directory, string key)
    {
        EnsureNoLinks(directory);
        string marker = Path.Combine(directory, ".owner");
        if (!File.Exists(marker) || File.ReadAllText(marker) != key)
            throw new EngineArtifactCacheException("EngineCacheCorrupted", "Staging ownership marker missing; refusing cleanup: " + directory);
        CheckTree(directory);
        Directory.Delete(directory, true);
    }
    private static void CheckTree(string directory)
    {
        foreach (string path in Directory.EnumerateFileSystemEntries(directory))
        {
            EnsureNoLinks(path);
            if (Directory.Exists(path)) CheckTree(path);
        }
    }
    private static byte[] ReadBounded(string path, long maximum)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (file.Length <= 0 || file.Length > maximum) throw new InvalidDataException("Cache asset length exceeds budget.");
        byte[] bytes = new byte[checked((int)file.Length)];
        file.ReadExactly(bytes);
        if (file.ReadByte() != -1) throw new InvalidDataException("Cache asset changed length during read.");
        return bytes;
    }
    private static void CheckLength(string path, long maximum)
    {
        EnsureNoLinks(path);
        long size = new FileInfo(path).Length;
        if (size <= 0 || size > maximum) throw new InvalidDataException("Cache asset length exceeds budget or is empty: " + Path.GetFileName(path));
    }
    private static void EnsureNoLinks(string path)
    {
        string? current = Path.GetFullPath(path);
        while (current != null)
        {
            if ((File.Exists(current) || Directory.Exists(current)) && (File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                throw new EngineArtifactCacheException("EngineCacheCorrupted", "Cache paths must not traverse symbolic links/reparse points: " + current);
            current = Path.GetDirectoryName(current);
        }
    }
    private static void DurableWrite(string path, byte[] bytes)
    {
        using var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        file.Write(bytes);
        file.Flush(true);
    }
    private static string HashFile(string path) { using var file = File.OpenRead(path); return Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant(); }
    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    private static bool IsHash(string? value) => value != null && value.Length == 64 && value.All(c => c >= '0' && c <= '9' || c >= 'a' && c <= 'f');
}
