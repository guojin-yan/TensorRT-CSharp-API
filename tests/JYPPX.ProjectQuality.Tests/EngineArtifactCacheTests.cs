using System.Security.Cryptography;
using System.Text;
using JYPPX.TensorRtSharp.Tools;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class EngineArtifactCacheTests : IDisposable
{
    private readonly string root = Path.Combine(Path.GetTempPath(), "TensorRtSharp401-cache-" + Guid.NewGuid().ToString("N"));
    private const string Identity = "{\"model\":\"unit-fixture\",\"precision\":\"fp32\"}";
    private static string Key => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(Identity))).ToLowerInvariant();
    private int builds;

    private void Build(string directory)
    {
        builds++;
        File.WriteAllText(Path.Combine(directory, "model.engine"), "synthetic-cache-fixture");
        File.WriteAllText(Path.Combine(directory, "identity.json"), Identity, new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(directory, "build-report.json"), "{\"synthetic\":true}");
    }
    private EngineArtifactCache Cache(EngineArtifactCachePolicy policy = EngineArtifactCachePolicy.ReadWrite)
        => new EngineArtifactCache(root, TimeSpan.FromSeconds(1), policy);

    [Fact]
    public void CompleteEntryIsReusedAndReturnedBytesAreIndependent()
    {
        var first = Cache().GetOrBuild(Key, Build);
        var second = Cache().GetOrBuild(Key, Build);
        Assert.False(first.CacheHit);
        Assert.True(second.CacheHit);
        Assert.Equal(1, builds);
        byte[] bytes = second.GetEngineBytes();
        bytes[0] ^= 1;
        Assert.NotEqual(bytes, second.GetEngineBytes());
        File.WriteAllText(second.EnginePath, "changed-after-verification");
        Assert.Equal("synthetic-cache-fixture", Encoding.UTF8.GetString(second.GetEngineBytes()));
    }

    [Theory]
    [InlineData("model.engine")]
    [InlineData("identity.json")]
    [InlineData("build-report.json")]
    [InlineData("complete.sha256")]
    [InlineData("engine-manifest.json")]
    public void EveryRequiredAssetIsRevalidatedOnHit(string asset)
    {
        Cache().GetOrBuild(Key, Build);
        File.WriteAllText(Path.Combine(root, Key, asset), "corrupt");
        var error = Assert.Throws<EngineArtifactCacheException>(() => Cache(EngineArtifactCachePolicy.ReadOnly).GetOrBuild(Key, Build));
        Assert.Equal("EngineCacheCorrupted", error.Code);
        Assert.Equal(1, builds);
        var repaired = Cache().GetOrBuild(Key, Build);
        Assert.False(repaired.CacheHit);
        Assert.Equal("corrupt-entry-rebuilt", repaired.Reason);
        Assert.Equal(2, builds);
        Assert.Empty(Directory.EnumerateDirectories(root, "." + Key + ".replaced-*"));
        Assert.True(Cache().GetOrBuild(Key, Build).CacheHit);
    }

    [Fact]
    public void RepeatedRebuildDoesNotAccumulateOwnedRetiredEntries()
    {
        Cache().GetOrBuild(Key, Build);
        for (int i = 0; i < 8; i++)
        {
            var rebuilt = Cache(EngineArtifactCachePolicy.Rebuild).GetOrBuild(Key, Build);
            Assert.False(rebuilt.CacheHit);
            Assert.Equal("explicit-rebuild", rebuilt.Reason);
            Assert.Equal("synthetic-cache-fixture", Encoding.UTF8.GetString(rebuilt.GetEngineBytes()));
            Assert.Empty(Directory.EnumerateDirectories(root, "." + Key + ".replaced-*"));
        }
        Assert.Equal(9, builds);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InterruptedOwnedReplacementIsRecoveredOnMissOrVerifiedHit(bool published)
    {
        Cache().GetOrBuild(Key, Build);
        string retired = Path.Combine(root, "." + Key + ".replaced-interrupted");
        Directory.Move(Path.Combine(root, Key), retired);
        // Recreate the two filesystem states around the atomic staging publication.
        if (published) CopyEntry(retired, Path.Combine(root, Key));
        string staging = Path.Combine(root, "." + Key + ".build-interrupted");
        Directory.CreateDirectory(staging);
        File.WriteAllText(Path.Combine(staging, ".owner"), Key);
        File.WriteAllText(Path.Combine(staging, "model.engine"), "partial");
        var recovered = Cache().GetOrBuild(Key, Build);
        Assert.Equal(published, recovered.CacheHit);
        Assert.Equal(published ? 1 : 2, builds);
        Assert.False(Directory.Exists(retired));
        Assert.False(Directory.Exists(staging));
        Assert.Equal("synthetic-cache-fixture", Encoding.UTF8.GetString(recovered.GetEngineBytes()));
    }

    [Fact]
    public void ReadOnlyDoesNotCollectOwnedRemnants()
    {
        Cache().GetOrBuild(Key, Build);
        string retired = Path.Combine(root, "." + Key + ".replaced-interrupted");
        CopyEntry(Path.Combine(root, Key), retired);
        string staging = Path.Combine(root, "." + Key + ".build-interrupted");
        Directory.CreateDirectory(staging);
        File.WriteAllText(Path.Combine(staging, ".owner"), Key);
        File.WriteAllText(Path.Combine(staging, "model.engine"), "partial");
        string before = Snapshot();
        Assert.True(Cache(EngineArtifactCachePolicy.ReadOnly).GetOrBuild(Key, Build).CacheHit);
        Assert.Equal(before, Snapshot());
        Assert.True(Directory.Exists(retired));
        Assert.True(Directory.Exists(staging));
        Assert.True(Cache().GetOrBuild(Key, Build).CacheHit);
        Assert.False(Directory.Exists(retired));
        Assert.False(Directory.Exists(staging));
    }

    [Fact]
    public void UnownedAndUnrecognizedRetiredAssetsArePreserved()
    {
        Cache().GetOrBuild(Key, Build);
        string unowned = Path.Combine(root, "." + Key + ".replaced-unowned");
        Directory.CreateDirectory(unowned);
        File.WriteAllText(Path.Combine(unowned, "original.txt"), "preserved");
        string extra = Path.Combine(root, "." + Key + ".replaced-user-extra");
        CopyEntry(Path.Combine(root, Key), extra);
        File.WriteAllText(Path.Combine(extra, "original.txt"), "also-preserved");
        string different = Path.Combine(root, "." + new string('f', 64) + ".replaced-other-key");
        Directory.CreateDirectory(different);
        File.WriteAllText(Path.Combine(different, ".owner"), new string('f', 64));
        File.WriteAllText(Path.Combine(different, "original.txt"), "other-key-preserved");
        Assert.True(Cache().GetOrBuild(Key, Build).CacheHit);
        Assert.Equal("preserved", File.ReadAllText(Path.Combine(unowned, "original.txt")));
        Assert.Equal("also-preserved", File.ReadAllText(Path.Combine(extra, "original.txt")));
        Assert.Equal("other-key-preserved", File.ReadAllText(Path.Combine(different, "original.txt")));
    }

    [Fact]
    public void UnlistedFilesAreRejectedReadOnlyAndRetainedDuringRepair()
    {
        Cache().GetOrBuild(Key, Build);
        File.WriteAllText(Path.Combine(root, Key, "original.txt"), "preserved");
        string before = Snapshot();
        Assert.Equal("EngineCacheCorrupted", Assert.Throws<EngineArtifactCacheException>(() =>
            Cache(EngineArtifactCachePolicy.ReadOnly).GetOrBuild(Key, Build)).Code);
        Assert.Equal(before, Snapshot());
        Assert.False(Cache().GetOrBuild(Key, Build).CacheHit);
        string retired = Assert.Single(Directory.EnumerateDirectories(root, "." + Key + ".replaced-*"));
        Assert.Equal("preserved", File.ReadAllText(Path.Combine(retired, "original.txt")));
        Assert.True(Cache().GetOrBuild(Key, Build).CacheHit);
        Assert.True(File.Exists(Path.Combine(retired, "original.txt")));
    }

    [Fact]
    public void VerifiedLegacyEntryCanBeRebuiltWithoutRetiredGrowth()
    {
        Cache().GetOrBuild(Key, Build);
        File.Delete(Path.Combine(root, Key, ".owner"));
        Assert.True(Cache(EngineArtifactCachePolicy.ReadOnly).GetOrBuild(Key, Build).CacheHit);
        Assert.False(Cache(EngineArtifactCachePolicy.Rebuild).GetOrBuild(Key, Build).CacheHit);
        Assert.Empty(Directory.EnumerateDirectories(root, "." + Key + ".replaced-*"));
        Assert.Equal(Key, File.ReadAllText(Path.Combine(root, Key, ".owner")));
    }

    [Fact]
    public void UnverifiableLegacyRemnantIsRetainedForCallerReview()
    {
        Cache().GetOrBuild(Key, Build);
        File.Delete(Path.Combine(root, Key, ".owner"));
        File.WriteAllText(Path.Combine(root, Key, "complete.sha256"), "damaged-legacy-marker");
        Assert.False(Cache().GetOrBuild(Key, Build).CacheHit);
        string retired = Assert.Single(Directory.EnumerateDirectories(root, "." + Key + ".replaced-*"));
        Assert.Equal("damaged-legacy-marker", File.ReadAllText(Path.Combine(retired, "complete.sha256")));
        Assert.False(Cache(EngineArtifactCachePolicy.Rebuild).GetOrBuild(Key, Build).CacheHit);
        Assert.Equal(retired, Assert.Single(Directory.EnumerateDirectories(root, "." + Key + ".replaced-*")));
    }

    private static void CopyEntry(string source, string destination)
    {
        Directory.CreateDirectory(destination);
        foreach (string file in Directory.EnumerateFiles(source))
            File.Copy(file, Path.Combine(destination, Path.GetFileName(file)));
    }

    private string Snapshot() => string.Join("\n", Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
        .OrderBy(path => path, StringComparer.Ordinal).Select(path => Path.GetRelativePath(root, path) + ":" +
            Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)))));

    [Fact]
    public void InterruptedStagingIsRemovedOnlyForMatchingOwnedKey()
    {
        Directory.CreateDirectory(root);
        string staging = Path.Combine(root, "." + Key + ".build-abandoned");
        Directory.CreateDirectory(staging);
        File.WriteAllText(Path.Combine(staging, ".owner"), Key);
        File.WriteAllText(Path.Combine(staging, "model.engine"), "partial");
        string unrelated = Path.Combine(root, ".other.build-original");
        Directory.CreateDirectory(unrelated);
        File.WriteAllText(Path.Combine(unrelated, "original.txt"), "preserved");
        Cache().GetOrBuild(Key, Build);
        Assert.False(Directory.Exists(staging));
        Assert.True(File.Exists(Path.Combine(unrelated, "original.txt")));
    }

    [Fact]
    public void UnownedStagingFailsClosedWithoutDeletion()
    {
        string staging = Path.Combine(root, "." + Key + ".build-unowned");
        Directory.CreateDirectory(staging);
        File.WriteAllText(Path.Combine(staging, "original.txt"), "preserved");
        Assert.Throws<EngineArtifactCacheException>(() => Cache().GetOrBuild(Key, Build));
        Assert.True(File.Exists(Path.Combine(staging, "original.txt")));
        Assert.Equal(0, builds);
    }

    [Fact]
    public void FailedBuildNeverPublishesAndReleasesLock()
    {
        Assert.Throws<InvalidOperationException>(() => Cache().GetOrBuild(Key, directory => {
            Build(directory);
            throw new InvalidOperationException("injected-build-failure");
        }));
        Assert.False(Directory.Exists(Path.Combine(root, Key)));
        Assert.Empty(Directory.EnumerateDirectories(root, "." + Key + ".build-*"));
        Assert.False(Cache().GetOrBuild(Key, Build).CacheHit);
    }

    [Fact]
    public void LengthIdentityAndAssetPathBudgetsAreHardFailures()
    {
        var tiny = new EngineArtifactCache(root, TimeSpan.FromSeconds(1), maxEngineBytes: 1);
        Assert.Throws<InvalidDataException>(() => tiny.GetOrBuild(Key, Build));
        Assert.Throws<EngineArtifactCacheException>(() => Cache().GetOrBuild(Key, directory => {
            Build(directory);
            File.WriteAllText(Path.Combine(directory, "identity.json"), "wrong");
        }));
        Assert.Throws<EngineArtifactCacheException>(() => Cache().GetOrBuild(Key, directory => {
            Build(directory);
            File.WriteAllText(Path.Combine(directory, "unapproved.dll"), "rejected");
        }));
    }

    [Fact]
    public void LockTimeoutAndCancellationDoNotStartABuild()
    {
        Cache().GetOrBuild(Key, Build);
        using var held = new FileStream(Path.Combine(root, ".locks", Key + ".lock"), FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        var cache = new EngineArtifactCache(root, TimeSpan.FromMilliseconds(100));
        Assert.Equal("EngineCacheLockTimeout", Assert.Throws<EngineArtifactCacheException>(() => cache.GetOrBuild(Key, Build)).Code);
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        Assert.Throws<OperationCanceledException>(() => Cache().GetOrBuild(Key, Build, cancellation.Token));
        Assert.Equal(1, builds);
    }

    [Fact]
    public async Task ConcurrentCallersBuildOnce()
    {
        var tasks = Enumerable.Range(0, 4).Select(_ => Task.Run(() => Cache().GetOrBuild(Key, directory => {
            Thread.Sleep(100);
            Build(directory);
        }))).ToArray();
        var results = await Task.WhenAll(tasks);
        Assert.Equal(1, builds);
        Assert.Equal(1, results.Count(x => !x.CacheHit));
    }

    public void Dispose()
    {
        if (Directory.Exists(root))
        {
            Assert.StartsWith(Path.GetFullPath(Path.GetTempPath()), Path.GetFullPath(root), StringComparison.OrdinalIgnoreCase);
            Directory.Delete(root, true);
        }
    }
}
