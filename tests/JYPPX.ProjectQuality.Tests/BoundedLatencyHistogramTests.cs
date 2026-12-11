using JYPPX.TensorRtSharp.Tools;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class BoundedLatencyHistogramTests
{
    [Fact]
    public void ExactOfflineQuantilesFallInsideReportedBuckets()
    {
        var random = new Random(401);
        double[] samples = Enumerable.Range(0, 10000).Select(i => i % 31 == 0 ? 0 : Math.Exp(random.NextDouble() * 12) / 100).ToArray();
        var histogram = new BoundedLatencyHistogram();
        foreach (double value in samples) histogram.Add(value);
        Array.Sort(samples);
        foreach (double p in new[] { .5, .95, .99, 1.0 })
        {
            var interval = histogram.Quantile(p);
            Assert.InRange(samples[(int)interval.Rank - 1], interval.LowerMilliseconds, interval.UpperMilliseconds);
        }
        Assert.Equal(10000, histogram.Count);
        Assert.Equal(samples.Average(), histogram.MeanMilliseconds, 8);
        Assert.Equal(samples[^1], histogram.MaximumMilliseconds);
        Assert.Equal(512, histogram.BucketCount);
    }

    [Fact]
    public void SteadyUpdatesAllocateNoManagedSamples()
    {
        var histogram = new BoundedLatencyHistogram(128, .01, 1.1);
        for (int i = 0; i < 1000; i++) histogram.Add(i / 100.0);
        long start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10000; i++) histogram.Add(i / 100.0);
        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - start);
        Assert.Equal(11000, histogram.Count);
        Assert.Equal(128, histogram.BucketCount);
    }

    [Fact]
    public void RejectsInvalidValuesAndBoundsOverflowBucket()
    {
        var histogram = new BoundedLatencyHistogram(2, 1, 2);
        Assert.Throws<InvalidOperationException>(() => histogram.Quantile(.5));
        foreach (double value in new[] { -1, double.NaN, double.PositiveInfinity }) Assert.Throws<ArgumentOutOfRangeException>(() => histogram.Add(value));
        histogram.Add(0); histogram.Add(1); histogram.Add(9999);
        Assert.Equal(9999, histogram.Quantile(1).UpperMilliseconds);
        Assert.Throws<ArgumentOutOfRangeException>(() => histogram.Quantile(0));
    }
}
