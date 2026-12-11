using System;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Accumulates monotonic-clock measurements in fixed log-spaced buckets without retaining per-call samples.</summary>
public sealed class BoundedLatencyHistogram
{
    private readonly long[] counts;
    private readonly double firstUpperMilliseconds;
    private readonly double factor;
    private long count;
    private double total;
    private double maximum;

    /// <summary>Creates a fixed-capacity histogram. Samples above the last finite bucket enter a final overflow bucket.</summary>
    /// <param name="bucketCount">Total bucket count, including overflow.</param>
    /// <param name="firstUpperMilliseconds">Positive upper edge of the first bucket.</param>
    /// <param name="growthFactor">Ratio between consecutive finite bucket edges.</param>
    public BoundedLatencyHistogram(int bucketCount = 512, double firstUpperMilliseconds = 0.001, double growthFactor = 1.04)
    {
        if (bucketCount < 2 || bucketCount > 4096) throw new ArgumentOutOfRangeException(nameof(bucketCount));
        if (!double.IsFinite(firstUpperMilliseconds) || firstUpperMilliseconds <= 0) throw new ArgumentOutOfRangeException(nameof(firstUpperMilliseconds));
        if (!double.IsFinite(growthFactor) || growthFactor <= 1 || !double.IsFinite(firstUpperMilliseconds * Math.Pow(growthFactor, bucketCount - 2)))
            throw new ArgumentOutOfRangeException(nameof(growthFactor));
        counts = new long[bucketCount];
        this.firstUpperMilliseconds = firstUpperMilliseconds;
        factor = growthFactor;
    }

    /// <summary>Gets the fixed number of counter buckets.</summary>
    public int BucketCount => counts.Length;
    /// <summary>Gets the number of accepted observations.</summary>
    public long Count => count;
    /// <summary>Gets the arithmetic mean in milliseconds.</summary>
    public double MeanMilliseconds => count == 0 ? 0 : total / count;
    /// <summary>Gets the largest accepted measurement in milliseconds.</summary>
    public double MaximumMilliseconds => maximum;

    /// <summary>Adds one nonnegative finite measurement without allocating or changing capacity. This collector is single-writer.</summary>
    public void Add(double milliseconds)
    {
        if (!double.IsFinite(milliseconds) || milliseconds < 0) throw new ArgumentOutOfRangeException(nameof(milliseconds));
        long nextCount = checked(count + 1);
        double nextTotal = total + milliseconds;
        if (!double.IsFinite(nextTotal)) throw new OverflowException("Latency total exceeds Double range.");
        int index = milliseconds <= firstUpperMilliseconds ? 0 : (int)Math.Min(counts.Length - 1,
            Math.Ceiling(Math.Log(milliseconds / firstUpperMilliseconds) / Math.Log(factor)));
        // Correct logarithm rounding at exact bucket boundaries.
        while (index > 0 && milliseconds <= firstUpperMilliseconds * Math.Pow(factor, index - 1)) index--;
        while (index < counts.Length - 1 && milliseconds > firstUpperMilliseconds * Math.Pow(factor, index)) index++;
        counts[index] = checked(counts[index] + 1);
        count = nextCount; total = nextTotal; maximum = Math.Max(maximum, milliseconds);
    }

    /// <summary>Returns the bucket interval containing the nearest-rank quantile. No unsupported point estimate is implied.</summary>
    public LatencyQuantileInterval Quantile(double probability)
    {
        if (!double.IsFinite(probability) || probability <= 0 || probability > 1) throw new ArgumentOutOfRangeException(nameof(probability));
        if (count == 0) throw new InvalidOperationException("The histogram contains no samples.");
        long rank = Math.Max(1, (long)Math.Ceiling(probability * count));
        long accumulated = 0;
        for (int i = 0; i < counts.Length; i++)
        {
            accumulated = checked(accumulated + counts[i]);
            if (accumulated >= rank)
                return new LatencyQuantileInterval(i == 0 ? 0 : firstUpperMilliseconds * Math.Pow(factor, i-1),
                    i == counts.Length-1 ? maximum : firstUpperMilliseconds * Math.Pow(factor, i), rank);
        }
        throw new InvalidOperationException("Histogram counters are inconsistent.");
    }
}

/// <summary>Bounds one exact nearest-rank quantile using a fixed histogram bucket.</summary>
public readonly record struct LatencyQuantileInterval(double LowerMilliseconds, double UpperMilliseconds, long Rank);
