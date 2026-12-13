// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using MathemaSharp.Kernels;
using NDSharp;

namespace NDSharp.Frame;

/// <summary>Rolling, expanding and exponentially weighted reductions of columns. The algorithms are those of <see cref="Windows"/> in
/// <c>MathemaSharp.Kernels</c>, which reproduce pandas'.</summary>
public static class Window
{
    /// <summary>Window bounds [start, end) of every row for a fixed-size (rolling) or growing (expanding) window.</summary>
    public static (int[] start, int[] end) Bounds(int n, int window, bool center, bool expanding)
    {
        var start = new int[n]; var end = new int[n];
        int offset = center ? (window - 1) / 2 : 0;
        for (int i = 0; i < n; i++)
        {
            int e = i + 1 + offset;
            int s = expanding ? 0 : e - window;
            end[i] = Math.Clamp(e, 0, n);
            start[i] = Math.Clamp(s, 0, n);
            if (expanding) end[i] = Math.Clamp(i + 1, 0, n);
        }
        return (start, end);
    }

    private static double[] Doubles(Column c) => c.Kind switch
    {
        Kind.Float => c.Doubles,
        Kind.Int => c.Longs.Select(x => (double)x).ToArray(),
        Kind.Bool => c.Bools.Select(b => b ? 1.0 : 0.0).ToArray(),
        _ => throw new FrameException("rolling needs numeric data", "TypeError"),
    };

    /// <summary>The input of every window reduction but <c>count</c>: pandas treats infinities as missing there.</summary>
    private static double[] Finite(Column c)
    {
        var v = Doubles(c);
        return v.Any(double.IsInfinity) ? v.Select(x => double.IsInfinity(x) ? double.NaN : x).ToArray() : v;
    }

    /// <summary>pandas' square root of a variance: a rounding residue below zero counts as zero.</summary>
    private static void StandardDeviation(double[] variance)
    {
        for (int i = 0; i < variance.Length; i++) if (!double.IsNaN(variance[i])) variance[i] = Math.Sqrt(Math.Max(variance[i], 0));
    }

    public static Column Apply(string name, Column col, int window, int minPeriods, bool center, bool expanding, int ddof = 1)
    {
        var (start, end) = Bounds(col.Length, window, center, expanding);
        return ApplyBounds(name, col, start, end, minPeriods, ddof);
    }

    /// <summary>Window bounds of a time-offset window (<c>rolling('3D')</c>): rows whose timestamp lies within <paramref name="windowTicks"/> of the current one; the index must be increasing.</summary>
    public static (int[] start, int[] end) TimeBounds(long[] ticks, long windowTicks, string closed = "right")
    {
        int n = ticks.Length;
        for (int i = 1; i < n; i++) if (ticks[i] < ticks[i - 1]) throw new FrameException("index must be monotonic");
        var start = new int[n]; var end = new int[n];
        bool leftInclusive = closed is "both" or "left", rightInclusive = closed is "right" or "both";
        int s = 0, e = 0;
        for (int i = 0; i < n; i++)
        {
            long t = ticks[i];
            while (e < n && (rightInclusive ? ticks[e] <= t : ticks[e] < t)) e++;
            if (e <= i && rightInclusive) e = i + 1;
            while (s < n && (leftInclusive ? ticks[s] < t - windowTicks : ticks[s] <= t - windowTicks)) s++;
            start[i] = Math.Min(s, e); end[i] = e;
        }
        return (start, end);
    }

    public static Column ApplyBounds(string name, Column col, int[] start, int[] end, int minPeriods, int ddof = 1)
    {
        var v = name == "count" ? Doubles(col) : Finite(col);
        var res = new double[v.Length];
        switch (name)
        {
            case "sum": Windows.Sum<double>(v, start, end, minPeriods, res); break;
            case "mean": Windows.Mean<double>(v, start, end, minPeriods, res); break;
            case "var": case "std":
                Windows.Variance<double>(v, start, end, minPeriods, ddof, res);
                if (name == "std") StandardDeviation(res);
                break;
            case "count": Windows.Count<double>(v, start, end, minPeriods, res); break;
            case "min": Windows.Min<double>(v, start, end, minPeriods, res); break;
            case "max": Windows.Max<double>(v, start, end, minPeriods, res); break;
            case "median": Windows.Median<double>(v, start, end, minPeriods, res); break;
            default: throw new FrameException($"unknown window function '{name}'");
        }
        return Column.FromDoubles(res);
    }

    // ------------------------------------------------------------------------------------------ exponentially weighted

    /// <summary>pandas' centre of mass from exactly one of com / span / halflife / alpha, then alpha = 1 / (1 + com) (same operation order, so alpha is bit-identical).</summary>
    public static double Alpha(double? com, double? span, double? halflife, double? alpha)
    {
        int given = (com is null ? 0 : 1) + (span is null ? 0 : 1) + (halflife is null ? 0 : 1) + (alpha is null ? 0 : 1);
        if (given != 1) throw new FrameException("Must pass one of com, span, halflife, or alpha");
        double c;
        if (alpha is double a)
        {
            if (a <= 0 || a > 1) throw new FrameException("alpha must satisfy: 0 < alpha <= 1");
            c = (1 - a) / a;   // through the centre of mass, as pandas does: the result can differ from a in the last digit
        }
        else if (com is double cm) { if (cm < 0) throw new FrameException("com must satisfy: com >= 0"); c = cm; }
        else if (span is double sp) { if (sp < 1) throw new FrameException("span must satisfy: span >= 1"); c = (sp - 1) / 2.0; }
        else
        {
            double h = halflife!.Value;
            if (h <= 0) throw new FrameException("halflife must satisfy: halflife > 0");
            double decay = 1 - Math.Exp(Math.Log(0.5) / h);
            c = 1 / decay - 1;
        }
        return 1.0 / (1.0 + c);
    }

    public static Column Ewm(string name, Column col, double alpha, int minPeriods, bool adjust, bool ignoreNa, bool bias = false)
    {
        var v = Finite(col);
        var output = new double[v.Length];
        if (name == "mean") Windows.ExponentialMean<double>(v, alpha, adjust, ignoreNa, minPeriods, output);
        else
        {
            // var / std: exponentially weighted covariance of the series with itself
            Windows.ExponentialCovariance<double>(v, v, alpha, adjust, ignoreNa, bias, minPeriods, output);
            if (name == "std") StandardDeviation(output);
        }
        return Column.FromDoubles(output);
    }

    // ------------------------------------------------------------------------------------------ rank

    /// <summary>Ranks of the values (NaN stays NaN). Methods: average, min, max, first, dense.</summary>
    public static Column Rank(Column c, string method, bool ascending, bool pct, string naOption = "keep")
    {
        int n = c.Length;
        var order = FrameOps.SortPositions(new[] { c }, new[] { ascending }, true);
        var valid = order.Where(i => !c.IsNa(i)).ToArray();
        var res = new double[n];
        for (int i = 0; i < n; i++) res[i] = double.NaN;
        int pos = 0;
        double dense = 0;
        while (pos < valid.Length)
        {
            int end = pos + 1;
            while (end < valid.Length && Same(c, valid[pos], valid[end])) end++;
            dense++;
            for (int k = pos; k < end; k++)
            {
                res[valid[k]] = method switch
                {
                    "average" => (pos + 1 + end) / 2.0,
                    "min" => pos + 1,
                    "max" => end,
                    "first" => k + 1,
                    "dense" => dense,
                    _ => throw new FrameException($"{method} is not a valid function for rank"),
                };
            }
            pos = end;
        }
        if (naOption is "top" or "bottom")
        {
            var nas = Enumerable.Range(0, n).Where(c.IsNa).ToArray();
            if (naOption == "top") { for (int i = 0; i < n; i++) if (!double.IsNaN(res[i])) res[i] += nas.Length; for (int k = 0; k < nas.Length; k++) res[nas[k]] = method == "average" ? (1 + nas.Length) / 2.0 : method == "first" ? k + 1 : 1; }
            else for (int k = 0; k < nas.Length; k++) res[nas[k]] = method == "average" ? valid.Length + (1 + nas.Length) / 2.0 : method == "first" ? valid.Length + k + 1 : valid.Length + 1;
        }
        if (pct)
        {
            double denom = method == "dense" ? dense : res.Count(x => !double.IsNaN(x));
            for (int i = 0; i < n; i++) if (!double.IsNaN(res[i])) res[i] /= denom;
        }
        return c.Nullable ? Column.MakeNullable(Column.FromDoubles(res), res.Select(double.IsNaN).ToArray()) : Column.FromDoubles(res);
    }

    private static bool Same(Column c, int a, int b) => c.Kind switch
    {
        Kind.Category => c.Codes[a] == c.Codes[b],
        Kind.Int => c.LongAt(a) == c.LongAt(b),
        Kind.Float => c.DoubleAt(a) == c.DoubleAt(b),
        Kind.Bool => c.BoolAt(a) == c.BoolAt(b),
        Kind.Str => c.StrAt(a) == c.StrAt(b),
        _ => Ops.CompareLabels(c[a], c[b]) == 0,
    };
}
