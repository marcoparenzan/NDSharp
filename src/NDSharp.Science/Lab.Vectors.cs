// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Globalization;
using System.Numerics;

namespace NDSharp.Science;

/// <summary>Functions a notebook cell calls by bare name. This part builds and reduces vectors.</summary>
public static partial class Lab
{
    public static double[] Linspace(double start, double stop, int count = 50)
    {
        var x = new double[count];
        for (int i = 0; i < count; i++) x[i] = count == 1 ? start : start + (stop - start) * i / (count - 1);
        if (count > 1) x[count - 1] = stop;
        return x;
    }

    public static double[] Logspace(double start, double stop, int count = 50) => Linspace(start, stop, count).Map(v => Math.Pow(10, v));

    /// <summary>start, start + step, ... up to but not including stop.</summary>
    public static double[] Arange(double start, double stop, double step = 1)
    {
        var count = Math.Max(0, (int)Math.Ceiling((stop - start) / step));
        var x = new double[count];
        for (int i = 0; i < count; i++) x[i] = start + i * step;
        return x;
    }

    public static double[] Arange(int count) => Arange(0, count);
    public static double[] Zeros(int count) => new double[count];
    public static double[] Ones(int count) => Full(count, 1);
    public static double[] Full(int count, double value) { var x = new double[count]; Array.Fill(x, value); return x; }
    public static T[] Concat<T>(params T[][] parts) => parts.SelectMany(p => p).ToArray();

    public static TOut[] Map<TIn, TOut>(this TIn[] x, Func<TIn, TOut> f)
    {
        var y = new TOut[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = f(x[i]);
        return y;
    }

    public static TOut[] Map<TA, TB, TOut>(this TA[] a, TB[] b, Func<TA, TB, TOut> f)
    {
        if (a.Length != b.Length) throw new ArgumentException($"the vectors have {a.Length} and {b.Length} elements");
        var y = new TOut[a.Length];
        for (int i = 0; i < a.Length; i++) y[i] = f(a[i], b[i]);
        return y;
    }

    public static double[] Abs(double[] x) => x.Map(Math.Abs);
    public static double[] Abs(Complex[] x) => x.Map(Complex.Abs);
    public static double[] Real(Complex[] x) => x.Map(z => z.Real);
    public static double[] Imag(Complex[] x) => x.Map(z => z.Imaginary);
    public static double[] Angle(Complex[] x) => x.Map(z => z.Phase);
    public static double Degrees(double radians) => radians * 180 / Math.PI;
    public static double[] Degrees(double[] radians) => radians.Map(Degrees);
    public static double Radians(double degrees) => degrees * Math.PI / 180;
    /// <summary>Gain in decibels, 20 log10 |x|.</summary>
    public static double[] Db(Complex[] x) => x.Map(z => 20 * Math.Log10(z.Magnitude));
    public static double[] Db(double[] x) => x.Map(v => 20 * Math.Log10(Math.Abs(v)));
    public static double Db(Complex z) => 20 * Math.Log10(z.Magnitude);

    /// <summary>The phase of a frequency response without the jumps of 360 degrees, in radians.</summary>
    public static double[] UnwrappedPhase(Complex[] h)
    {
        var phase = new double[h.Length];
        for (int i = 0; i < h.Length; i++) phase[i] = i == 0 ? h[0].Phase : phase[i - 1] + (h[i] / h[i - 1]).Phase;
        return phase;
    }

    public static double[] Diff(double[] x) { var y = new double[Math.Max(0, x.Length - 1)]; for (int i = 0; i < y.Length; i++) y[i] = x[i + 1] - x[i]; return y; }
    public static double[] CumSum(double[] x) { var y = new double[x.Length]; double s = 0; for (int i = 0; i < x.Length; i++) y[i] = s += x[i]; return y; }

    public static double Norm(double[] x) => Math.Sqrt(x.Sum(v => v * v));
    public static double Rms(double[] x) => Math.Sqrt(x.Sum(v => v * v) / x.Length);
    public static double Std(double[] x) { var m = x.Average(); return Math.Sqrt(x.Sum(v => (v - m) * (v - m)) / x.Length); }
    public static double Median(double[] x) { var s = x.OrderBy(v => v).ToArray(); return s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2; }

    public static int ArgMax(double[] x) { int k = 0; for (int i = 1; i < x.Length; i++) if (x[i] > x[k]) k = i; return k; }
    public static int ArgMin(double[] x) { int k = 0; for (int i = 1; i < x.Length; i++) if (x[i] < x[k]) k = i; return k; }

    /// <summary>The indices for which the condition holds.</summary>
    public static int[] Find(double[] x, Func<double, bool> condition) => Enumerable.Range(0, x.Length).Where(i => condition(x[i])).ToArray();
    public static int[] Find(int count, Func<int, bool> condition) => Enumerable.Range(0, count).Where(condition).ToArray();
    public static T[] At<T>(this T[] x, int[] indices) => indices.Map(i => x[i]);

    /// <summary>Linear interpolation of (xp, fp), xp increasing; outside it the end values, or left and right.</summary>
    public static double Interp(double x, double[] xp, double[] fp, double? left = null, double? right = null)
    {
        int n = xp.Length;
        if (x < xp[0]) return left ?? fp[0];
        if (x > xp[n - 1]) return right ?? fp[n - 1];
        if (x == xp[n - 1]) return fp[n - 1];
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) { int m = (lo + hi) / 2; if (xp[m] <= x) lo = m; else hi = m; }
        return xp[hi] == xp[lo] ? fp[lo] : fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / (xp[hi] - xp[lo]);
    }

    public static double[] Interp(double[] x, double[] xp, double[] fp, double? left = null, double? right = null) => x.Map(v => Interp(v, xp, fp, left, right));

    public static double Trapz(double[] y, double[] x) { double s = 0; for (int i = 1; i < y.Length; i++) s += (y[i] + y[i - 1]) / 2 * (x[i] - x[i - 1]); return s; }
    public static double Trapz(double[] y, double dx = 1) { double s = 0; for (int i = 1; i < y.Length; i++) s += (y[i] + y[i - 1]) / 2 * dx; return s; }

    /// <summary>The running integral of y over x, starting from zero.</summary>
    public static double[] CumTrapz(double[] y, double[] x) { var s = new double[y.Length]; for (int i = 1; i < y.Length; i++) s[i] = s[i - 1] + (y[i] + y[i - 1]) / 2 * (x[i] - x[i - 1]); return s; }

    /// <summary>A list of numbers on one line, for printing.</summary>
    public static string Show(IEnumerable<double> x, string format = "F4") => "[" + string.Join(" ", x.Select(v => Unsigned(v.ToString(format, CultureInfo.InvariantCulture)))) + "]";
    // a tiny negative number rounds to "-0" or "-0.0000": the sign says nothing there
    private static string Unsigned(string s) => s.StartsWith('-') && s.Skip(1).All(c => c is '0' or '.') ? s[1..] : s;

    public static string Show(IEnumerable<int> x) => "[" + string.Join(" ", x) + "]";
    public static string Show(IEnumerable<Complex> x, string format = "G6") => "[" + string.Join(", ", x.Select(z => Show(z, format))) + "]";
    public static string Show(Complex z, string format = "G6")
        => $"{z.Real.ToString(format, CultureInfo.InvariantCulture)}{(z.Imaginary < 0 ? "-" : "+")}{Math.Abs(z.Imaginary).ToString(format, CultureInfo.InvariantCulture)}j";

    public static void Check(bool condition, string what) { if (!condition) throw new InvalidOperationException("check failed: " + what); }
}
