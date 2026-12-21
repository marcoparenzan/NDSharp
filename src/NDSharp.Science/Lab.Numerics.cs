// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Numerics;

namespace NDSharp.Science;

/// <summary>The result of an ODE: the instants, and one series for each state (Y[k][i] is state k at T[i]).</summary>
public sealed record OdeSolution(double[] T, double[][] Y);

public static partial class Lab
{
    private static readonly double[] C45 = [0, 1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1, 1];
    private static readonly double[][] A45 =
    [
        [], [1.0 / 5], [3.0 / 40, 9.0 / 40], [44.0 / 45, -56.0 / 15, 32.0 / 9], [19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729],
        [9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656], [35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84]
    ];
    private static readonly double[] E45 = [71.0 / 57600, 0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200, 22.0 / 525, -1.0 / 40];

    /// <summary>y' = f(t, y) from t0 to t1 with the Dormand-Prince pair of orders 4 and 5 and an adaptive step.</summary>
    public static OdeSolution Ode(Func<double, double[], double[]> f, double t0, double t1, double[] y0,
        double rtol = 1e-3, double atol = 1e-6, double? maxStep = null, double[]? tEval = null)
    {
        double length = Math.Abs(t1 - t0), sign = t1 > t0 ? 1 : -1;
        if (length == 0) throw new ArgumentException("the two times of an ODE must differ");
        double biggest = maxStep ?? length / 10, h = Math.Min(length / 1000, biggest), time = t0;
        int n = y0.Length, i = 0;
        var y = (double[])y0.Clone();
        var everyStep = tEval is null;
        var targets = tEval ?? [t1];
        var times = new List<double>();
        var states = new List<double[]>();
        if (everyStep) { times.Add(t0); states.Add(y); }
        while (i < targets.Length && targets[i] == t0) { times.Add(t0); states.Add(y); i++; }

        var k = new double[7][];
        k[0] = (double[])f(time, y).Clone();
        for (int steps = 0; i < targets.Length; steps++)
        {
            if (steps > 1_000_000) throw new InvalidOperationException("too many steps: the problem may be stiff");
            var target = targets[i];
            var step = Math.Min(h, biggest);
            var lands = step >= Math.Abs(target - time) * (1 - 1e-12);
            if (lands) step = Math.Abs(target - time);
            var signed = sign * step;
            var trial = y;
            for (int stage = 1; stage < 7; stage++)
            {
                trial = (double[])y.Clone();
                for (int j = 0; j < A45[stage].Length; j++)
                    if (A45[stage][j] != 0)
                        for (int m = 0; m < n; m++) trial[m] += signed * A45[stage][j] * k[j][m];
                k[stage] = (double[])f(time + C45[stage] * signed, trial).Clone();
            }
            double error = 0;
            for (int m = 0; m < n; m++)
            {
                double e = 0;
                for (int j = 0; j < 7; j++) e += E45[j] * k[j][m];
                if (double.IsNaN(e)) throw new InvalidOperationException("the solution is not a number");
                var scale = Math.Max(atol, rtol * Math.Max(Math.Abs(y[m]), Math.Abs(trial[m])));
                error = Math.Max(error, Math.Abs(signed * e) / scale);
            }
            if (error <= 1)
            {
                time = lands ? target : time + signed;
                y = trial;
                k[0] = k[6];
                if (everyStep || lands) { times.Add(time); states.Add(y); }
                if (lands) i++;
            }
            var factor = error == 0 ? 5 : Math.Min(5, Math.Max(0.2, 0.9 * Math.Pow(error, -0.2)));
            h = lands && error <= 1 ? Math.Max(h, step * factor) : step * factor;
            if (h < 1e-14 * Math.Max(Math.Abs(time), length)) throw new InvalidOperationException($"the step became too small at t = {time}");
        }
        return new OdeSolution(times.ToArray(), Enumerable.Range(0, n).Select(m => states.Select(s => s[m]).ToArray()).ToArray());
    }

    /// <summary>A root of f between a and b, where f changes sign.</summary>
    public static double FindRoot(Func<double, double> f, double a, double b)
    {
        double lo = a, hi = b, flo = f(lo), fhi = f(hi);
        if (flo == 0) return lo;
        if (fhi == 0) return hi;
        if ((flo > 0) == (fhi > 0)) throw new ArgumentException("f(a) and f(b) must have different signs");
        var root = Math.Abs(flo) < Math.Abs(fhi) ? lo : hi;
        for (int i = 0; i < 200; i++)
        {
            if (Math.Abs(hi - lo) <= 4 * 2.220446049250313e-16 * Math.Max(Math.Abs(root), 1e-300)) break;
            var x = hi - fhi * (hi - lo) / (fhi - flo);
            if (i % 3 == 2 || !(Math.Min(lo, hi) < x && x < Math.Max(lo, hi))) x = 0.5 * (lo + hi);
            var fx = f(x);
            if (double.IsNaN(fx)) throw new InvalidOperationException("the function returned NaN");
            root = x;
            if (fx == 0) break;
            if ((fx > 0) == (flo > 0)) { lo = x; flo = fx; }
            else { hi = x; fhi = fx; }
        }
        return root;
    }

    /// <summary>Newton's method with a numeric Jacobian for a system f(x) = 0.</summary>
    public static double[] SolveSystem(Func<double[], double[]> f, double[] x0)
    {
        var x = (double[])x0.Clone();
        int n = x.Length;
        var fx = f(x);
        for (int iteration = 0; iteration < 200; iteration++)
        {
            var jacobian = new double[n, n];
            for (int j = 0; j < n; j++)
            {
                var d = 1.49e-8 * Math.Max(1, Math.Abs(x[j]));
                var moved = (double[])x.Clone();
                moved[j] += d;
                var fm = f(moved);
                for (int i = 0; i < n; i++) jacobian[i, j] = (fm[i] - fx[i]) / d;
            }
            var dx = Solve(jacobian, fx.Map(v => -v));
            double scale = 1;
            while (scale > 1e-4 && Norm(f(x.Map(dx, (a, b) => a + scale * b))) > Norm(fx)) scale /= 2;
            x = x.Map(dx, (a, b) => a + scale * b);
            fx = f(x);
            if (scale * Norm(dx) <= 1.49e-8 * (Norm(x) + 1.49e-8)) return x;
        }
        throw new InvalidOperationException("the system did not converge");
    }

    private static readonly double[] Nodes = [0.991455371120812639, 0.949107912342758525, 0.864864423359769073, 0.741531185599394440, 0.586087235467691130, 0.405845151377397167, 0.207784955007898468];
    private static readonly double[] Kronrod = [0.022935322010529225, 0.063092092629978553, 0.104790010322250184, 0.140653259715525919, 0.169004726639267903, 0.190350578064785410, 0.204432940075298892, 0.209482141084727828];
    private static readonly double[] Gauss = [0.129484966168869693, 0.279705391489276668, 0.381830050505118945, 0.417959183673469388];

    /// <summary>The integral of f from a to b (Gauss-Kronrod 7-15, adaptive).</summary>
    public static double Integral(Func<double, double> f, double a, double b)
    {
        (double Error, double From, double To, double Value) Panel(double x0, double x1)
        {
            double c = 0.5 * (x0 + x1), h = 0.5 * (x1 - x0), middle = f(c), k = Kronrod[7] * middle, g = Gauss[3] * middle;
            for (int i = 0; i < 7; i++)
            {
                var pair = f(c - h * Nodes[i]) + f(c + h * Nodes[i]);
                k += Kronrod[i] * pair;
                if (i % 2 == 1) g += Gauss[i / 2] * pair;
            }
            return (Math.Abs((k - g) * h), x0, x1, k * h);
        }

        var panels = Enumerable.Range(0, 10).Select(i => Panel(a + (b - a) * i / 10, a + (b - a) * (i + 1) / 10)).ToList();
        while (true)
        {
            double total = panels.Sum(p => p.Value), bad = panels.Sum(p => p.Error);
            if (bad <= Math.Max(1.49e-8, 1.49e-8 * Math.Abs(total)) || panels.Count >= 2000) return total;
            var worst = 0;
            for (int i = 1; i < panels.Count; i++) if (panels[i].Error > panels[worst].Error) worst = i;
            var (_, from, to, _) = panels[worst];
            var mid = 0.5 * (from + to);
            panels[worst] = Panel(from, mid);
            panels.Add(Panel(mid, to));
        }
    }

    // ------------------------------------------------------------------------------------------ linear algebra

    public static double[,] Matrix(params double[][] rows)
    {
        var m = new double[rows.Length, rows[0].Length];
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[0].Length; j++) m[i, j] = rows[i][j];
        return m;
    }

    public static Complex[,] ComplexMatrix(params Complex[][] rows)
    {
        var m = new Complex[rows.Length, rows[0].Length];
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[0].Length; j++) m[i, j] = rows[i][j];
        return m;
    }

    public static double[,] Identity(int n) { var m = new double[n, n]; for (int i = 0; i < n; i++) m[i, i] = 1; return m; }

    public static T[,] Multiply<T>(T[,] a, T[,] b) where T : INumberBase<T>
    {
        var c = new T[a.GetLength(0), b.GetLength(1)];
        for (int i = 0; i < c.GetLength(0); i++)
            for (int j = 0; j < c.GetLength(1); j++)
            {
                var s = T.Zero;
                for (int k = 0; k < a.GetLength(1); k++) s += a[i, k] * b[k, j];
                c[i, j] = s;
            }
        return c;
    }

    public static T[] Multiply<T>(T[,] a, T[] x) where T : INumberBase<T>
    {
        var y = new T[a.GetLength(0)];
        for (int i = 0; i < y.Length; i++)
        {
            var s = T.Zero;
            for (int k = 0; k < x.Length; k++) s += a[i, k] * x[k];
            y[i] = s;
        }
        return y;
    }

    // Gauss-Jordan elimination with partial pivoting.
    private static (T[,] A, T[,] B, int Swaps, int Rank) Eliminate<T>(T[,] matrix, T[,] right, Func<T, double> size) where T : INumberBase<T>
    {
        var a = (T[,])matrix.Clone();
        var b = (T[,])right.Clone();
        int rows = a.GetLength(0), cols = a.GetLength(1), swaps = 0, rank = 0;
        double largest = 0;
        foreach (var v in a) largest = Math.Max(largest, size(v));
        for (int col = 0; col < cols && rank < rows; col++)
        {
            var pivot = rank;
            for (int i = rank + 1; i < rows; i++) if (size(a[i, col]) > size(a[pivot, col])) pivot = i;
            if (size(a[pivot, col]) <= largest * Math.Max(rows, cols) * 2.220446049250313e-16) continue;
            if (pivot != rank)
            {
                swaps++;
                for (int j = 0; j < cols; j++) (a[pivot, j], a[rank, j]) = (a[rank, j], a[pivot, j]);
                for (int j = 0; j < b.GetLength(1); j++) (b[pivot, j], b[rank, j]) = (b[rank, j], b[pivot, j]);
            }
            for (int i = 0; i < rows; i++)
            {
                if (i == rank || a[i, col] == T.Zero) continue;
                var factor = a[i, col] / a[rank, col];
                for (int j = col; j < cols; j++) a[i, j] -= factor * a[rank, j];
                for (int j = 0; j < b.GetLength(1); j++) b[i, j] -= factor * b[rank, j];
            }
            rank++;
        }
        return (a, b, swaps, rank);
    }

    private static T[,] SolveMany<T>(T[,] a, T[,] b, Func<T, double> size) where T : INumberBase<T>
    {
        var n = a.GetLength(0);
        var (u, x, _, rank) = Eliminate(a, b, size);
        if (rank < n) throw new InvalidOperationException("the matrix is singular");
        for (int i = 0; i < n; i++)
            for (int j = 0; j < x.GetLength(1); j++) x[i, j] /= u[i, i];
        return x;
    }

    private static T[,] Column<T>(T[] v) { var m = new T[v.Length, 1]; for (int i = 0; i < v.Length; i++) m[i, 0] = v[i]; return m; }
    private static T[] FirstColumn<T>(T[,] m) => Enumerable.Range(0, m.GetLength(0)).Select(i => m[i, 0]).ToArray();

    /// <summary>The solution of the linear system a x = b.</summary>
    public static double[] Solve(double[,] a, double[] b) => FirstColumn(SolveMany(a, Column(b), Math.Abs));
    public static Complex[] Solve(Complex[,] a, Complex[] b) => FirstColumn(SolveMany(a, Column(b), Complex.Abs));
    public static double[,] Inverse(double[,] a) => SolveMany(a, Identity(a.GetLength(0)), Math.Abs);
    public static int MatrixRank(double[,] a) => Eliminate(a, new double[a.GetLength(0), 1], Math.Abs).Rank;

    public static double Det(double[,] a)
    {
        var (u, _, swaps, rank) = Eliminate(a, new double[a.GetLength(0), 1], Math.Abs);
        if (rank < a.GetLength(0)) return 0;
        double d = swaps % 2 == 0 ? 1 : -1;
        for (int i = 0; i < a.GetLength(0); i++) d *= u[i, i];
        return d;
    }

    public static Complex[] Eigenvalues(double[,] a)
    {
        var flat = a.Cast<double>().ToArray();
        return np.Eigvals(NDArray.FromArray(flat, [a.GetLength(0), a.GetLength(1)])).AsType(DType.Complex128).ToArray<Complex>();
    }

    /// <summary>The matrix exponential (scaling and squaring, Pade approximant of order 13).</summary>
    public static double[,] Expm(double[,] matrix)
    {
        double[] b = [64764752532480000, 32382376266240000, 7771770303897600, 1187353796428800, 129060195264000, 10559470521600, 670442572800, 33522128640, 1323241920, 40840800, 960960, 16380, 182, 1];
        int n = matrix.GetLength(0);
        double norm = Enumerable.Range(0, n).Max(j => Enumerable.Range(0, n).Sum(i => Math.Abs(matrix[i, j])));
        int s = norm > 5.37 ? Math.Max(0, (int)Math.Ceiling(Math.Log2(norm / 5.37))) : 0;
        static double[,] Sum(params (double K, double[,] M)[] terms)
        {
            var r = new double[terms[0].M.GetLength(0), terms[0].M.GetLength(1)];
            foreach (var (k, m) in terms)
                for (int i = 0; i < r.GetLength(0); i++)
                    for (int j = 0; j < r.GetLength(1); j++) r[i, j] += k * m[i, j];
            return r;
        }
        var a = Sum((Math.Pow(2, -s), matrix));
        var one = Identity(n);
        var a2 = Multiply(a, a);
        var a4 = Multiply(a2, a2);
        var a6 = Multiply(a2, a4);
        var u = Multiply(a, Sum((1, Multiply(a6, Sum((b[13], a6), (b[11], a4), (b[9], a2)))), (b[7], a6), (b[5], a4), (b[3], a2), (b[1], one)));
        var v = Sum((1, Multiply(a6, Sum((b[12], a6), (b[10], a4), (b[8], a2)))), (b[6], a6), (b[4], a4), (b[2], a2), (b[0], one));
        var x = SolveMany(Sum((1, v), (-1, u)), Sum((1, v), (1, u)), Math.Abs);
        for (int i = 0; i < s; i++) x = Multiply(x, x);
        return x;
    }

    // ------------------------------------------------------------------------------------------ polynomials

    /// <summary>The value of the polynomial with coefficients p (highest power first).</summary>
    public static double PolyVal(double[] p, double x) => p.Aggregate(0.0, (y, c) => y * x + c);
    public static Complex PolyVal(double[] p, Complex x) => p.Aggregate(Complex.Zero, (y, c) => y * x + c);
    public static double[] PolyVal(double[] p, double[] x) => x.Map(v => PolyVal(p, v));
    public static Complex[] PolyVal(double[] p, Complex[] x) => x.Map(v => PolyVal(p, v));

    public static Complex[] Roots(params double[] p)
    {
        var c = p.SkipWhile(v => v == 0).ToArray();
        var zeros = c.Reverse().TakeWhile(v => v == 0).Count();
        c = c[..^zeros];
        var n = c.Length - 1;
        var found = Array.Empty<Complex>();
        if (n > 0)
        {
            var companion = new double[n, n];
            for (int j = 0; j < n; j++) companion[0, j] = -c[j + 1] / c[0];
            for (int i = 1; i < n; i++) companion[i, i - 1] = 1;
            found = Eigenvalues(companion);
        }
        return found.Concat(Enumerable.Repeat(Complex.Zero, zeros)).ToArray();
    }

    /// <summary>The coefficients of the monic polynomial with the given roots (the imaginary parts cancel for conjugate pairs).</summary>
    public static double[] Poly(params Complex[] roots)
    {
        var c = new Complex[] { 1 };
        foreach (var r in roots)
        {
            var next = new Complex[c.Length + 1];
            for (int i = 0; i < c.Length; i++) { next[i] += c[i]; next[i + 1] -= r * c[i]; }
            c = next;
        }
        return Real(c);
    }

    /// <summary>Least-squares polynomial of the given degree, highest power first (QR of the scaled Vandermonde matrix).</summary>
    public static double[] PolyFit(double[] x, double[] y, int degree)
    {
        int n = degree + 1;
        var q = Enumerable.Range(0, n).Select(k => x.Map(v => Math.Pow(v, degree - k))).ToArray();
        var scale = q.Map(Norm);
        for (int k = 0; k < n; k++) q[k] = q[k].Map(v => v / scale[k]);
        var r = new double[n, n];
        var rhs = new double[n];
        var rest = (double[])y.Clone();
        for (int k = 0; k < n; k++)
        {
            r[k, k] = Norm(q[k]);
            var unit = q[k].Map(v => v / r[k, k]);
            for (int j = k + 1; j < n; j++)
            {
                r[k, j] = unit.Map(q[j], (a, b) => a * b).Sum();
                var overlap = r[k, j];
                q[j] = q[j].Map(unit, (a, b) => a - overlap * b);
            }
            var part = rhs[k] = unit.Map(rest, (a, b) => a * b).Sum();
            rest = rest.Map(unit, (a, b) => a - part * b);
        }
        var c = new double[n];
        for (int k = n - 1; k >= 0; k--)
        {
            var s = rhs[k];
            for (int j = k + 1; j < n; j++) s -= r[k, j] * c[j];
            c[k] = s / r[k, k];
        }
        return c.Map(scale, (a, b) => a / b);
    }

    // ------------------------------------------------------------------------------------------ signals

    public static Complex[] Spectrum(double[] x) => Transform(x.Map(v => new Complex(v, 0)), false);
    public static Complex[] Spectrum(Complex[] x) => Transform(x, false);
    public static Complex[] InverseSpectrum(Complex[] x) => Transform(x, true);

    private static Complex[] Transform(Complex[] x, bool inverse)
    {
        var a = NDArray.FromArray(x, [x.Length]);
        return (inverse ? Fft.IFFT(a) : Fft.FFT(a)).ToArray<Complex>();
    }

    public static double[] Convolve(double[] a, double[] b)
    {
        var c = new double[a.Length + b.Length - 1];
        for (int i = 0; i < a.Length; i++)
            for (int j = 0; j < b.Length; j++) c[i + j] += a[i] * b[j];
        return c;
    }

    /// <summary>The difference equation a0 y[n] = b0 x[n] + b1 x[n-1] + ... - a1 y[n-1] - ...</summary>
    public static double[] Filter(double[] b, double[] a, double[] x)
    {
        int n = Math.Max(a.Length, b.Length);
        var bn = new double[n];
        var an = new double[n];
        for (int i = 0; i < b.Length; i++) bn[i] = b[i] / a[0];
        for (int i = 0; i < a.Length; i++) an[i] = a[i] / a[0];
        var z = new double[n];
        var y = new double[x.Length];
        for (int k = 0; k < x.Length; k++)
        {
            var value = bn[0] * x[k] + z[0];
            for (int i = 1; i < n; i++) z[i - 1] = bn[i] * x[k] + z[i] - an[i] * value;
            y[k] = value;
        }
        return y;
    }

    public static double[] Hann(int count) => count > 1 ? Arange(count).Map(i => 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (count - 1))) : Ones(count);
    public static double[] Hamming(int count) => count > 1 ? Arange(count).Map(i => 0.54 - 0.46 * Math.Cos(2 * Math.PI * i / (count - 1))) : Ones(count);

    // ------------------------------------------------------------------------------------------ random

    // The generator and the Box-Muller transform of PySharp's numpy, so that the same seed gives the same numbers.
    private static System.Random random = new();

    public static void Seed(int seed) => random = new System.Random(seed);
    public static double Rand() => random.NextDouble();
    public static double[] Rand(int count) => Arange(count).Map(_ => random.NextDouble());

    public static double Randn()
    {
        double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    public static double[] Randn(int count) => Arange(count).Map(_ => Randn());
}
