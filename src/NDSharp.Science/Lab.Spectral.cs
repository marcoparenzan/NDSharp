// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Globalization;
using System.Numerics;

namespace NDSharp.Science;

/// <summary>Complex matrices, eigenvalues and the decompositions, on plain arrays.</summary>
public static partial class Lab
{
    // ------------------------------------------------------------------------------------------ printing

    private static string Short(double v, string format)
    {
        var s = v.ToString(format, CultureInfo.InvariantCulture);
        return s == "-0" ? "0" : s;
    }

    /// <summary>A complex number as written by hand: 3, 2i, -i, 1-2i. (<see cref="Show(Complex, string)"/> prints the Python form.)</summary>
    public static string Cx(Complex z, string format = "0.####")
    {
        string re = Short(z.Real, format), im = Short(z.Imaginary, format);
        if (im == "0") return re;
        var unit = im == "1" ? "i" : im == "-1" ? "-i" : im + "i";
        return re == "0" ? unit : re + (unit.StartsWith('-') ? "" : "+") + unit;
    }

    public static string Cx(IEnumerable<Complex> x, string format = "0.####") => "[" + string.Join("  ", x.Select(z => Cx(z, format))) + "]";

    public static string Show(Complex[,] a, string format = "0.####")
    {
        int rows = a.GetLength(0), cols = a.GetLength(1);
        if (cols == 0) return "[no columns]";
        var text = new string[rows, cols];
        var width = new int[cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                text[i, j] = Cx(a[i, j], format);
                width[j] = Math.Max(width[j], text[i, j].Length);
            }
        return string.Join("\n", Enumerable.Range(0, rows).Select(i =>
            "[ " + string.Join("  ", Enumerable.Range(0, cols).Select(j => text[i, j].PadLeft(width[j]))) + " ]"));
    }

    // ------------------------------------------------------------------------------------------ arithmetic

    private static TOut[,] Each<TIn, TOut>(TIn[,] a, Func<int, int, TOut> f)
    {
        var r = new TOut[a.GetLength(0), a.GetLength(1)];
        for (int i = 0; i < r.GetLength(0); i++)
            for (int j = 0; j < r.GetLength(1); j++) r[i, j] = f(i, j);
        return r;
    }

    private static void SameShape<T>(T[,] a, T[,] b)
    {
        if (a.GetLength(0) != b.GetLength(0) || a.GetLength(1) != b.GetLength(1)) throw new ArgumentException("the two matrices have different shapes");
    }

    private static int Side<T>(T[,] a) => a.GetLength(0) == a.GetLength(1) ? a.GetLength(0) : throw new ArgumentException("the matrix must be square");

    public static T[,] Add<T>(T[,] a, T[,] b) where T : INumberBase<T> { SameShape(a, b); return Each(a, (i, j) => a[i, j] + b[i, j]); }

    public static T[,] Subtract<T>(T[,] a, T[,] b) where T : INumberBase<T> { SameShape(a, b); return Each(a, (i, j) => a[i, j] - b[i, j]); }

    public static double[,] Scale(double k, double[,] a) => Each(a, (i, j) => k * a[i, j]);

    public static Complex[,] Scale(Complex k, Complex[,] a) => Each(a, (i, j) => k * a[i, j]);

    public static T Trace<T>(T[,] a) where T : INumberBase<T>
    {
        var sum = T.Zero;
        for (int i = 0; i < Side(a); i++) sum += a[i, i];
        return sum;
    }

    /// <summary>A multiplied by itself n times; n = 0 gives the identity.</summary>
    public static T[,] Power<T>(T[,] a, int n) where T : INumberBase<T>
    {
        ArgumentOutOfRangeException.ThrowIfNegative(n);
        var result = Each(a, (i, j) => i == j ? T.One : T.Zero);
        Side(a);
        for (var square = a; n > 0; n >>= 1)
        {
            if ((n & 1) == 1) result = Multiply(result, square);
            if (n > 1) square = Multiply(square, square);
        }
        return result;
    }

    public static Complex[,] ToComplex(double[,] a) => Each(a, (i, j) => (Complex)a[i, j]);

    public static Complex[] ToComplex(double[] x) => x.Map(v => (Complex)v);

    public static double[,] Real(Complex[,] a) => Each(a, (i, j) => a[i, j].Real);

    public static double[,] Imag(Complex[,] a) => Each(a, (i, j) => a[i, j].Imaginary);

    /// <summary>The conjugate transpose.</summary>
    public static Complex[,] Adjoint(Complex[,] a)
    {
        var r = new Complex[a.GetLength(1), a.GetLength(0)];
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++) r[j, i] = Complex.Conjugate(a[i, j]);
        return r;
    }

    public static Complex[] Column(Complex[,] a, int j) => Enumerable.Range(0, a.GetLength(0)).Select(i => a[i, j]).ToArray();

    /// <summary>The inner product, conjugate on the first vector.</summary>
    public static Complex Inner(Complex[] a, Complex[] b) => a.Map(b, (x, y) => Complex.Conjugate(x) * y).Aggregate(Complex.Zero, (s, z) => s + z);

    public static double Norm(Complex[] x) => Math.Sqrt(x.Sum(z => z.Real * z.Real + z.Imaginary * z.Imaginary));

    /// <summary>The matrix a times the conjugate transpose of b.</summary>
    public static Complex[,] Outer(Complex[] a, Complex[] b)
    {
        var r = new Complex[a.Length, b.Length];
        for (int i = 0; i < a.Length; i++)
            for (int j = 0; j < b.Length; j++) r[i, j] = a[i] * Complex.Conjugate(b[j]);
        return r;
    }

    public static double[,] Outer(double[] a, double[] b)
    {
        var r = new double[a.Length, b.Length];
        for (int i = 0; i < a.Length; i++)
            for (int j = 0; j < b.Length; j++) r[i, j] = a[i] * b[j];
        return r;
    }

    // ------------------------------------------------------------------------------------------ eigenvalues

    /// <summary>Eigenvalues (largest real part first) and unit eigenvectors: column k belongs to value k. A vector is
    /// defined up to a factor of modulus 1: here its largest component is real and positive. For a defective matrix the
    /// columns that share a value are (nearly) parallel.</summary>
    public static (Complex[] Values, Complex[,] Vectors) Eig(double[,] a) => Eig(a.Cast<double>().ToArray(), Side(a));

    public static (Complex[] Values, Complex[,] Vectors) Eig(Complex[,] a) => Eig(a.Cast<Complex>().ToArray(), Side(a));

    private static (Complex[], Complex[,]) Eig<T>(T[] flat, int n) where T : unmanaged
    {
        var (w, v) = np.Eig(NDArray.FromArray(flat, [n, n]));
        var values = w.AsType(DType.Complex128).ToArray<Complex>();
        var vectors = v.AsType(DType.Complex128).ToArray<Complex>();
        // conjugate pairs have equal real parts up to rounding: round before sorting
        var order = Enumerable.Range(0, n).OrderByDescending(k => Math.Round(values[k].Real, 9)).ThenByDescending(k => values[k].Imaginary).ToArray();
        var sorted = new Complex[n, n];
        for (int j = 0; j < n; j++)
        {
            var column = Enumerable.Range(0, n).Select(i => vectors[i * n + order[j]]).ToArray();
            var lead = Leading(column);
            var turn = Complex.Conjugate(lead) / lead.Magnitude;
            for (int i = 0; i < n; i++) sorted[i, j] = column[i] * turn;
        }
        return (order.Select(k => values[k]).ToArray(), sorted);
    }

    // the first component that is as large as any, up to rounding: a stable choice when several tie
    private static Complex Leading(Complex[] x)
    {
        var largest = x.Max(z => z.Magnitude);
        return x.First(z => z.Magnitude >= largest * (1 - 1e-9));
    }

    /// <summary>For a symmetric matrix: real eigenvalues, largest first, and orthonormal eigenvectors in the columns.</summary>
    public static (double[] Values, double[,] Vectors) EigSymmetric(double[,] a)
    {
        var (values, vectors) = EigHermitian(ToComplex(a));
        if (Imag(vectors).Cast<double>().Any(v => Math.Abs(v) > 1e-8)) throw new ArgumentException("the matrix must be symmetric");
        return (values, Real(vectors));
    }

    /// <summary>For a Hermitian matrix: real eigenvalues, largest first, and orthonormal eigenvectors in the columns.</summary>
    public static (double[] Values, Complex[,] Vectors) EigHermitian(Complex[,] a)
    {
        int n = Side(a);
        var scale = 1 + a.Cast<Complex>().Max(z => z.Magnitude);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if ((a[i, j] - Complex.Conjugate(a[j, i])).Magnitude > 1e-9 * scale) throw new ArgumentException("the matrix must be Hermitian (symmetric, if real)");
        var (w, v) = Eig(a);
        // Gram-Schmidt: needed only where eigenvalues repeat, harmless elsewhere
        var basis = new List<Complex[]>();
        for (int k = 0; k < n; k++)
        {
            var x = Orthogonalise(Column(v, k), basis);
            // two computed eigenvectors of a repeated value may be parallel: take any new direction in the same eigenspace
            for (int e = 0; Norm(x) < 1e-6 && e < n; e++)
            {
                var trial = new Complex[n];
                trial[e] = 1;
                for (int other = 0; other < n; other++)
                    if (Math.Abs(w[other].Real - w[k].Real) > 1e-7 * scale)
                        for (int r = 0; r < n; r++) trial[r] = (Multiply(a, trial)[r] - w[other].Real * trial[r]) / (w[k].Real - w[other].Real);
                x = Orthogonalise(trial, basis);
            }
            var length = Norm(x);
            x = x.Map(z => z / length);
            var lead = Leading(x);
            basis.Add(x.Map(z => z * Complex.Conjugate(lead) / lead.Magnitude));
        }
        var q = new Complex[n, n];
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) q[i, j] = basis[j][i];
        return (w.Select(z => z.Real).ToArray(), q);
    }

    private static Complex[] Orthogonalise(Complex[] x, List<Complex[]> basis)
    {
        for (int pass = 0; pass < 2; pass++)
            foreach (var q in basis)
            {
                var along = Inner(q, x);
                x = x.Map(q, (p, r) => p - along * r);
            }
        return x;
    }

    /// <summary>The coefficients of det(tI - A), highest power first (Faddeev-LeVerrier; for small matrices).</summary>
    public static double[] CharPoly(double[,] a)
    {
        int n = Side(a);
        var c = new double[n + 1];
        c[0] = 1;
        var m = Identity(n);
        for (int k = 1; k <= n; k++)
        {
            var am = Multiply(a, m);
            c[k] = -Trace(am) / k;
            m = Add(am, Scale(c[k], Identity(n)));
        }
        return c;
    }

    // ------------------------------------------------------------------------------------------ decompositions

    /// <summary>A = U diag(S) Vt, thin form: with k = min(rows, columns), U has k columns and Vt k rows. S is not negative
    /// and decreases. The sign of each pair of singular vectors is chosen so that the largest component of u is positive.</summary>
    public static (double[,] U, double[] S, double[,] Vt) Svd(double[,] a)
    {
        int rows = a.GetLength(0), cols = a.GetLength(1), k = Math.Min(rows, cols);
        var r = np.Svd(NDArray.FromArray(a.Cast<double>().ToArray(), [rows, cols]), fullMatrices: false);
        double[] u = r.U.AsType(DType.Float64).ToArray<double>(), s = r.S.AsType(DType.Float64).ToArray<double>(), vt = r.Vt.AsType(DType.Float64).ToArray<double>();
        var left = new double[rows, k];
        var right = new double[k, cols];
        for (int j = 0; j < k; j++)
        {
            var column = Enumerable.Range(0, rows).Select(i => (Complex)u[i * k + j]).ToArray();
            double sign = Leading(column).Real < 0 ? -1 : 1;
            for (int i = 0; i < rows; i++) left[i, j] = sign * u[i * k + j];
            for (int i = 0; i < cols; i++) right[j, i] = sign * vt[j * cols + i];
        }
        return (left, s, right);
    }

    /// <summary>The lower triangular L with A = L Lᵀ, for a symmetric positive definite matrix.</summary>
    public static double[,] Cholesky(double[,] a)
    {
        int n = Side(a);
        var l = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                if (Math.Abs(a[i, j] - a[j, i]) > 1e-9 * (1 + Math.Abs(a[i, j]))) throw new ArgumentException("the matrix must be symmetric");
                double sum = a[i, j];
                for (int k = 0; k < j; k++) sum -= l[i, k] * l[j, k];
                if (i == j)
                {
                    if (sum <= 1e-12 * Math.Abs(a[i, i])) throw new ArgumentException("the matrix is not positive definite");
                    l[i, i] = Math.Sqrt(sum);
                }
                else l[i, j] = sum / l[j, j];
            }
        return l;
    }

    /// <summary>f applied to a symmetric matrix through its eigenvalues: f(A) = Q diag(f(λ)) Qᵀ.</summary>
    public static double[,] MatrixFunction(double[,] a, Func<double, double> f)
    {
        var (values, q) = EigSymmetric(a);
        var scaled = Each(q, (i, j) => q[i, j] * f(values[j]));
        if (scaled.Cast<double>().Any(v => !double.IsFinite(v))) throw new ArgumentException("f is not defined on every eigenvalue");
        return Multiply(scaled, Transpose(q));
    }

    /// <summary>f applied to a Hermitian matrix through its eigenvalues; f may return complex values.</summary>
    public static Complex[,] MatrixFunction(Complex[,] a, Func<double, Complex> f)
    {
        var (values, q) = EigHermitian(a);
        var scaled = Each(q, (i, j) => q[i, j] * f(values[j]));
        return Multiply(scaled, Adjoint(q));
    }

    /// <summary>The exponential of a complex matrix, by scaling, Taylor series and squaring.</summary>
    public static Complex[,] Expm(Complex[,] a)
    {
        int n = Side(a);
        double norm = Enumerable.Range(0, n).Max(j => Enumerable.Range(0, n).Sum(i => a[i, j].Magnitude));
        int s = norm > 0.5 ? (int)Math.Ceiling(Math.Log2(norm / 0.5)) : 0;
        var small = Scale((Complex)Math.Pow(2, -s), a);
        var term = Each(a, (i, j) => i == j ? Complex.One : Complex.Zero);
        var sum = term;
        for (int k = 1; k <= 18; k++)
        {
            term = Scale((Complex)(1.0 / k), Multiply(term, small));
            sum = Add(sum, term);
        }
        for (int i = 0; i < s; i++) sum = Multiply(sum, sum);
        return sum;
    }

    /// <summary>The matrix of the discrete Fourier transform of size n: F[j,k] = exp(-2πi jk/n).</summary>
    public static Complex[,] DftMatrix(int n)
    {
        var f = new Complex[n, n];
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++) f[j, k] = Complex.FromPolarCoordinates(1, -2 * Math.PI * (j * (long)k % n) / n);
        return f;
    }
}
