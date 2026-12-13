// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.LinearAlgebra;

namespace NDSharp;

/// <summary><c>numpy.linalg</c>: dense solvers and decompositions. All maths is done in double and the
/// result rounded back to float32 for float32 input (numpy's own LAPACK would compute in float32; the
/// difference is at rounding level). Stacked matrices (leading batch dimensions) are supported.</summary>
public static partial class np
{
    private static DType LinalgType(NDArray a)
    {
        if (a.DType is DType.Float32) return DType.Float32;
        if (a.DType is DType.Float64 || !a.DType.IsFloat()) return DType.Float64;
        return DType.Float32; // float16 inputs are computed in float32
    }

    private static void RequireSquareStack(NDArray a, string name)
    {
        if (a.Ndim < 2)
            throw new NDLinAlgException($"{a.Ndim}-dimensional array given. Array must be at least two-dimensional");
        if (a.Shape[^1] != a.Shape[^2])
            throw new NDLinAlgException("Last 2 dimensions of the array must be square");
    }

    /// <summary>The matrices of a stack as row-major arrays of the type the computation is made in.</summary>
    private static (T[][] mats, int[] batch, int r, int c) Matrices<T>(NDArray a) where T : unmanaged, IFloatingPointIeee754<T>
    {
        int r = a.Shape[^2], c = a.Shape[^1];
        var batch = a.Shape[..^2];
        var flat = a.ToArray<T>();
        int count = NDArray.SizeOf(batch);
        var mats = new T[count][];
        for (int i = 0; i < count; i++)
        {
            mats[i] = new T[r * c];
            Array.Copy(flat, i * r * c, mats[i], 0, r * c);
        }
        return (mats, batch, r, c);
    }

    private static NDArray FromMatrices<T>(T[][] mats, int[] batch, int r, int c) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var flat = new T[mats.Length * r * c];
        for (int i = 0; i < mats.Length; i++) Array.Copy(mats[i], 0, flat, i * r * c, r * c);
        return new NDArray(DTypes.FromClrType(typeof(T)), flat, batch.Concat(new[] { r, c }).ToArray());
    }

    public static NDArray Inv(NDArray a)
    {
        RequireSquareStack(a, "inv");
        return Dispatch.Float<Inversion, NDArray>(LinalgType(a), new(a));
    }

    private readonly struct Inversion(NDArray a) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var (mats, batch, n, _) = Matrices<T>(a);
            var result = new T[mats.Length][];
            for (int t = 0; t < mats.Length; t++)
            {
                var lu = (T[])mats[t].Clone();
                var piv = new int[n];
                if (DenseLinearAlgebra.Lu(lu, n, piv)) throw new NDLinAlgException("Singular matrix");
                var inv = new T[n * n];
                for (int i = 0; i < n; i++) inv[i * n + i] = T.One;
                DenseLinearAlgebra.LuSolve(lu, n, piv, inv, n);
                result[t] = inv;
            }
            return FromMatrices(result, batch, n, n);
        }
    }

    /// <summary>numpy <c>linalg.solve(a, b)</c>; <paramref name="b"/> is a vector (n) or matrix (n, k).</summary>
    public static NDArray Solve(NDArray a, NDArray b)
    {
        RequireSquareStack(a, "solve");
        int n = a.Shape[^1];
        bool vec = b.Ndim == 1 || (b.Ndim == a.Ndim - 1 && b.Shape[^1] == n && a.Ndim > 2);
        var bm = vec ? ExpandDims(b, -1) : b;
        if (bm.Shape[^2] != n)
            throw new NDValueException("solve: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (m,m),(m,n)->(m,n) (size " + bm.Shape[^2] + " is different from " + n + ")");
        var res = Dispatch.Float<Solution, NDArray>(LinalgType(a), new(a, bm));
        return vec ? Squeeze(res, res.Ndim - 1) : res;
    }

    private readonly struct Solution(NDArray a, NDArray bm) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            int n = a.Shape[^1], k = bm.Shape[^1];
            var dt = DTypes.FromClrType(typeof(T));
            var batchShape = Broadcasting.Shape(a.Shape[..^2], bm.Shape[..^2]);
            int count = NDArray.SizeOf(batchShape);
            var aFull = Broadcasting.BroadcastTo(a.CastTo(dt), batchShape.Concat(new[] { n, n }).ToArray()).Copy().ToArray<T>();
            var bFull = Broadcasting.BroadcastTo(bm.CastTo(dt), batchShape.Concat(new[] { n, k }).ToArray()).Copy().ToArray<T>();
            for (int t = 0; t < count; t++)
            {
                var lu = new T[n * n];
                Array.Copy(aFull, t * n * n, lu, 0, n * n);
                var piv = new int[n];
                if (DenseLinearAlgebra.Lu(lu, n, piv)) throw new NDLinAlgException("Singular matrix");
                var rhs = new T[n * k];
                Array.Copy(bFull, t * n * k, rhs, 0, n * k);
                DenseLinearAlgebra.LuSolve(lu, n, piv, rhs, k);
                Array.Copy(rhs, 0, bFull, t * n * k, n * k);
            }
            return new NDArray(dt, bFull, batchShape.Concat(new[] { n, k }).ToArray());
        }
    }

    /// <summary>numpy <c>linalg.slogdet</c>: (sign, log|det|).</summary>
    public static (NDArray sign, NDArray logdet) SlogDet(NDArray a)
    {
        RequireSquareStack(a, "slogdet");
        return Dispatch.Float<LogDeterminant, (NDArray, NDArray)>(LinalgType(a), new(a));
    }

    private readonly struct LogDeterminant(NDArray a) : IFloatVisitor<(NDArray, NDArray)>
    {
        public (NDArray, NDArray) Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var (mats, batch, n, _) = Matrices<T>(a);
            var signs = new T[mats.Length];
            var logs = new T[mats.Length];
            for (int t = 0; t < mats.Length; t++)
                (signs[t], logs[t]) = DenseLinearAlgebra.SignAndLogDeterminant<T>(mats[t], n);
            var dt = DTypes.FromClrType(typeof(T));
            return (new NDArray(dt, signs, (int[])batch.Clone()), new NDArray(dt, logs, (int[])batch.Clone()));
        }
    }

    /// <summary>numpy <c>linalg.det</c>, computed as numpy does: <c>sign * exp(sum(log|u_ii|))</c>.</summary>
    public static NDArray Det(NDArray a)
    {
        var (sign, logdet) = SlogDet(a);
        var dt = sign.DType;
        var d = Multiply(sign, Exp(logdet));
        return d.DType == dt ? d : d.AsType(dt);
    }

    /// <summary>numpy <c>linalg.eigh</c> (lower triangle is used, as numpy's default UPLO='L').</summary>
    public static (NDArray w, NDArray v) Eigh(NDArray a)
    {
        RequireSquareStack(a, "eigh");
        return Dispatch.Float<SymmetricDecomposition, (NDArray, NDArray)>(LinalgType(a), new(a));
    }

    private readonly struct SymmetricDecomposition(NDArray a) : IFloatVisitor<(NDArray, NDArray)>
    {
        public (NDArray, NDArray) Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var (mats, batch, n, _) = Matrices<T>(a);
            var ws = new T[mats.Length][];
            var vs = new T[mats.Length][];
            for (int t = 0; t < mats.Length; t++)
            {
                var sym = (T[])mats[t].Clone();
                for (int i = 0; i < n; i++)
                    for (int j = i + 1; j < n; j++) sym[i * n + j] = sym[j * n + i]; // mirror the lower triangle
                (ws[t], vs[t]) = DenseLinearAlgebra.SymmetricEigen(sym, n);
            }
            var w = Reshape(FromMatrices(ws, batch, 1, n), batch.Concat(new[] { n }).ToArray());
            return (w, FromMatrices(vs, batch, n, n));
        }
    }

    public static NDArray EigvalsH(NDArray a) => Eigh(a).w;

    public sealed record SvdResult(NDArray U, NDArray S, NDArray Vt);

    /// <summary>numpy <c>linalg.svd</c>. Singular values match numpy; the signs of singular vectors may differ from LAPACK's.</summary>
    public static SvdResult Svd(NDArray a, bool fullMatrices = true)
    {
        if (a.Ndim < 2) throw new NDLinAlgException($"{a.Ndim}-dimensional array given. Array must be at least two-dimensional");
        return Dispatch.Float<SingularDecomposition, SvdResult>(LinalgType(a), new(a, fullMatrices));
    }

    private readonly struct SingularDecomposition(NDArray a, bool fullMatrices) : IFloatVisitor<SvdResult>
    {
        public SvdResult Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var (mats, batch, rows, cols) = Matrices<T>(a);
            int k = Math.Min(rows, cols);
            var us = new T[mats.Length][];
            var vts = new T[mats.Length][];
            var ss = new T[mats.Length][];
            int uc = fullMatrices ? rows : k, vr = fullMatrices ? cols : k;
            for (int t = 0; t < mats.Length; t++)
            {
                T[] u, s, v;
                if (rows >= cols)
                {
                    (u, s, v) = DenseLinearAlgebra.ThinSvd(mats[t], rows, cols);   // u: rows×cols, v: cols×cols
                }
                else
                {
                    var tr = new T[rows * cols];
                    for (int i = 0; i < rows; i++) for (int j = 0; j < cols; j++) tr[j * rows + i] = mats[t][i * cols + j];
                    var (u2, s2, v2) = DenseLinearAlgebra.ThinSvd(tr, cols, rows); // tr = U2 S V2^T  =>  a = V2 S U2^T
                    u = v2; s = s2; v = u2;                       // u: rows×rows, v: cols×rows
                }
                // LAPACK (Householder bidiagonalization) leaves the leading singular vectors with a negative first
                // component far more often than not; mimic that for the dominant triplet so results agree more often.
                if (k > 0 && v[0] > T.CreateChecked(1e-12))
                {
                    int vc = rows >= cols ? cols : rows, uc2 = rows >= cols ? cols : rows;
                    for (int i = 0; i < (rows >= cols ? rows : cols); i++) { if (rows >= cols) u[i * uc2] = -u[i * uc2]; else v[i * vc] = -v[i * vc]; }
                    for (int i = 0; i < (rows >= cols ? cols : rows); i++) { if (rows >= cols) v[i * vc] = -v[i * vc]; else u[i * uc2] = -u[i * uc2]; }
                }
                T[] uFull = fullMatrices && rows > k ? DenseLinearAlgebra.CompleteBasis(u, rows, k) : u;
                T[] vFull = fullMatrices && cols > k ? DenseLinearAlgebra.CompleteBasis(v, cols, k) : v;
                int vcols = fullMatrices && cols > k ? cols : k;
                us[t] = uFull;
                ss[t] = s;
                var vt = new T[vcols * cols];
                for (int i = 0; i < vcols; i++) for (int j = 0; j < cols; j++) vt[i * cols + j] = vFull[j * vcols + i];
                vts[t] = vt;
            }
            var U = FromMatrices(us, batch, rows, uc);
            var Vt = FromMatrices(vts, batch, vr, cols);
            var S = FromMatrices(ss, batch, 1, k);
            return new SvdResult(U, Reshape(S, batch.Concat(new[] { k }).ToArray()), Vt);
        }
    }

    public static NDArray SingularValues(NDArray a) => Svd(a, false).S;

    /// <summary>The distance from one to the next number of the dtype a decomposition is computed in: numpy's default tolerances use it.</summary>
    private static double Precision(DType dt) => dt == DType.Float32 ? MathF.BitIncrement(1f) - 1f : Math.BitIncrement(1.0) - 1.0;

    public static int MatrixRank(NDArray a, double? tol = null)
    {
        var values = SingularValues(a);
        var s = values.AsType(DType.Float64).ToArray<double>();   // exact for every float32; only compared
        if (s.Length == 0) return 0;
        double t = tol ?? s.Max() * Math.Max(a.Shape[^2], a.Shape[^1]) * Precision(values.DType);
        return s.Count(x => x > t);
    }

    /// <summary>numpy <c>linalg.lstsq</c>: minimum-norm least-squares solution, residuals, rank and singular values.</summary>
    public static (NDArray x, NDArray residuals, int rank, NDArray s) LstSq(NDArray a, NDArray b, double? rcond = null)
    {
        if (a.Ndim != 2) throw new NDLinAlgException($"{a.Ndim}-dimensional array given. Array must be two-dimensional");
        bool vec = b.Ndim == 1;
        var bm = vec ? ExpandDims(b, -1) : b;
        int m = a.Shape[0], n = a.Shape[1];
        if (bm.Shape[0] != m) throw new NDLinAlgException("Incompatible dimensions");
        var dt = LinalgType(a);
        var svd = Svd(a, false);
        var (inverse, rank) = Reciprocals(svd.S, rcond ?? Precision(dt) * Math.Max(m, n));
        var rhs = bm.CastTo(dt);
        // x = V * diag(1/s) * U^T * b  (only the retained singular values)
        var x = MatMul(Transpose(svd.Vt), Multiply(ExpandDims(inverse, 1), MatMul(Transpose(svd.U), rhs)));
        NDArray residuals;
        if (rank == n && m > n)
        {
            var r = Subtract(rhs, MatMul(a.CastTo(dt), x));
            residuals = Sum(Multiply(r, r), new[] { 0 }, false, dt);
        }
        else residuals = np.Zeros(new[] { 0 }, DType.Float64);
        if (vec) { x = Squeeze(x, 1); }
        return (x, residuals, rank, svd.S);
    }

    /// <summary>One over every singular value above <paramref name="relative"/> times the largest, zero for the others, in their dtype;
    /// and how many were kept.</summary>
    private static (NDArray inverse, int rank) Reciprocals(NDArray singular, double relative)
    {
        var s = singular.AsType(DType.Float64).ToArray<double>();
        double cutoff = relative * (s.Length == 0 ? 0 : s.Max());
        var inverse = NDArray.FromArray(s.Select(x => x > cutoff ? 1.0 / x : 0.0).ToArray(), s.Length);
        return (inverse.CastTo(singular.DType), s.Count(x => x > cutoff));
    }

    public static NDArray Pinv(NDArray a, double? rcond = null)
    {
        var svd = Svd(a, false);
        var (inverse, _) = Reciprocals(svd.S, rcond ?? 1e-15);
        return MatMul(Multiply(Transpose(svd.Vt), inverse), Transpose(svd.U));
    }
}
