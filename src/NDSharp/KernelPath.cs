// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.Arrays;
using MathemaSharp.Kernels;

namespace NDSharp;

/// <summary>Takes the reductions, order statistics, scans, sorts and the other whole-array computations of the <see cref="np"/> functions to
/// <c>MathemaSharp.Arrays</c>, once the element type of a dtype is known. What is NumPy's and dynamic stays here: which dtypes are taken, the
/// messages of the errors, the dtype of the result. The layout of the data, the order of the additions and the loops are the typed library's.
/// Float16 is computed in float16 arithmetic (NumPy accumulates float16 sums in float32: not verified here, open). Complex is taken only by
/// sort, argsort and searchsorted.</summary>
public static class KernelPath
{
    static readonly AsyncLocal<Scope?> current = new();

    /// <summary>Starts a counting scope in the current execution context (it flows to the threads and tasks started from it): <see cref="Scope.Calls"/> is the number of calls
    /// the kernels answered inside it. Dispose it to restore the previous scope. Meant for tests and diagnostics.</summary>
    public static Scope Begin()
    {
        var s = new Scope(current.Value);
        current.Value = s;
        return s;
    }

    /// <summary>A counter of the calls answered by the kernels, local to an execution context.</summary>
    public sealed class Scope : IDisposable
    {
        readonly Scope? previous;
        long calls;
        internal Scope(Scope? previous) { this.previous = previous; }
        /// <summary>Calls answered by the kernels inside this scope.</summary>
        public long Calls => Interlocked.Read(ref calls);
        internal void Count() => Interlocked.Increment(ref calls);
        /// <inheritdoc/>
        public void Dispose() => current.Value = previous;
    }

    /// <summary>Counts one call answered by the kernels in the current scope (for the products, which do their own dispatch).</summary>
    internal static void CountCall() => current.Value?.Count();

    internal enum Op { Sum, Prod, Max, Min, Mean, Var, CumSum, CumProd }

    /// <summary>Tries the kernels. <paramref name="a"/> is already cast to the dtype of the computation; <paramref name="axes"/> is the normalised,
    /// sorted list of reduced axes (all of them when the caller passed none).</summary>
    internal static bool TryReduce(Op op, NDArray a, int[] axes, bool keepdims, int ddof, out NDArray result)
        => TryReduce(op, a, axes, keepdims, ddof, NanPolicy.Propagate, out result);

    /// <summary>As above with a NaN policy: <see cref="NanPolicy.Omit"/> serves the <c>nan*</c> functions.</summary>
    internal static bool TryReduce(Op op, NDArray a, int[] axes, bool keepdims, int ddof, NanPolicy nan, out NDArray result)
    {
        if (op is Op.Mean or Op.Var)
            return Finish(IsFloating(a.DType) ? Dispatch.Float<FloatReduction, NDArray>(a.DType, new(op, a, axes, keepdims, ddof, nan)) : null, out result);
        return Finish(IsReal(a.DType) ? Dispatch.Number<NumberReduction, NDArray>(a.DType, new(op, a, axes, keepdims, nan)) : null, out result);
    }

    /// <summary>Tries the kernels for <c>cumsum</c> and <c>cumprod</c>; <paramref name="a"/> is already cast; <paramref name="axis"/> is normalised, or null for the flattened array.</summary>
    internal static bool TryScan(Op op, NDArray a, int? axis, out NDArray result)
        => TryScan(op, a, axis, NanPolicy.Propagate, out result);

    internal static bool TryScan(Op op, NDArray a, int? axis, NanPolicy nan, out NDArray result)
        => Finish(IsReal(a.DType) ? Dispatch.Number<Scan, NDArray>(a.DType, new(op, a, axis, nan)) : null, out result);

    // ------------------------------------------------------------------ dtypes

    private static bool IsReal(DType d) => d is DType.Int8 or DType.UInt8 or DType.Int16 or DType.UInt16 or DType.Int32 or DType.UInt32
        or DType.Int64 or DType.UInt64 or DType.Float16 or DType.Float32 or DType.Float64;

    private static bool IsFloating(DType d) => d is DType.Float16 or DType.Float32 or DType.Float64;

    private static bool IsComplex(DType d) => d is DType.Complex64 or DType.Complex128;

    private static bool Finish(NDArray? r, out NDArray result)
    {
        result = r!;
        if (r is null) return false;
        current.Value?.Count();
        return true;
    }

    /// <summary>The number of elements of each slice over <paramref name="axes"/> and the number of slices.</summary>
    private static (int Length, int Count) Slices(int[] shape, int[] axes)
    {
        int length = 1, count = 1;
        for (int d = 0; d < shape.Length; d++)
            if (axes.Contains(d)) length *= shape[d];
            else count *= shape[d];
        return (length, count);
    }

    // ------------------------------------------------------------------ reductions

    private readonly struct NumberReduction(Op op, NDArray a, int[] axes, bool keepdims, NanPolicy nan) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
        {
            var x = a.Operand<T>();
            if (op is Op.Max or Op.Min && Slices(a.Shape, axes) is { Length: 0, Count: > 0 })
                throw new NDValueException($"zero-size array to reduction operation {(op == Op.Max ? "maximum" : "minimum")} which has no identity");
            var result = op switch
            {
                Op.Sum => x.Sum(axes, keepdims, nan: nan),
                Op.Prod => x.Product(axes, keepdims, nan),
                Op.Max => x.Max(axes, keepdims, nan),
                Op.Min => x.Min(axes, keepdims, nan),
                _ => throw new InvalidOperationException(op.ToString()),
            };
            return NDArray.Result(result, a.DType);
        }
    }

    private readonly struct FloatReduction(Op op, NDArray a, int[] axes, bool keepdims, int ddof, NanPolicy nan) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var x = a.Operand<T>();
            return NDArray.Result(op == Op.Mean ? x.Mean(axes, keepdims, nan) : x.Variance(axes, keepdims, ddof, nan), a.DType);
        }
    }

    private readonly struct Scan(Op op, NDArray a, int? axis, NanPolicy nan) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
        {
            var x = a.Operand<T>();
            return NDArray.Result(op == Op.CumSum ? x.CumulativeSum(axis, nan) : x.CumulativeProduct(axis, nan), a.DType);
        }
    }

    // ------------------------------------------------------------------ order statistics

    /// <summary>Tries the kernels for <c>median</c> (<paramref name="q"/> null) or the quantiles <paramref name="q"/> (probabilities in [0, 1]).
    /// The result of a quantile has the probability axis first: shape <c>[q.Length] + reduced shape</c>. Integers and bool must be cast to float64 by the caller.</summary>
    internal static bool TryOrder(NDArray a, int[] axes, bool keepdims, double[]? q, QuantileMethod method, out NDArray result)
        => TryOrder(a, axes, keepdims, q, method, NanPolicy.Propagate, out result);

    internal static bool TryOrder(NDArray a, int[] axes, bool keepdims, double[]? q, QuantileMethod method, NanPolicy nan, out NDArray result)
    {
        // numpy fails on an empty slice of a quantile: left to the caller's error
        bool taken = IsFloating(a.DType) && !(q is not null && Slices(a.Shape, axes) is { Length: 0, Count: > 0 });
        return Finish(taken ? Dispatch.Float<Order, NDArray>(a.DType, new(a, axes, keepdims, q, method, nan)) : null, out result);
    }

    private readonly struct Order(NDArray a, int[] axes, bool keepdims, double[]? q, QuantileMethod method, NanPolicy nan) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var x = a.Operand<T>();
            return NDArray.Result(q is null ? x.Median(axes, keepdims, nan) : x.Quantile(q, axes, keepdims, method, nan), a.DType);
        }
    }

    // ------------------------------------------------------------------ sort, argsort, searchsorted

    /// <summary>Tries the kernel for <c>sort</c> along <paramref name="axis"/> (normalised): NaN last, not stable. Bool must be cast to uint8 by the caller.</summary>
    internal static bool TrySort(NDArray a, int axis, out NDArray result)
        => Finish(IsComplex(a.DType) ? NDArray.Result(a.Operand<Complex>().Sort(axis), a.DType)
            : IsReal(a.DType.Storage()) ? Dispatch.Number<SortValues, NDArray>(a.DType.Storage(), new(a, axis)) : null, out result);

    /// <summary>Tries the kernel for the stable <c>argsort</c> (int64 result). Bool must be cast to uint8 by the caller.</summary>
    internal static bool TryArgSort(NDArray a, int axis, out NDArray result)
        => Finish(IsComplex(a.DType) ? NDArray.Result(a.Operand<Complex>().ArgSort(axis), DType.Int64)
            : IsReal(a.DType.Storage()) ? Dispatch.Number<SortPositions, NDArray>(a.DType.Storage(), new(a, axis)) : null, out result);

    private readonly struct SortValues(NDArray a, int axis) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T> => NDArray.Result(a.Operand<T>().Sort(axis), a.DType);
    }

    private readonly struct SortPositions(NDArray a, int axis) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T> => NDArray.Result(a.Operand<T>().ArgSort(axis), DType.Int64);
    }

    /// <summary>The binary search of <paramref name="values"/> in the sorted 1-D <paramref name="sorted"/>, both already cast to one dtype (not bool).
    /// Returns null for a dtype the kernels do not take.</summary>
    internal static NDArray? SearchSorted(NDArray sorted, NDArray values, bool right)
    {
        var side = right ? SearchSide.Right : SearchSide.Left;
        var result = IsComplex(sorted.DType) ? NDArray.Result(sorted.Operand<Complex>().SearchSorted(values.Operand<Complex>(), side), DType.Int64)
            : IsReal(sorted.DType) ? Dispatch.Number<Search, NDArray>(sorted.DType, new(sorted, values, side)) : null;
        if (result is not null) CountCall();
        return result;
    }

    private readonly struct Search(NDArray sorted, NDArray values, SearchSide side) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
            => NDArray.Result(sorted.Operand<T>().SearchSorted(values.Operand<T>(), side), DType.Int64);
    }

    // ------------------------------------------------------------------ covariance, correlation

    /// <summary>Tries the kernel for the covariance of the rows of the 2-D float64 array <paramref name="x"/> (one variable per row); the result is variables × variables.</summary>
    internal static bool TryCov(NDArray x, int ddof, out NDArray result)
        => Finish(x.DType == DType.Float64 && x.Ndim == 2 ? NDArray.Result(x.Operand<double>().Covariance(ddof), DType.Float64) : null, out result);

    /// <summary>Tries the kernel for the correlation matrix from the square float64 covariance matrix <paramref name="cov"/>.</summary>
    internal static bool TryCorrelation(NDArray cov, out NDArray result)
        => Finish(cov.DType == DType.Float64 && cov.Ndim == 2 && cov.Shape[0] == cov.Shape[1]
            ? NDArray.Result(cov.Operand<double>().Correlation(), DType.Float64) : null, out result);

    // ------------------------------------------------------------------ any, all, count_nonzero, argmax, argmin, diff

    private static NDArray AsNumber(NDArray a) => a.DType == DType.Bool ? a.CastTo(DType.UInt8) : a;

    /// <summary>Tries the kernels for <c>any</c> (<paramref name="all"/> false) or <c>all</c> over <paramref name="axes"/>. NaN counts as true. The result is bool.</summary>
    internal static bool TryTruth(bool all, NDArray a, int[] axes, bool keepdims, out NDArray result)
    {
        var x = AsNumber(a);
        return Finish(IsReal(x.DType) ? Dispatch.Number<Truth, NDArray>(x.DType, new(all, x, axes, keepdims)) : null, out result);
    }

    private readonly struct Truth(bool all, NDArray a, int[] axes, bool keepdims) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
        {
            var x = a.Operand<T>();
            return NDArray.Result(all ? x.All(axes, keepdims) : x.Any(axes, keepdims), DType.Bool);
        }
    }

    /// <summary>Tries the kernels for <c>count_nonzero</c> over <paramref name="axes"/> (int64 result; NaN counts as non-zero).</summary>
    internal static bool TryCountNonzero(NDArray a, int[] axes, bool keepdims, out NDArray result)
    {
        var x = AsNumber(a);
        return Finish(IsReal(x.DType) ? Dispatch.Number<NonZeroCount, NDArray>(x.DType, new(x, axes, keepdims)) : null, out result);
    }

    private readonly struct NonZeroCount(NDArray a, int[] axes, bool keepdims) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T> => NDArray.Result(a.Operand<T>().CountNonZero(axes, keepdims), DType.Int64);
    }

    /// <summary>Tries the kernels for <c>argmax</c>/<c>argmin</c> (and, with <see cref="NanPolicy.Omit"/>, <c>nanargmax</c>/<c>nanargmin</c>) over <paramref name="axes"/>.
    /// The result is int64. <paramref name="allNan"/> tells that a slice held only NaN (only meaningful with Omit).</summary>
    internal static bool TryArg(bool max, NDArray a, int[] axes, bool keepdims, NanPolicy nan, out NDArray result, out bool allNan)
    {
        allNan = false;
        var x = AsNumber(a);
        if (!IsReal(x.DType.Storage())) return Finish(null, out result);
        var (positions, choseNaN) = Dispatch.Number<Arg, (NDArray, bool)>(x.DType.Storage(), new(max, x, axes, keepdims, nan));
        // with NaN propagated a NaN value is a legitimate answer (the index of the first NaN); only the omitting variant reports an all-NaN slice
        allNan = nan == NanPolicy.Omit && choseNaN;
        return Finish(positions, out result);
    }

    private readonly struct Arg(bool max, NDArray a, int[] axes, bool keepdims, NanPolicy nan) : INumberVisitor<(NDArray, bool)>
    {
        public (NDArray, bool) Visit<T>() where T : unmanaged, INumber<T>
        {
            if (Slices(a.Shape, axes).Length == 0) throw new NDValueException($"attempt to get {(max ? "argmax" : "argmin")} of an empty sequence");
            var x = a.Operand<T>();
            var positions = max ? x.ArgMax(axes, keepdims, nan, out bool choseNaN) : x.ArgMin(axes, keepdims, nan, out choseNaN);
            return (NDArray.Result(positions, DType.Int64), choseNaN);
        }
    }

    /// <summary>Tries the kernels for <c>diff</c> of order <paramref name="n"/> along <paramref name="axis"/> (normalised); not for bool, which numpy compares.</summary>
    internal static bool TryDiff(NDArray a, int n, int axis, out NDArray result)
        => Finish(IsReal(a.DType) ? Dispatch.Number<Difference, NDArray>(a.DType, new(a, n, axis)) : null, out result);

    private readonly struct Difference(NDArray a, int n, int axis) : INumberVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T> => NDArray.Result(a.Operand<T>().Difference(n, axis), a.DType);
    }

    // ------------------------------------------------------------------ gradient, trapezoid, histogram

    /// <summary>Tries the kernels for <c>gradient</c> along <paramref name="axis"/> (normalised, at least two elements long) of a floating array:
    /// uniform spacing <paramref name="h"/>, or the sample positions <paramref name="x"/> (same dtype as <paramref name="f"/>, strictly one value per element).
    /// The result is C-contiguous with the shape of <paramref name="f"/>.</summary>
    internal static bool TryGradient(NDArray f, int axis, double h, NDArray? x, out NDArray result)
    {
        bool taken = IsFloating(f.DType) && (x is null || x.DType == f.DType);   // mixed dtypes: numpy promotes
        return Finish(taken ? Dispatch.Float<Gradient, NDArray>(f.DType, new(f, axis, h, x)) : null, out result);
    }

    private readonly struct Gradient(NDArray f, int axis, double h, NDArray? x) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var a = f.Operand<T>();
            return NDArray.Result(x is null ? a.Gradient(T.CreateChecked(h), axis) : a.Gradient(x.Operand<T>(), axis), f.DType);
        }
    }

    /// <summary>Tries the kernels for the trapezoidal rule along <paramref name="axis"/> (normalised) of a floating array, with spacing
    /// <paramref name="dx"/> or the positions <paramref name="x"/> (1-D, same dtype).</summary>
    internal static bool TryTrapezoid(NDArray y, int axis, double dx, NDArray? x, out NDArray result)
    {
        bool taken = IsFloating(y.DType) && (x is null || x.DType == y.DType);
        return Finish(taken ? Dispatch.Float<Trapezoid, NDArray>(y.DType, new(y, axis, dx, x)) : null, out result);
    }

    private readonly struct Trapezoid(NDArray y, int axis, double dx, NDArray? x) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var a = y.Operand<T>();
            return NDArray.Result(x is null ? a.Trapezoid(T.CreateChecked(dx), axis) : a.Trapezoid(x.Operand<T>(), axis), y.DType);
        }
    }

    /// <summary>Counts the finite-edge histogram of the elements of <paramref name="data"/> (any real dtype, as float64) in the bins given by <paramref name="edges"/>
    /// (non-decreasing); the last bin is closed, as NumPy's. Values outside the edges and NaN are not counted.</summary>
    internal static long[] Histogram(NDArray data, double[] edges)
    {
        var d = data.DType == DType.Float64 ? data : data.CastTo(DType.Float64);
        var counts = d.Operand<double>().Histogram<double>(edges);
        CountCall();
        return counts;
    }
}
