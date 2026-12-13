// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.Arrays;

namespace NDSharp;

/// <summary>The elementwise engines behind the <see cref="np"/> ufunc-style functions: result-type
/// resolution (numpy 2 / NEP 50 — Python-number scalars are "weak") and the choice of dtype and element
/// type. The loops are those of <see cref="Elementwise"/> in MathemaSharp.Arrays. The public surface is in <c>np.Elementwise.cs</c>.</summary>
internal static class Ew
{
    // ================================================================ result types

    private static int Rank(DType d) => d.Kind() switch { 'b' => 0, 'i' or 'u' => 1, 'f' => 2, _ => 3 };

    /// <summary>numpy <c>result_type</c> for two operands, honoring weak scalars.</summary>
    public static DType ResultType(NDArray a, NDArray b, bool forCompare = false)
    {
        if (a.IsWeakScalar == b.IsWeakScalar)
            return DTypes.Promote(a.DType, b.DType);
        var weak = a.IsWeakScalar ? a : b;
        var strong = a.IsWeakScalar ? b : a;
        return ResolveWeak(strong.DType, weak, forCompare);
    }

    private static DType ResolveWeak(DType strong, NDArray weak, bool forCompare)
    {
        int wr = Rank(weak.DType), sr = Rank(strong);
        if (sr < wr)
        {
            // Strong operand has a "lower" kind: the Python scalar's default dtype wins.
            if (weak.DType == DType.Complex128)
                return strong is DType.Float16 or DType.Float32 ? DType.Complex64 : DType.Complex128;
            return weak.DType == DType.UInt64 && strong == DType.Bool ? DType.UInt64 : weak.DType;
        }
        if (wr == 1 && sr == 1 && !WeakIntFits(weak, strong))
        {
            if (forCompare) return DTypes.Promote(strong, weak.DType);
            throw new NDOverflowException($"Python integer {WeakIntText(weak)} out of bounds for {strong.Name()}");
        }
        return strong;
    }

    private static string WeakIntText(NDArray weak)
        => weak.DType == DType.UInt64 ? ((ulong[])weak.Buffer)[weak.Offset].ToString() : ((long[])weak.Buffer)[weak.Offset].ToString();

    private static bool WeakIntFits(NDArray weak, DType d)
    {
        if (weak.DType == DType.UInt64)
        {
            ulong u = ((ulong[])weak.Buffer)[weak.Offset];
            return d == DType.UInt64 || (d == DType.Int64 && u <= long.MaxValue) || (d.ItemSize() < 8 && u <= MaxOf(d));
        }
        long v = ((long[])weak.Buffer)[weak.Offset];
        return d switch
        {
            DType.Int8 => v is >= sbyte.MinValue and <= sbyte.MaxValue,
            DType.UInt8 => v is >= 0 and <= byte.MaxValue,
            DType.Int16 => v is >= short.MinValue and <= short.MaxValue,
            DType.UInt16 => v is >= 0 and <= ushort.MaxValue,
            DType.Int32 => v is >= int.MinValue and <= int.MaxValue,
            DType.UInt32 => v is >= 0 and <= uint.MaxValue,
            DType.UInt64 => v >= 0,
            _ => true,
        };
    }

    private static ulong MaxOf(DType d) => d switch
    {
        DType.Int8 => (ulong)sbyte.MaxValue,
        DType.UInt8 => byte.MaxValue,
        DType.Int16 => (ulong)short.MaxValue,
        DType.UInt16 => ushort.MaxValue,
        DType.Int32 => int.MaxValue,
        DType.UInt32 => uint.MaxValue,
        _ => ulong.MaxValue,
    };

    // ================================================================ plumbing

    /// <summary>The broadcast shape of two operands, with NumPy's message when there is none.</summary>
    private static void CheckShapes(NDArray a, NDArray b)
    {
        if (!a.Shape.AsSpan().SequenceEqual(b.Shape)) Broadcasting.Shape(a.Shape, b.Shape);
    }

    /// <summary>One of the operation kinds as an operator of the typed library.</summary>
    private readonly struct NumOperator<T, TK> : IBinaryOperator<T, T, T> where T : unmanaged, INumber<T> where TK : struct, INumBinary
    { public static T Invoke(T left, T right) => TK.Apply(left, right); }

    private readonly struct IntOperator<T, TK> : IBinaryOperator<T, T, T> where T : unmanaged, IBinaryInteger<T> where TK : struct, IIntBinary
    { public static T Invoke(T left, T right) => TK.Apply(left, right); }

    private readonly struct FloatOperator<T, TK> : IBinaryOperator<T, T, T> where T : unmanaged, IFloatingPointIeee754<T> where TK : struct, IFloatBinary
    { public static T Invoke(T left, T right) => TK.Apply(left, right); }

    private readonly struct CompareOperator<T, TK> : IBinaryOperator<T, T, bool> where T : unmanaged, INumber<T> where TK : struct, INumCompare
    { public static bool Invoke(T left, T right) => TK.Apply(left, right); }

    private readonly struct UnNumOperator<T, TK> : IUnaryOperator<T, T> where T : unmanaged, INumber<T> where TK : struct, INumUnary
    { public static T Invoke(T value) => TK.Apply(value); }

    private readonly struct UnFloatOperator<T, TK> : IUnaryOperator<T, T> where T : unmanaged, IFloatingPointIeee754<T> where TK : struct, IFloatUnary
    { public static T Invoke(T value) => TK.Apply(value); }

    private readonly struct PredicateOperator<T, TK> : IUnaryOperator<T, bool> where T : unmanaged, IFloatingPointIeee754<T> where TK : struct, IFloatPredicate
    { public static bool Invoke(T value) => TK.Apply(value); }

    private readonly struct NumBinary<TK>(NDArray a, NDArray b, DType dtype) : INumberVisitor<NDArray> where TK : struct, INumBinary
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
            => NDArray.FromTyped(Elementwise.Apply<T, T, T, NumOperator<T, TK>>(a.AsTyped<T>(), b.AsTyped<T>()), dtype);
    }

    private readonly struct IntBinary<TK>(NDArray a, NDArray b, DType dtype) : IIntegerVisitor<NDArray> where TK : struct, IIntBinary
    {
        public NDArray Visit<T>() where T : unmanaged, IBinaryInteger<T>
            => NDArray.FromTyped(Elementwise.Apply<T, T, T, IntOperator<T, TK>>(a.AsTyped<T>(), b.AsTyped<T>()), dtype);
    }

    private readonly struct FloatBinary<TK>(NDArray a, NDArray b, DType dtype) : IFloatVisitor<NDArray> where TK : struct, IFloatBinary
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
            => NDArray.FromTyped(Elementwise.Apply<T, T, T, FloatOperator<T, TK>>(a.AsTyped<T>(), b.AsTyped<T>()), dtype);
    }

    private readonly struct Comparison<TK>(NDArray a, NDArray b) : INumberVisitor<NDArray> where TK : struct, INumCompare
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
            => NDArray.FromTyped(Elementwise.Apply<T, T, bool, CompareOperator<T, TK>>(a.AsTyped<T>(), b.AsTyped<T>()), DType.Bool);
    }

    private readonly struct NumUnary<TK>(NDArray a) : INumberVisitor<NDArray> where TK : struct, INumUnary
    {
        public NDArray Visit<T>() where T : unmanaged, INumber<T>
            => NDArray.FromTyped(Elementwise.Apply<T, T, UnNumOperator<T, TK>>(a.AsTyped<T>()), a.DType);
    }

    private readonly struct FloatUnary<TK>(NDArray a) : IFloatVisitor<NDArray> where TK : struct, IFloatUnary
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
            => NDArray.FromTyped(Elementwise.Apply<T, T, UnFloatOperator<T, TK>>(a.AsTyped<T>()), a.DType);
    }

    private readonly struct FloatTest<TK>(NDArray a) : IFloatVisitor<NDArray> where TK : struct, IFloatPredicate
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
            => NDArray.FromTyped(Elementwise.Apply<T, bool, PredicateOperator<T, TK>>(a.AsTyped<T>()), DType.Bool);
    }

    private readonly struct Rounding(NDArray a, int decimals) : IFloatVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>
            => NDArray.FromTyped(a.AsTyped<T>().Round(decimals), a.DType);
    }

    private readonly struct Selection(NDArray condition, NDArray x, NDArray y, DType dtype) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged
            => NDArray.FromTyped(Elementwise.Select(condition.AsTyped<bool>(), x.AsTyped<T>(), y.AsTyped<T>()), dtype);
    }

    // ================================================================ binary

    /// <summary>Binary operation computed in dtype <paramref name="rt"/> (any numeric dtype; bool is
    /// computed as uint8 and folded back to bool, which gives numpy's logical or/and for add/mul).</summary>
    public static NDArray Num<TK>(NDArray a, NDArray b, DType rt) where TK : struct, INumBinary
    {
        if (rt == DType.Bool)
            return Num<TK>(a, b, DType.UInt8).CastTo(DType.Bool);
        CheckShapes(a, b);
        return Dispatch.Number<NumBinary<TK>, NDArray>(rt, new(a.CastTo(rt), b.CastTo(rt), rt));
    }

    public static NDArray Int<TK>(NDArray a, NDArray b, DType rt) where TK : struct, IIntBinary
    {
        if (rt == DType.Bool)
            return Int<TK>(a, b, DType.UInt8).CastTo(DType.Bool);
        if (!rt.IsInteger())
            throw new NDTypeException("ufunc not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
        CheckShapes(a, b);
        return Dispatch.Integer<IntBinary<TK>, NDArray>(rt, new(a.CastTo(rt), b.CastTo(rt), rt));
    }

    /// <summary>Binary operation in a floating dtype; the result dtype is <paramref name="ft"/>
    /// (callers pass <see cref="DTypes.FloatResult"/> of the promoted type, or float64 for
    /// true division of integers).</summary>
    public static NDArray Float<TK>(NDArray a, NDArray b, DType ft) where TK : struct, IFloatBinary
    {
        CheckShapes(a, b);
        return Dispatch.Float<FloatBinary<TK>, NDArray>(ft, new(a.CastTo(ft), b.CastTo(ft), ft));
    }

    public static NDArray Compare<TK>(NDArray a, NDArray b) where TK : struct, INumCompare
    {
        var ct = ResultType(a, b, forCompare: true);
        if (ct == DType.Bool) ct = DType.UInt8;
        CheckShapes(a, b);
        return Dispatch.Number<Comparison<TK>, NDArray>(ct, new(a.CastTo(ct), b.CastTo(ct)));
    }

    // ================================================================ unary

    public static NDArray UnNum<TK>(NDArray a) where TK : struct, INumUnary
        => a.DType == DType.Bool
            ? UnNum<TK>(a.CastTo(DType.UInt8)).CastTo(DType.Bool)
            : Dispatch.Number<NumUnary<TK>, NDArray>(a.DType, new(a));

    public static NDArray UnFloat<TK>(NDArray a) where TK : struct, IFloatUnary
        => UnFloatAs<TK>(a, DTypes.FloatResult(a.DType));

    public static NDArray UnFloatAs<TK>(NDArray a, DType ft) where TK : struct, IFloatUnary
        => Dispatch.Float<FloatUnary<TK>, NDArray>(ft, new(a.CastTo(ft)));

    /// <summary>Predicate on floats (isnan/isinf/isfinite/signbit); non-float input is answered
    /// directly: no NaN, no inf, always finite.</summary>
    public static NDArray Predicate<TK>(NDArray a, bool nonFloatAnswer) where TK : struct, IFloatPredicate
    {
        if (a.DType.IsFloat())
            return Dispatch.Float<FloatTest<TK>, NDArray>(a.DType, new(a));
        var o = new bool[a.Size];
        if (nonFloatAnswer) Array.Fill(o, true);
        return new NDArray(DType.Bool, o, (int[])a.Shape.Clone());
    }

    public static NDArray RoundFloat(NDArray a, int decimals)
        => Dispatch.Float<Rounding, NDArray>(a.DType, new(a, decimals));

    // ================================================================ where

    public static NDArray Where(NDArray cond, NDArray x, NDArray y)
    {
        var rt = ResultType(x, y);
        Broadcasting.Shape(cond.Shape, x.Shape, y.Shape);
        return Dispatch.Element<Selection, NDArray>(rt, new(cond.CastTo(DType.Bool), x.CastTo(rt), y.CastTo(rt), rt));
    }
}
