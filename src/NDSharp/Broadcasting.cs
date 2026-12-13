// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using MathemaSharp.Arrays;

namespace NDSharp;

/// <summary>numpy broadcasting: shapes are right-aligned, each dimension pair must match or have a
/// 1 on one side (which stretches). A stretched dimension is read with stride 0 — no data is
/// duplicated.</summary>
public static class Broadcasting
{
    /// <summary>numpy-style shape text: <c>(2,3)</c> / <c>(4,)</c> (no spaces, as in numpy's broadcast error).</summary>
    public static string ShapeText(int[] shape)
        => shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(",", shape) + ")";

    /// <summary>Python tuple text: <c>(2, 3)</c> / <c>(4,)</c> — as in repr() and most numpy messages.</summary>
    public static string ShapeRepr(int[] shape)
        => shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(", ", shape) + ")";

    public static int[] Shape(int[] a, int[] b)
    {
        try { return ShapeOps.Broadcast(a, b); }
        catch (ArgumentException)
        {
            throw new NDValueException($"operands could not be broadcast together with shapes {ShapeText(a)} {ShapeText(b)} ");
        }
    }

    public static int[] Shape(params int[][] shapes)
    {
        var acc = shapes[0];
        for (int i = 1; i < shapes.Length; i++)
            acc = Shape(acc, shapes[i]);
        return acc;
    }

    /// <summary>The strides of <paramref name="a"/> reinterpreted against <paramref name="outShape"/>
    /// (stride 0 where a dimension is missing or stretched). Throws if <paramref name="a"/> cannot
    /// broadcast to <paramref name="outShape"/>.</summary>
    public static int[] StridesFor(NDArray a, int[] outShape)
    {
        if (outShape.Length < a.Ndim)
            throw new NDValueException(
                $"input operand has more dimensions than allowed by the axis remapping");
        try { return ShapeOps.BroadcastStrides(a.Shape, a.Strides, outShape); }
        catch (ArgumentException)
        {
            throw new NDValueException(
                $"could not broadcast input array from shape {ShapeText(a.Shape)} into shape {ShapeText(outShape)}");
        }
    }

    /// <summary>numpy <c>broadcast_to</c>: a read-only-in-spirit view of <paramref name="a"/> with shape <paramref name="shape"/>.</summary>
    public static NDArray BroadcastTo(NDArray a, int[] shape)
        => a.ViewWith((int[])shape.Clone(), StridesFor(a, shape), a.Offset);
}
