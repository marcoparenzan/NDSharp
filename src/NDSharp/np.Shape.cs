// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using MathemaSharp.Arrays;

namespace NDSharp;

public static partial class np
{
    public static int NormalizeAxis(int axis, int ndim)
    {
        int r = axis < 0 ? axis + ndim : axis;
        if (r < 0 || r >= ndim) throw new NDAxisException(axis, ndim);
        return r;
    }

    // ================================================================ reshape family

    /// <summary>numpy <c>reshape</c>: one dimension may be -1 (inferred). A view whenever strides can express the new shape over the
    /// same elements, a copy otherwise, as numpy does.</summary>
    public static NDArray Reshape(NDArray a, params int[] newShape)
    {
        int unknown = -1;
        long known = 1;
        for (int i = 0; i < newShape.Length; i++)
        {
            if (newShape[i] == -1)
            {
                if (unknown >= 0) throw new NDValueException("can only specify one unknown dimension");
                unknown = i;
            }
            else if (newShape[i] < 0)
                throw new NDValueException("negative dimensions not allowed");
            else known *= newShape[i];
        }
        var resolved = (int[])newShape.Clone();
        if (unknown >= 0)
        {
            if (known == 0 || a.Size % known != 0)
                throw new NDValueException($"cannot reshape array of size {a.Size} into shape {Broadcasting.ShapeText(newShape)}");
            resolved[unknown] = (int)(a.Size / known);
        }
        if (NDArray.SizeOf(resolved) != a.Size)
            throw new NDValueException($"cannot reshape array of size {a.Size} into shape {Broadcasting.ShapeText(newShape)}");
        return ShapeOps.TryReshape(a.Shape, a.Strides, resolved, out var strides)
            ? a.ViewWith(resolved, strides, a.Offset)
            : new NDArray(a.DType, Cast.ToBuffer(a, a.DType), resolved);
    }

    public static NDArray Ravel(NDArray a) => Reshape(a, a.Size);

    /// <summary>numpy <c>flatten</c>: always a copy.</summary>
    public static NDArray Flatten(NDArray a) => new(a.DType, Cast.ToBuffer(a, a.DType), new[] { a.Size });

    public static NDArray Transpose(NDArray a, int[]? axes = null)
    {
        int n = a.Ndim;
        int[] perm = axes is null ? Enumerable.Range(0, n).Reverse().ToArray() : axes.Select(x => NormalizeAxis(x, n)).ToArray();
        if (perm.Length != n || perm.Distinct().Count() != n)
            throw new NDValueException("axes don't match array");
        var (shape, strides) = ShapeOps.Permute(a.Shape, a.Strides, perm);
        return a.ViewWith(shape, strides, a.Offset);
    }

    public static NDArray SwapAxes(NDArray a, int axis1, int axis2)
    {
        int n = a.Ndim;
        var perm = Enumerable.Range(0, n).ToArray();
        (perm[NormalizeAxis(axis1, n)], perm[NormalizeAxis(axis2, n)]) = (perm[NormalizeAxis(axis2, n)], perm[NormalizeAxis(axis1, n)]);
        return Transpose(a, perm);
    }

    public static NDArray MoveAxis(NDArray a, int source, int destination)
    {
        int n = a.Ndim;
        int s = NormalizeAxis(source, n), d = NormalizeAxis(destination, n);
        var order = Enumerable.Range(0, n).Where(i => i != s).ToList();
        order.Insert(d, s);
        return Transpose(a, order.ToArray());
    }

    public static NDArray ExpandDims(NDArray a, int axis)
    {
        var (shape, strides) = ShapeOps.ExpandDims(a.Shape, a.Strides, NormalizeAxis(axis, a.Ndim + 1));
        return a.ViewWith(shape, strides, a.Offset);
    }

    public static NDArray Squeeze(NDArray a, int? axis = null)
    {
        int? ax = axis is int x ? NormalizeAxis(x, a.Ndim) : null;
        if (ax is int k && a.Shape[k] != 1)
            throw new NDValueException("cannot select an axis to squeeze out which has size not equal to one");
        var (shape, strides) = ShapeOps.Squeeze(a.Shape, a.Strides, ax);
        return a.ViewWith(shape, strides, a.Offset);
    }

    public static NDArray BroadcastTo(NDArray a, int[] shape) => Broadcasting.BroadcastTo(a, shape);

    public static NDArray AtLeast1d(NDArray a) => a.Ndim >= 1 ? a : Reshape(a, 1);
    public static NDArray AtLeast2d(NDArray a) => a.Ndim >= 2 ? a : a.Ndim == 1 ? ExpandDims(a, 0) : Reshape(a, 1, 1);

    // ================================================================ joining

    public static NDArray Concatenate(IReadOnlyList<NDArray> arrays, int axis = 0)
    {
        if (arrays.Count == 0) throw new NDValueException("need at least one array to concatenate");
        int ndim = arrays[0].Ndim;
        if (ndim == 0) throw new NDValueException("zero-dimensional arrays cannot be concatenated");
        int ax = NormalizeAxis(axis, ndim);
        var rt = arrays[0].DType;
        foreach (var arr in arrays)
        {
            if (arr.Ndim != ndim)
                throw new NDValueException(
                    $"all the input array dimensions except for the concatenation axis must match exactly, but along dimension 0, the array at index 0 has {ndim} dimension(s) and the array at index {arrays.ToList().IndexOf(arr)} has {arr.Ndim} dimension(s)");
            for (int d = 0; d < ndim; d++)
                if (d != ax && arr.Shape[d] != arrays[0].Shape[d])
                    throw new NDValueException(
                        $"all the input array dimensions except for the concatenation axis must match exactly, but along dimension {d}, the array at index 0 has size {arrays[0].Shape[d]} and the array at index {arrays.ToList().IndexOf(arr)} has size {arr.Shape[d]}");
            rt = DTypes.Promote(rt, arr.DType);
        }
        return Dispatch.Element<ConcatenateVisitor, NDArray>(rt, new ConcatenateVisitor(arrays, rt, ax));
    }

    private readonly struct ConcatenateVisitor(IReadOnlyList<NDArray> arrays, DType dtype, int axis) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged
        {
            var parts = new NDArray<T>[arrays.Count];
            for (int i = 0; i < parts.Length; i++) parts[i] = arrays[i].CastTo(dtype).AsTyped<T>();
            return NDArray.FromTyped(Combine.Concatenate(parts, axis), dtype);
        }
    }

    public static NDArray Stack(IReadOnlyList<NDArray> arrays, int axis = 0)
    {
        if (arrays.Count == 0) throw new NDValueException("need at least one array to stack");
        foreach (var a in arrays)
            if (!a.Shape.SequenceEqual(arrays[0].Shape))
                throw new NDValueException("all input arrays must have the same shape");
        int ax = NormalizeAxis(axis, arrays[0].Ndim + 1);
        return Concatenate(arrays.Select(a => ExpandDims(a, ax)).ToList(), ax);
    }

    public static NDArray VStack(IReadOnlyList<NDArray> arrays) => Concatenate(arrays.Select(AtLeast2d).ToList(), 0);

    public static NDArray HStack(IReadOnlyList<NDArray> arrays)
    {
        var arrs = arrays.Select(AtLeast1d).ToList();
        return Concatenate(arrs, arrs[0].Ndim == 1 ? 0 : 1);
    }

    public static NDArray DStack(IReadOnlyList<NDArray> arrays)
    {
        var arrs = arrays.Select(a => a.Ndim switch
        {
            0 => Reshape(a, 1, 1, 1),
            1 => Reshape(a, 1, a.Size, 1),
            2 => ExpandDims(a, 2),
            _ => a,
        }).ToList();
        return Concatenate(arrs, 2);
    }

    // ================================================================ flipping / rolling / tiling

    public static NDArray Flip(NDArray a, params int[]? axes)
    {
        var ax = axes is null || axes.Length == 0 ? Enumerable.Range(0, a.Ndim).ToArray() : axes.Select(x => NormalizeAxis(x, a.Ndim)).ToArray();
        var strides = (int[])a.Strides.Clone();
        int off = a.Offset;
        foreach (var k in ax) off = ShapeOps.Flip(a.Shape, strides, off, k);
        return a.ViewWith((int[])a.Shape.Clone(), strides, off);
    }

    public static NDArray Fliplr(NDArray a)
    {
        if (a.Ndim < 2) throw new NDValueException("Input must be >= 2-d.");
        return Flip(a, 1);
    }

    public static NDArray Flipud(NDArray a)
    {
        if (a.Ndim < 1) throw new NDValueException("Input must be >= 1-d.");
        return Flip(a, 0);
    }

    /// <summary>numpy <c>roll</c> along one axis (or, with <paramref name="axis"/> null, on the flattened array).</summary>
    public static NDArray Roll(NDArray a, int shift, int? axis = null)
    {
        int? ax = axis is int x ? NormalizeAxis(x, a.Ndim) : null;
        return Dispatch.Element<RollVisitor, NDArray>(a.DType, new RollVisitor(a, shift, ax));
    }

    private readonly struct RollVisitor(NDArray a, int shift, int? axis) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged => NDArray.FromTyped(a.AsTyped<T>().Roll(shift, axis), a.DType);
    }

    public static NDArray Tile(NDArray a, params int[] reps)
    {
        if (reps.Any(r => r < 0)) throw new NDValueException("negative dimensions are not allowed");
        return Dispatch.Element<TileVisitor, NDArray>(a.DType, new TileVisitor(a, reps));
    }

    private readonly struct TileVisitor(NDArray a, int[] reps) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged => NDArray.FromTyped(a.AsTyped<T>().Tile(reps), a.DType);
    }

    public static NDArray Repeat(NDArray a, int repeats, int? axis = null)
    {
        int? ax = axis is int x ? NormalizeAxis(x, a.Ndim) : null;
        if (repeats < 0) throw new NDValueException("negative dimensions are not allowed");
        return Dispatch.Element<RepeatVisitor, NDArray>(a.DType, new RepeatVisitor(a, repeats, ax));
    }

    private readonly struct RepeatVisitor(NDArray a, int repeats, int? axis) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged => NDArray.FromTyped(a.AsTyped<T>().Repeat(repeats, axis), a.DType);
    }

    /// <summary>numpy <c>pad</c> for the index-mapped modes <c>edge</c>, <c>reflect</c>, <c>symmetric</c> and <c>wrap</c>, axis by axis
    /// (the extension is periodic for reflect/symmetric/wrap, so pads wider than the array behave like numpy's repeated passes).</summary>
    public static NDArray PadIndexed(NDArray a, (int before, int after)[] widths, string mode)
    {
        if (widths.Length == 1 && a.Ndim > 1) widths = Enumerable.Repeat(widths[0], a.Ndim).ToArray();
        if (widths.Length != a.Ndim) throw new NDValueException("operands could not be broadcast together with remapped shapes [original->remapped]");
        PadMode? kind = mode switch { "edge" => PadMode.Edge, "reflect" => PadMode.Reflect, "symmetric" => PadMode.Symmetric, "wrap" => PadMode.Wrap, _ => null };
        bool padded = false;
        for (int ax = 0; ax < a.Ndim; ax++)
        {
            var (before, after) = widths[ax];
            if (before < 0 || after < 0) throw new NDValueException("index can't contain negative values");
            if (before == 0 && after == 0) continue;
            if (a.Shape[ax] == 0) throw new NDValueException($"can't extend empty axis {ax} using modes other than 'constant' or 'empty'");
            if (kind is null) throw new NDValueException($"mode '{mode}' is not supported");
            padded = true;
        }
        return padded ? Dispatch.Element<PadVisitor, NDArray>(a.DType, new PadVisitor(a, widths, kind!.Value)) : a;
    }

    private readonly struct PadVisitor(NDArray a, (int before, int after)[] widths, PadMode mode) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged => NDArray.FromTyped(a.AsTyped<T>().Pad(widths, mode), a.DType);
    }

    /// <summary>numpy <c>pad</c> with <c>mode='constant'</c> (value 0 by default).</summary>
    public static NDArray PadConstant(NDArray a, (int before, int after)[] widths, object? value = null)
    {
        if (widths.Length == 1 && a.Ndim > 1) widths = Enumerable.Repeat(widths[0], a.Ndim).ToArray();
        if (widths.Length != a.Ndim) throw new NDValueException("operands could not be broadcast together with remapped shapes [original->remapped]");
        foreach (var (before, after) in widths)
            if (before < 0 || after < 0) throw new NDValueException("index can't contain negative values");
        var fill = value is null ? null : NDArray.Scalar(value, a.DType);
        return Dispatch.Element<PadConstantVisitor, NDArray>(a.DType, new PadConstantVisitor(a, widths, fill));
    }

    private readonly struct PadConstantVisitor(NDArray a, (int before, int after)[] widths, NDArray? fill) : IElementVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged
            => NDArray.FromTyped(a.AsTyped<T>().Pad(widths, fill is null ? default(T) : fill.AsTyped<T>().Item), a.DType);
    }
}
