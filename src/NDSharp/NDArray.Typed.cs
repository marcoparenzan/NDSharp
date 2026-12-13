// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using MathemaSharp.Arrays;

namespace NDSharp;

public sealed partial class NDArray
{
    /// <summary>The static face of this array: an <see cref="NDArray{T}"/> over the same buffer, with the same shape, strides and offset.
    /// Nothing is copied or converted, and writes are seen by both. <typeparamref name="T"/> must be the CLR element type of the storage,
    /// including signedness.</summary>
    public NDArray<T> AsTyped<T>()
    {
        if (Buffer.GetType() != typeof(T[]))
            throw new NDTypeException($"array of dtype {DType.Name()} is not backed by {typeof(T).Name}[]");
        return new NDArray<T>((T[])Buffer, Shape, Strides, Size == 0 ? 0 : Offset);   // an empty view reaches no element
    }

    /// <summary>As <see cref="AsTyped{T}"/>, for a view that lives only as long as the operation reading it: the shape and strides
    /// are this array's own, not copies.</summary>
    internal NDArray<T> Operand<T>() => NDArray<T>.Unchecked((T[])Buffer, Shape, Strides, Size == 0 ? 0 : Offset);

    /// <summary>The dynamic face of an array an operation has just created and nobody else holds: nothing is copied.</summary>
    internal static NDArray Result<T>(NDArray<T> array, DType dtype) => new(dtype, array.Buffer, array.ShapeArray, array.StridesArray, array.Offset, null);

    /// <summary>The dynamic face of a typed array: it shares the buffer, with the same shape, strides and offset. The dtype is explicit,
    /// because one CLR type serves several dtypes (dates, the two complex types), and must be stored as <typeparamref name="T"/>.</summary>
    public static NDArray FromTyped<T>(NDArray<T> array, DType dtype)
    {
        ArgumentNullException.ThrowIfNull(array);
        if (dtype.ClrType() != typeof(T)) throw new NDTypeException("dtype and element type differ");
        return new(dtype, array.Buffer, array.Shape.ToArray(), array.Strides.ToArray(), array.Offset, null);
    }
}
