// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Numerics;
using MathemaSharp.Arrays;

namespace NDSharp;

/// <summary>Code written once for any element type, called with the type an array turns out to hold.</summary>
internal interface IElementVisitor<TResult>
{
    TResult Visit<T>() where T : unmanaged;
}

/// <summary>The one place where a <see cref="DType"/> becomes a CLR element type. Everything behind it is generic.</summary>
internal static class Dispatch
{
    /// <summary>Calls <paramref name="visitor"/> with the element type that stores <paramref name="dtype"/>: dates and durations are
    /// <c>long</c>, both complex dtypes are <see cref="Complex"/>.</summary>
    public static TResult Element<TVisitor, TResult>(DType dtype, TVisitor visitor) where TVisitor : struct, IElementVisitor<TResult>
        => dtype.Storage() switch
        {
            DType.Bool => visitor.Visit<bool>(),
            DType.Int8 => visitor.Visit<sbyte>(),
            DType.UInt8 => visitor.Visit<byte>(),
            DType.Int16 => visitor.Visit<short>(),
            DType.UInt16 => visitor.Visit<ushort>(),
            DType.Int32 => visitor.Visit<int>(),
            DType.UInt32 => visitor.Visit<uint>(),
            DType.Int64 => visitor.Visit<long>(),
            DType.UInt64 => visitor.Visit<ulong>(),
            DType.Float16 => visitor.Visit<Half>(),
            DType.Float32 => visitor.Visit<float>(),
            DType.Float64 => visitor.Visit<double>(),
            DType.Complex64 or DType.Complex128 => visitor.Visit<Complex>(),
            _ => throw new NDNotSupportedException($"unsupported dtype {dtype}"),
        };
}
