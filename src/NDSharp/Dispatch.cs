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

/// <summary>As <see cref="IElementVisitor{TResult}"/>, for code that needs a real number.</summary>
internal interface INumberVisitor<TResult>
{
    TResult Visit<T>() where T : unmanaged, INumber<T>;
}

/// <summary>For code that needs an integer.</summary>
internal interface IIntegerVisitor<TResult>
{
    TResult Visit<T>() where T : unmanaged, IBinaryInteger<T>;
}

/// <summary>For code that needs an IEEE floating-point number.</summary>
internal interface IFloatVisitor<TResult>
{
    TResult Visit<T>() where T : unmanaged, IFloatingPointIeee754<T>;
}

/// <summary>For code that needs a number, real or complex.</summary>
internal interface IScalarVisitor<TResult>
{
    TResult Visit<T>() where T : unmanaged, INumberBase<T>;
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

    /// <summary>The numeric dtypes: bool, complex and the temporal dtypes are not among them.</summary>
    public static TResult Number<TVisitor, TResult>(DType dtype, TVisitor visitor) where TVisitor : struct, INumberVisitor<TResult>
        => dtype switch
        {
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
            _ => throw new NDNotSupportedException($"unsupported dtype {dtype}"),
        };

    public static TResult Integer<TVisitor, TResult>(DType dtype, TVisitor visitor) where TVisitor : struct, IIntegerVisitor<TResult>
        => dtype switch
        {
            DType.Int8 => visitor.Visit<sbyte>(),
            DType.UInt8 => visitor.Visit<byte>(),
            DType.Int16 => visitor.Visit<short>(),
            DType.UInt16 => visitor.Visit<ushort>(),
            DType.Int32 => visitor.Visit<int>(),
            DType.UInt32 => visitor.Visit<uint>(),
            DType.Int64 => visitor.Visit<long>(),
            DType.UInt64 => visitor.Visit<ulong>(),
            _ => throw new NDNotSupportedException($"unsupported dtype {dtype}"),
        };

    public static TResult Float<TVisitor, TResult>(DType dtype, TVisitor visitor) where TVisitor : struct, IFloatVisitor<TResult>
        => dtype switch
        {
            DType.Float16 => visitor.Visit<Half>(),
            DType.Float32 => visitor.Visit<float>(),
            DType.Float64 => visitor.Visit<double>(),
            _ => throw new NDNotSupportedException($"{dtype} is not a floating dtype"),
        };

    /// <summary>Every storage type that is a number: all but bool.</summary>
    public static TResult Scalar<TVisitor, TResult>(DType dtype, TVisitor visitor) where TVisitor : struct, IScalarVisitor<TResult>
        => dtype.Storage() == DType.Complex128 || dtype.Storage() == DType.Complex64 ? visitor.Visit<Complex>()
            : dtype.Storage() switch
            {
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
                _ => throw new NDNotSupportedException($"unsupported dtype {dtype}"),
            };
}
