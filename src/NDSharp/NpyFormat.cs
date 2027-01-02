// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace NDSharp;

/// <summary>
/// Reader for NumPy's <c>.npy</c> files (format versions 1.0, 2.0 and 3.0): numeric, boolean, complex,
/// datetime64 and timedelta64 arrays, in either byte order and in C or Fortran order.
/// Object, string and structured dtypes are rejected: reading them would need pickle or a record type.
/// </summary>
public static partial class NpyFormat
{
    private const int MaxHeaderLength = 65536;

    [GeneratedRegex(@"'descr'\s*:\s*'([^']*)'")]
    private static partial Regex Descr();

    [GeneratedRegex(@"'fortran_order'\s*:\s*(True|False)")]
    private static partial Regex FortranOrder();

    [GeneratedRegex(@"'shape'\s*:\s*\(([^)]*)\)")]
    private static partial Regex ShapeTuple();

    /// <summary>Reads the file at <paramref name="path"/>.</summary>
    public static NDArray Read(string path)
    {
        using var stream = File.OpenRead(path);
        return Read(stream);
    }

    /// <summary>Reads one array from the current position of <paramref name="stream"/>.</summary>
    /// <exception cref="NDValueException">The data is not a well-formed NPY array.</exception>
    /// <exception cref="NDNotSupportedException">The dtype is not one NDSharp can hold.</exception>
    public static NDArray Read(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        Span<byte> prefix = stackalloc byte[8];
        Fill(stream, prefix);
        if (prefix[0] != 0x93 || !prefix.Slice(1, 5).SequenceEqual("NUMPY"u8))
            throw new NDValueException("not an NPY file (wrong magic bytes)");
        int major = prefix[6];
        if (major is < 1 or > 3) throw new NDValueException($"unsupported NPY format version {major}.{prefix[7]}");

        Span<byte> lengthBytes = stackalloc byte[4];
        lengthBytes.Clear();
        Fill(stream, lengthBytes[..(major == 1 ? 2 : 4)]);
        uint headerLength = BinaryPrimitives.ReadUInt32LittleEndian(lengthBytes);
        if (headerLength > MaxHeaderLength) throw new NDValueException("NPY header is too long");
        var headerBytes = new byte[headerLength];
        Fill(stream, headerBytes);
        var header = Encoding.UTF8.GetString(headerBytes);

        var descr = Descr().Match(header);
        var order = FortranOrder().Match(header);
        var tuple = ShapeTuple().Match(header);
        if (!order.Success || !tuple.Success) throw new NDValueException("NPY header has no fortran_order or shape");
        if (!descr.Success) throw new NDNotSupportedException("structured NPY dtypes are not supported");

        var (dtype, itemSize, bigEndian) = ParseDescr(descr.Groups[1].Value);
        var shape = ParseShape(tuple.Groups[1].Value);
        long count = 1;
        foreach (var d in shape)
        {
            count *= d;
            if (count > int.MaxValue) throw new NDValueException("array is too big");
        }
        long byteCount = count * itemSize;
        if (byteCount > Array.MaxLength) throw new NDValueException("array is too big");
        // Checked before allocating: a short file with a huge shape must not reserve the memory first.
        if (stream.CanSeek && stream.Length - stream.Position < byteCount) throw new NDValueException("NPY file is truncated");

        var raw = new byte[byteCount];
        Fill(stream, raw);
        var buffer = Decode(raw, dtype, itemSize, bigEndian, (int)count);

        if (order.Groups[1].Value == "True" && shape.Length > 1)
        {
            // Fortran order is C order of the reversed shape, seen through reversed strides.
            var strides = new int[shape.Length];
            int stride = 1;
            for (int i = 0; i < shape.Length; i++)
            {
                strides[i] = stride;
                stride *= shape[i];
            }
            return new NDArray(dtype, buffer, shape, strides, 0, null).Copy();
        }
        return new NDArray(dtype, buffer, shape);
    }

    private static void Fill(Stream stream, Span<byte> destination)
    {
        if (stream.ReadAtLeast(destination, destination.Length, throwOnEndOfStream: false) < destination.Length)
            throw new NDValueException("NPY file is truncated");
    }

    private static int[] ParseShape(string text)
    {
        var parts = text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var shape = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
            if (!int.TryParse(parts[i].TrimEnd('L'), out shape[i]) || shape[i] < 0)
                throw new NDValueException($"invalid dimension '{parts[i]}' in the NPY shape");
        return shape;
    }

    private static (DType DType, int ItemSize, bool BigEndian) ParseDescr(string descr)
    {
        if (descr.Length >= 3)
        {
            bool big = descr[0] == '>';
            var code = descr[1..];
            DType? dtype = code switch
            {
                "b1" => DType.Bool,
                "i1" => DType.Int8,
                "u1" => DType.UInt8,
                "i2" => DType.Int16,
                "u2" => DType.UInt16,
                "i4" => DType.Int32,
                "u4" => DType.UInt32,
                "i8" => DType.Int64,
                "u8" => DType.UInt64,
                "f2" => DType.Float16,
                "f4" => DType.Float32,
                "f8" => DType.Float64,
                "c8" => DType.Complex64,
                "c16" => DType.Complex128,
                "M8[D]" => DType.DateTime64D,
                "M8[h]" => DType.DateTime64H,
                "M8[m]" => DType.DateTime64Min,
                "M8[s]" => DType.DateTime64S,
                "M8[ms]" => DType.DateTime64Ms,
                "M8[us]" => DType.DateTime64Us,
                "M8[ns]" => DType.DateTime64Ns,
                "m8[D]" => DType.TimeDelta64D,
                "m8[h]" => DType.TimeDelta64H,
                "m8[m]" => DType.TimeDelta64Min,
                "m8[s]" => DType.TimeDelta64S,
                "m8[ms]" => DType.TimeDelta64Ms,
                "m8[us]" => DType.TimeDelta64Us,
                "m8[ns]" => DType.TimeDelta64Ns,
                _ => null,
            };
            if (dtype is { } d && descr[0] is '<' or '>' or '|' or '=')
            {
                int size = code[0] is 'M' or 'm' ? 8 : int.Parse(code.AsSpan(1), System.Globalization.CultureInfo.InvariantCulture);
                return (d, size, big);
            }
        }
        throw new NDNotSupportedException($"NPY dtype '{descr}' is not supported");
    }

    private static Array Decode(byte[] raw, DType dtype, int itemSize, bool bigEndian, int count)
    {
        // A complex item is two floating-point numbers, each swapped on its own.
        int word = dtype is DType.Complex64 or DType.Complex128 ? itemSize / 2 : itemSize;
        if (bigEndian == BitConverter.IsLittleEndian && word > 1)
            for (int i = 0; i < raw.Length; i += word)
                raw.AsSpan(i, word).Reverse();

        if (dtype == DType.Complex128 || dtype == DType.Complex64)
        {
            var complex = new Complex[count];
            for (int i = 0; i < count; i++)
                complex[i] = dtype == DType.Complex64
                    ? new Complex(BitConverter.ToSingle(raw, i * 8), BitConverter.ToSingle(raw, i * 8 + 4))
                    : new Complex(BitConverter.ToDouble(raw, i * 16), BitConverter.ToDouble(raw, i * 16 + 8));
            return complex;
        }
        if (dtype == DType.Bool)
        {
            var flags = new bool[count];
            for (int i = 0; i < count; i++) flags[i] = raw[i] != 0;
            return flags;
        }
        var result = Array.CreateInstance(dtype.ClrType(), count);
        var bytes = MemoryMarshal.CreateSpan(ref MemoryMarshal.GetArrayDataReference(result), raw.Length);
        raw.CopyTo(bytes);
        return result;
    }
}
