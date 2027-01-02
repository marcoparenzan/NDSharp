// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;

namespace NDSharp.Tests;

/// <summary>The byte strings were written by NumPy 2.4.6 (<c>numpy.lib.format.write_array</c>).</summary>
public class NpyFormatTests
{
    private const string F82D = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY4JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsIDMpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAAAAAD4PwAAAAAAAABAAAAAAAAA+H8AAAAAAAAIwAAAAAAAABFAAAAAAAAA8H8=";
    private const string F8Fortran = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY4JywgJ2ZvcnRyYW5fb3JkZXInOiBUcnVlLCAnc2hhcGUnOiAoMiwgMyksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAAAAAAAAAAAAAAAAAhAAAAAAAAA8D8AAAAAAAAQQAAAAAAAAABAAAAAAAAAFEA=";
    private const string I4Big = "k05VTVBZAQB2AHsnZGVzY3InOiAnPmk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDMsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAAB/////gABEXA=";
    private const string U1 = "k05VTVBZAQB2AHsnZGVzY3InOiAnfHUxJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDMsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAf/8=";
    private const string B1 = "k05VTVBZAQB2AHsnZGVzY3InOiAnfGIxJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDMsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoBAAE=";
    private const string F4 = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAMA/AAAgwA==";
    private const string F2 = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGYyJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAOP97";
    private const string C8 = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGM4JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAIA/AAAAQAAAYMAAAIC/";
    private const string C16V2 = "k05VTVBZAgB0AAAAeydkZXNjcic6ICc8YzE2JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAAAAADwPwAAAAAAAABA";
    private const string Scalar = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY4JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKCksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAAAAAAMQA==";
    private const string Empty = "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY4JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsIDMpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=";
    private const string M8 = "k05VTVBZAQB2AHsnZGVzY3InOiAnPG04W21zXScsICdmb3J0cmFuX29yZGVyJzogRmFsc2UsICdzaGFwZSc6ICgyLCksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoBAAAAAAAAAAIAAAAAAAAA";

    private static NDArray Read(string base64) => NpyFormat.Read(new MemoryStream(Convert.FromBase64String(base64)));

    [Fact]
    public void ReadsTwoDimensionalFloats()
    {
        var a = Read(F82D);
        Assert.Equal(DType.Float64, a.DType);
        Assert.Equal(new[] { 2, 3 }, a.Shape);
        Assert.Equal(new[] { 1.5, 2.0, double.NaN, -3.0, 4.25, double.PositiveInfinity }, a.ToArray<double>());
    }

    [Fact]
    public void FortranOrderComesBackInRowOrder()
    {
        var a = Read(F8Fortran);
        Assert.Equal(new[] { 2, 3 }, a.Shape);
        Assert.Equal(new double[] { 0, 1, 2, 3, 4, 5 }, a.ToArray<double>());
    }

    [Fact]
    public void ReadsBigEndianAndSmallTypes()
    {
        Assert.Equal(new[] { 1, -2, 70000 }, Read(I4Big).ToArray<int>());
        Assert.Equal(new byte[] { 0, 127, 255 }, Read(U1).ToArray<byte>());
        Assert.Equal(new[] { true, false, true }, Read(B1).ToArray<bool>());
        Assert.Equal(new[] { 1.5f, -2.5f }, Read(F4).ToArray<float>());
        Assert.Equal(new[] { (Half)0.5, (Half)65504 }, Read(F2).ToArray<Half>());
    }

    [Fact]
    public void ReadsComplexAndVersionTwo()
    {
        Assert.Equal(DType.Complex64, Read(C8).DType);
        Assert.Equal(new Complex(-3.5, -1), Read(C8).GetAt(1));
        Assert.Equal(new Complex(1, 2), Read(C16V2).GetAt(0));
    }

    [Fact]
    public void ReadsScalarEmptyAndTimedelta()
    {
        Assert.Equal(0, Read(Scalar).Ndim);
        Assert.Equal(3.5, Read(Scalar).ToScalar());
        Assert.Equal(new[] { 0, 3 }, Read(Empty).Shape);
        Assert.Equal(DType.TimeDelta64Ms, Read(M8).DType);
    }

    [Fact]
    public void RejectsWhatIsNotAnArrayItCanHold()
    {
        Assert.Throws<NDValueException>(() => NpyFormat.Read(new MemoryStream("not numpy at all"u8.ToArray())));
        var bytes = Convert.FromBase64String(F82D);
        Assert.Throws<NDValueException>(() => NpyFormat.Read(new MemoryStream(bytes[..^1])));
        var text = System.Text.Encoding.Latin1.GetString(bytes).Replace("<f8", "|O8");
        Assert.Throws<NDNotSupportedException>(() => NpyFormat.Read(new MemoryStream(System.Text.Encoding.Latin1.GetBytes(text))));
    }
}
