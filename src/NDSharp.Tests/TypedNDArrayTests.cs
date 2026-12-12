using MathemaSharp.Arrays;
using Xunit;

/// <summary>The cases of the former NDSharp.NDArray&lt;T&gt;, with the same expected values, on the typed array that replaced it.</summary>
public class TypedNDArrayTests
{
    static NDArray<T> Make<T>(T[] values, params int[] shape) => NDArray<T>.From(values, shape);

    [Fact] public void DecimalStorageRetainsSmallIncrement()
    {
        var x = Make([1m, 0.0000000000000000000000001m], 2);
        Assert.Equal(1.0000000000000000000000001m, x.Sum().Item);
    }
    [Fact] public void TransposeHonorsStridesAndSharesWrites()
    {
        var x = Make([9007199254740993L, 2, 3, 4, 5, 6], 2, 3);
        var t = x.Transpose();
        Assert.Equal([9007199254740993L, 4, 2, 5, 3, 6], t.ToArray());
        t[2, 1] = 99; Assert.Equal(99L, x[1, 2]);
    }
    [Fact] public void AddUsesLogicalOrder()
    {
        var x = Make([1, 2, 3, 4], 2, 2);
        Assert.Equal([2, 5, 5, 8], (x + x.Transpose()).ToArray());
    }
    [Fact] public void ShapeAndInputAreCopied()
    {
        int[] data = [1, 2]; int[] shape = [2];
        var x = Make(data, shape); data[0] = 9; shape[0] = 9;
        Assert.Equal(1, x[0]); Assert.Equal(2, x.Shape[0]);
    }
    [Fact] public void ScalarAndEmptyArrays()
    {
        Assert.Equal(7, Make([7]).Sum().Item);
        Assert.Empty(Make<int>([], 0, 3).Transpose().ToArray());
    }
    [Fact] public void InvalidShapeAxesAndIndices()
    {
        Assert.Throws<ArgumentException>(() => Make([1], 2));
        var x = Make([1, 2], 1, 2);
        Assert.Throws<ArgumentException>(() => x.Transpose(0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => x[0, 2]);
    }

    [Fact] public void DotHandlesReverseSlice()
    {
        var x = Make([1L, 2, 3], 3);
        Assert.Equal(10L, x.MatMul(x.View(Selector.Slice(step: -1))).Item);
    }
    [Fact] public void MatMulRectangular()
    {
        var a = Make([1, 2, 3, 4, 5, 6], 2, 3);
        var b = Make([7, 8, 9, 10, 11, 12], 3, 2);
        var c = a.MatMul(b);
        Assert.Equal([58, 64, 139, 154], c.ToArray());
        c[0, 0] = 0; Assert.Equal(1, a[0, 0]); Assert.Equal(7, b[0, 0]);
    }
    [Fact] public void MatMulViews()
    {
        var a = Make([1, 2, 3, 4, 5, 6], 2, 3);
        Assert.Equal([14, 32, 32, 77], a.MatMul(a.Transpose()).ToArray());
        var reversed = a.View(.., Selector.Slice(step: -1));
        Assert.Equal([14, 32, 32, 77], reversed.MatMul(reversed.Transpose()).ToArray());
    }
    [Fact] public void EmptyInnerDimensionProducesZero()
    {
        var a = Make<int>([], 2, 0);
        var b = Make<int>([], 0, 3);
        Assert.Equal([0, 0, 0, 0, 0, 0], a.MatMul(b).ToArray());
        Assert.Equal(0, Make<int>([], 0).MatMul(Make<int>([], 0)).Item);
    }
    [Fact] public void RankAndDimensionErrors()
    {
        var a = Make([1, 2], 2);
        var b = Make([1], 1);
        Assert.Throws<ArgumentException>(() => a.MatMul(b));
        Assert.Throws<ArgumentException>(() => Make([1, 2], 1, 2).MatMul(Make([1], 1, 1)));
    }

    [Fact] public void ReverseSliceSharesStorage()
    {
        var x = Make([1L, 2, 3, 4, 5], 5);
        var reverse = x.View(Selector.Slice(4, null, -2));
        Assert.Equal([5L, 3, 1], reverse.ToArray());
        reverse[1] = 99; Assert.Equal(99L, x[2]); Assert.Equal(3, reverse.Size);
    }
    [Fact] public void SliceTransposeComposition()
    {
        var x = Make([1, 2, 3, 4, 5, 6], 2, 3);
        Assert.Equal([5, 6, 2, 3], x.View(.., 1..3).Transpose().View(.., Selector.Slice(1, null, -1)).Transpose().ToArray());
    }
    [Fact] public void RowBroadcast()
    {
        var x = Make([1, 2, 3, 4, 5, 6], 2, 3);
        var result = x + Make([10, 20, 30], 3);
        Assert.Equal([11, 22, 33, 14, 25, 36], result.ToArray());
        result[0, 0] = 99; Assert.Equal(1, x[0, 0]);
    }
    [Fact] public void ColumnAndScalarBroadcast()
    {
        var row = Make([1m, 2, 3], 1, 3);
        var column = Make([10m, 20], 2, 1);
        Assert.Equal([11m, 12, 13, 21, 22, 23], (row + column).ToArray());
        Assert.Equal([3m, 4, 5], (row + Make([2m], 1)).ToArray());
    }
    [Fact] public void BroadcastReversedView()
    {
        var x = Make([1, 2, 3], 3).View(Selector.Slice(step: -1));
        Assert.Equal([13, 12, 11], (x + Make([10], 1)).ToArray());
    }
    [Fact] public void EmptyBroadcastAndSlice()
    {
        var x = Make<int>([], 0, 3);
        Assert.Equal([0, 3], (x + Make([1, 2, 3], 1, 3)).Shape.ToArray());
        Assert.Empty(Make([1, 2], 2).View(0..0).ToArray());
    }
    [Fact] public void InvalidArguments()
    {
        var x = Make([1, 2, 3], 3);
        Assert.Throws<ArgumentOutOfRangeException>(() => Selector.Slice(step: 0));
        Assert.Throws<ArgumentException>(() => x + Make([1, 2], 2));
    }
}
