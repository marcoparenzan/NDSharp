namespace NDSharp.Tests;

/// <summary>Indexing with masks and index arrays, and <c>nonzero</c>. Expected values are NumPy's.</summary>
public class IndexingDelegationTests
{
    static NDArray A() => NDArray.FromArray(Enumerable.Range(0, 12).Select(i => (long)i).ToArray(), 3, 4);
    static long[] Values(NDArray a) => a.ToArray<long>();

    [Fact]
    public void Assignment_through_a_mask()
    {
        var a = A();
        a.Put(NDArray.Scalar(-1L), np.Equal(np.Mod(A(), NDArray.WeakScalar(3L)), NDArray.WeakScalar(0L)));
        Assert.Equal([-1L, 1, 2, -1, 4, 5, -1, 7, 8, -1, 10, 11], Values(a));
    }

    [Fact]
    public void Assignment_through_an_index_array_keeps_the_last_value_of_a_repeated_index()
    {
        var a = A();
        a.Put(NDArray.FromArray(new long[] { 10, 11, 20, 21, 30, 31 }, 3, 2), NDArray.FromArray(new long[] { 2, 0, 2 }, 3), new Slice(1, 3));
        Assert.Equal([0L, 20, 21, 3, 4, 5, 6, 7, 8, 30, 31, 11], Values(a));
    }

    [Fact]
    public void Assignment_from_the_same_array_reads_before_writing()
    {
        var a = A();
        a.Put(a.Get(Slice.All, NDArray.FromArray(new long[] { 3, 1 }, 2)), Slice.All, NDArray.FromArray(new long[] { 1, 3 }, 2));
        Assert.Equal([0L, 3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9], Values(a));
    }

    [Fact]
    public void Nonzero_and_selection_of_a_view()
    {
        var a = A();
        var mask = np.Equal(np.Mod(a, NDArray.WeakScalar(5L)), NDArray.WeakScalar(0L));
        Assert.Equal(new[] { new long[] { 0, 1, 2 }, [0, 1, 2] }, np.NonZero(mask).Select(Values).ToArray());
        Assert.Equal([0L, 5, 10], Values(a.Get(mask)));
        Assert.Equal([11L, 7, 3, 8, 4, 0], Values(np.Transpose(a).Get(NDArray.FromArray(new long[] { 3, 0 }, 2), new Slice(Step: -1))));
    }
}
