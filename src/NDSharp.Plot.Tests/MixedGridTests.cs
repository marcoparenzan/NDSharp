// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using SkiaSharp;

namespace NDSharp.Plot.Tests;

/// <summary>Tight layout of figures that mix subplot grids (NDSharp N-20, PySharp P-25).</summary>
public class MixedGridTests
{
    [Fact]
    public void A_wide_panel_over_two_narrow_ones_is_laid_out_without_overlaps()
    {
        var figure = new Figure { Tight = true };
        var top = figure.AddAxes(GridCell.Single(2, 1, 0));
        var left = figure.AddAxes(GridCell.Single(2, 2, 2));
        var right = figure.AddAxes(GridCell.Single(2, 2, 3));
        foreach (var ax in new[] { top, left, right })
        {
            ax.Add(new Line2D([0, 1, 2], [1, 2, 3], SKColors.Red));
            ax.XLabel = "x";
            ax.Title = "t";
        }

        Assert.NotEmpty(figure.RenderPng());

        Assert.True(top.Slot.Bottom < left.Slot.Top);
        Assert.True(left.Slot.Right < right.Slot.Left);
        Assert.True(top.Slot.Left <= left.Slot.Left + 0.5f && top.Slot.Right >= right.Slot.Right - 0.5f);
        Assert.True(left.TightBox().Bottom <= figure.HeightPx);
    }
}
