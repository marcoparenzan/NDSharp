// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using JupyterSharp.Kernels.CSharp;
using PlotSharp.Figures;
using SkiaSharp;

namespace NDSharp.Science;

public static partial class Lab
{
    public const string Blue = "#2a78d6", Orange = "#eb6834", Gray = "#8c8c8c", Black = "#000000";

    private static Figure? figure;
    private static Axes? axes;
    private static Artist? mappable;

    private static Figure CurrentFigure => figure ??= new Figure();
    private static Axes CurrentAxes => axes ??= CurrentFigure.AddAxes(GridCell.Single(1, 1, 0));

    /// <summary>Starts a new figure; width and height are in inches, 100 pixels each.</summary>
    public static void NewFigure(double width = 6.4, double height = 4.8)
    {
        figure = new Figure { WidthIn = width, HeightIn = height };
        axes = null;
        mappable = null;
    }

    /// <summary>Selects a panel of a grid, counted from 1 by rows.</summary>
    public static void Subplot(int rows, int cols, int index)
    {
        var cell = GridCell.Single(rows, cols, index - 1);
        axes = CurrentFigure.Axes.FirstOrDefault(a => a.Cell == cell) ?? CurrentFigure.AddAxes(cell);
    }

    private static SKColor Paint(string? color) => color is null ? CurrentAxes.NextColor() : SKColor.Parse(color);

    /// <summary>A line through the points. Style: "-", "--", ":", or a marker ("o", "x") with or without a line ("o-").</summary>
    public static void Plot(double[] x, double[] y, string? color = null, double width = 1.5, string style = "-", string? label = null, double markerSize = 6)
    {
        if (x.Length != y.Length) throw new ArgumentException($"x has {x.Length} values and y {y.Length}");
        var marker = style.FirstOrDefault(c => "ox+s^*".Contains(c));
        var line = marker == default ? style : style.Replace(marker.ToString(), "");
        CurrentAxes.Add(new Line2D(x, y, Paint(color)) { LineWidth = width, LineStyle = line.Length == 0 ? "None" : line, Marker = marker == default ? null : marker.ToString(), MarkerSize = markerSize, Label = label });
    }

    /// <summary>The points alone, without a line. Marker: "o", "x", "+", "s", "^" or "*".</summary>
    public static void Scatter(double[] x, double[] y, string? color = null, double markerSize = 6, string marker = "o", string? label = null)
        => Plot(x, y, color, style: marker, label: label, markerSize: markerSize);

    public static void Semilogx(double[] x, double[] y, string? color = null, double width = 1.5, string style = "-", string? label = null, double markerSize = 6)
    { Plot(x, y, color, width, style, label, markerSize); CurrentAxes.XScale = "log"; }

    public static void Semilogy(double[] x, double[] y, string? color = null, double width = 1.5, string style = "-", string? label = null, double markerSize = 6)
    { Plot(x, y, color, width, style, label, markerSize); CurrentAxes.YScale = "log"; }

    public static void Loglog(double[] x, double[] y, string? color = null, double width = 1.5, string style = "-", string? label = null, double markerSize = 6)
    { Plot(x, y, color, width, style, label, markerSize); CurrentAxes.XScale = "log"; CurrentAxes.YScale = "log"; }

    public static void Stem(double[] x, double[] y, string? color = null)
    {
        var paint = Paint(color);
        for (int i = 0; i < x.Length; i++) CurrentAxes.Add(new Line2D([x[i], x[i]], [0, y[i]], paint));
        CurrentAxes.Add(new Line2D(x, y, paint) { LineStyle = "None", Marker = "o" });
    }

    public static void Bar(double[] x, double[] heights, double width = 0.8, string? color = null, string? label = null)
    {
        var paint = Paint(color);
        for (int i = 0; i < x.Length; i++)
            CurrentAxes.Add(new RectPatch(x[i] - width / 2, 0, width, heights[i]) { StickyBase = true, FaceColor = paint, Label = i == 0 ? label : null });
    }

    public static void FillBetween(double[] x, double[] low, double[] high, string? color = null, double alpha = 0.3)
    {
        double[] xs = [.. x, .. x.Reverse()], ys = [.. high, .. low.Reverse()];
        CurrentAxes.Add(new PolygonPatch(xs, ys) { FaceColor = Paint(color), Alpha = alpha });
    }

    public static void Text(double x, double y, string text) => CurrentAxes.Add(new TextArtist(text, x, y));

    /// <summary>A matrix as colours; rows[0] is at the bottom unless topFirst. The extent is left, right, bottom, top.</summary>
    public static void Image(double[][] rows, double left, double right, double bottom, double top, bool topFirst = false, double? min = null, double? max = null)
    {
        var image = new ImageArtist
        {
            Values = rows.SelectMany(r => r).ToArray(), Rows = rows.Length, Cols = rows[0].Length, Origin = topFirst ? "upper" : "lower",
            ExtentValue = (left, right, bottom, top), Interpolation = "nearest", VMin = min, VMax = max
        };
        CurrentAxes.Add(image);
        CurrentAxes.AspectMode = "auto";
        CurrentAxes.AspectIsAuto = true;
        mappable = image;
    }

    /// <summary>Lines of equal value of z, z[row][column] belonging to (x[column], y[row]); filled colours the bands between them.</summary>
    public static void Contour(double[] x, double[] y, double[][] z, double[] levels, string? color = null, bool filled = false)
    {
        var contour = new ContourArtist { Xs = x, Ys = y, Z = z.SelectMany(r => r).ToArray(), Levels = levels, Filled = filled, ZOrder = filled ? 1 : 2 };
        if (color is not null) contour.Colors = [SKColor.Parse(color)];
        CurrentAxes.Add(contour);
        mappable = contour;
    }

    public static void Colorbar(string? label = null) => CurrentFigure.AddColorbar(mappable ?? throw new InvalidOperationException("draw an image or contour first"), label: label);

    public static void Title(string text) => CurrentAxes.Title = text;
    public static void XLabel(string text) => CurrentAxes.XLabel = text;
    public static void YLabel(string text) => CurrentAxes.YLabel = text;
    public static void XLim(double low, double high) => CurrentAxes.XLimSet = (low, high);
    public static void YLim(double low, double high) => CurrentAxes.YLimSet = (low, high);
    public static void Grid() => CurrentAxes.Grid = true;
    public static void AxisEqual() { CurrentAxes.AspectMode = "equal"; CurrentAxes.AspectIsAuto = false; }
    public static void Legend(string location = "best") => CurrentAxes.MakeLegend(location);

    /// <summary>Shows the current figure as the output of the cell and closes it.</summary>
    public static void ShowFigure()
    {
        if (figure is null) return;
        // a single panel keeps the default margins, which in a low figure are too small for the x label
        int panels = figure.Axes.Count(a => a.Cell is not null);
        figure.Tight = panels > 1 || (panels == 1 && figure.HeightIn < 4);
        Display.Image(figure.RenderPng());
        figure = null;
        axes = null;
        mappable = null;
    }
}
