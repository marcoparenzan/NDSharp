// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using PlotSharp.Figures;
using SkiaSharp;

namespace NDSharp.Science;

/// <summary>Arrows, shapes and grids in the plane; arrows, lines and planes in space.</summary>
public static partial class Lab
{
    public const string Green = "#1b9e5a";

    // ------------------------------------------------------------------------------------------ the plane

    /// <summary>An arrow from (x0, y0), by default the origin, that advances by (x, y).</summary>
    public static void Arrow(double x, double y, string? color = null, double x0 = 0, double y0 = 0, string? label = null, double width = 2)
        => CurrentAxes.Add(new Quiver([x0], [y0], [x], [y]) { Color = Paint(color), LineWidth = width, HeadLength = 9, Label = label });

    /// <summary>The arrow of a vector of two elements.</summary>
    public static void Arrow(double[] v, string? color = null, string? label = null, double width = 2)
    {
        if (v.Length != 2) throw new ArgumentException($"an arrow in the plane needs 2 elements, not {v.Length}");
        Arrow(v[0], v[1], color, label: label, width: width);
    }

    /// <summary>A filled polygon with the given corners.</summary>
    public static void Polygon(double[] x, double[] y, string? color = null, double alpha = 0.3, string? label = null)
    {
        if (x.Length != y.Length) throw new ArgumentException($"x has {x.Length} values and y {y.Length}");
        CurrentAxes.Add(new PolygonPatch(x, y) { FaceColor = Paint(color), Alpha = alpha, Label = label });
    }

    /// <summary>The square grid of side 1, from -extent to extent, after the 2 by 2 matrix a has moved it.
    /// The identity gives the grid before the movement.</summary>
    public static void TransformedGrid(double[,] a, int extent = 3, string color = Gray, double width = 0.8)
    {
        if (a.GetLength(0) != 2 || a.GetLength(1) != 2) throw new ArgumentException("the grid moves by a 2 by 2 matrix");
        var paint = SKColor.Parse(color);
        void Segment(double x0, double y0, double x1, double y1)
        {
            var p = Multiply(a, [x0, y0]);
            var q = Multiply(a, [x1, y1]);
            CurrentAxes.Add(new Line2D([p[0], q[0]], [p[1], q[1]], paint) { LineWidth = width });
        }
        for (int k = -extent; k <= extent; k++)
        {
            Segment(k, -extent, k, extent);
            Segment(-extent, k, extent, k);
        }
    }

    // ------------------------------------------------------------------------------------------ space

    private static double space = 1;

    /// <summary>Makes the current panel a 3-D one, with the same unit on the three axes: z goes from -radius to radius,
    /// x and y from -4/3 radius to 4/3 radius (the box of the camera is 4 by 4 by 3). The view is in degrees.</summary>
    public static void Space(double radius = 3, double elevation = 22, double azimuth = -60)
    {
        var axes3 = CurrentAxes;
        axes3.Is3D = true;
        axes3.Anchor = (0.5, 0.5);
        axes3.View = (elevation, azimuth);
        axes3.XLimSet = axes3.YLimSet = (-radius * 4 / 3, radius * 4 / 3);
        axes3.ZLimSet = (-radius, radius);
        space = radius;
    }

    private static Axes SpaceAxes => axes is { Is3D: true } ? axes : throw new InvalidOperationException("call Space() before drawing in 3-D");

    private static double[] Three(double[] v) => v.Length == 3 ? v : throw new ArgumentException($"a vector of space needs 3 elements, not {v.Length}");

    /// <summary>An arrow in space, from the origin or from the given point.</summary>
    public static void Arrow3(double[] v, string? color = null, double[]? from = null, string? label = null, double width = 2)
    {
        var f = Three(from ?? [0, 0, 0]);
        Three(v);
        SpaceAxes.Add(new Quiver3D([f[0]], [f[1]], [f[2]], [v[0]], [v[1]], [v[2]]) { Color = Paint(color), LineWidth = width, Label = label });
    }

    public static void Plot3(double[] x, double[] y, double[] z, string? color = null, double width = 1.5, string style = "-", string? label = null)
    {
        if (x.Length != y.Length || x.Length != z.Length) throw new ArgumentException("x, y and z must have the same number of values");
        SpaceAxes.Add(new Line3D(x, y, z, Paint(color)) { LineWidth = width, LineStyle = style, Label = label });
    }

    public static void Point3(double[] p, string? color = null, double size = 40)
    {
        Three(p);
        SpaceAxes.Add(new Scatter3D { X = [p[0]], Y = [p[1]], Z = [p[2]], Colors = [Paint(color)], Sizes = [size], ZOrder = 3 });
    }

    public static void Text3(double[] p, string text) => SpaceAxes.Add(new Text3D(text, Three(p)[0], p[1], p[2]));

    /// <summary>The planes a x + b y + c z = d, each given as [a, b, c, d], cut to the box of <see cref="Space"/>.
    /// Planes drawn in one call hide each other correctly where they cross.</summary>
    public static void Planes(double[][] planes, string[]? colors = null, double alpha = 0.45)
    {
        string[] palette = colors ?? [Blue, Orange, Green];
        var patch = new Poly3D { Alpha = alpha, FaceColors = [] };
        for (int k = 0; k < planes.Length; k++)
        {
            if (planes[k].Length != 4) throw new ArgumentException("a plane is [a, b, c, d]");
            var paint = SKColor.Parse(palette[k % palette.Length]);
            foreach (var cell in PlaneCells(planes[k], space))
            {
                patch.Polygons.Add(cell);
                patch.FaceColors.Add(paint);
            }
        }
        if (patch.Polygons.Count == 0) throw new ArgumentException("no plane crosses the box: give Space() a larger radius");
        patch.FaceColor = patch.FaceColors[0];
        SpaceAxes.Add(patch);
    }

    public static void Plane(double a, double b, double c, double d, string? color = null, double alpha = 0.45)
        => Planes([[a, b, c, d]], [color ?? Blue], alpha);

    /// <summary>The plane inside the box, as a mesh of small polygons (small, so that sorting them by depth works where planes cross).</summary>
    internal static List<double[][]> PlaneCells(double[] plane, double radius, int cells = 48)
    {
        var normal = plane[..3];
        double d = plane[3];
        if (normal.All(v => v == 0)) throw new ArgumentException("a, b and c cannot all be zero");
        double[] half = [radius * 4 / 3, radius * 4 / 3, radius];
        // solve for the variable with the largest coefficient, and mesh the other two
        int s = Array.IndexOf(normal, normal.MaxBy(Math.Abs));
        int u = (s + 1) % 3, v = (s + 2) % 3;
        double[] Point(double pu, double pv)
        {
            var p = new double[3];
            p[u] = pu; p[v] = pv; p[s] = (d - normal[u] * pu - normal[v] * pv) / normal[s];
            return p;
        }
        var result = new List<double[][]>();
        for (int i = 0; i < cells; i++)
            for (int j = 0; j < cells; j++)
            {
                double u0 = -half[u] + 2 * half[u] * i / cells, u1 = -half[u] + 2 * half[u] * (i + 1) / cells;
                double v0 = -half[v] + 2 * half[v] * j / cells, v1 = -half[v] + 2 * half[v] * (j + 1) / cells;
                List<double[]> polygon = [Point(u0, v0), Point(u1, v0), Point(u1, v1), Point(u0, v1)];
                polygon = Clip(Clip(polygon, s, half[s], 1), s, half[s], -1);
                if (polygon.Count > 2) result.Add(polygon.ToArray());
            }
        return result;
    }

    /// <summary>Keeps the part of a polygon where side * p[axis] is at most limit.</summary>
    private static List<double[]> Clip(List<double[]> polygon, int axis, double limit, int side)
    {
        var kept = new List<double[]>();
        for (int i = 0; i < polygon.Count; i++)
        {
            double[] p = polygon[i], q = polygon[(i + 1) % polygon.Count];
            double dp = side * p[axis] - limit, dq = side * q[axis] - limit;
            if (dp <= 0) kept.Add(p);
            if (dp * dq < 0) kept.Add(p.Map(q, (a, b) => a + dp / (dp - dq) * (b - a)));
        }
        return kept;
    }

    /// <summary>An arrow from the origin to a complex number, in the complex plane.</summary>
    public static void Arrow(System.Numerics.Complex z, string? color = null, string? label = null, double width = 2)
        => Arrow(z.Real, z.Imaginary, color, label: label, width: width);

    public static void Circle(double radius = 1, double x0 = 0, double y0 = 0, string color = Gray, double width = 1)
    {
        var t = Linspace(0, 2 * Math.PI, 241);
        Plot(t.Map(a => x0 + radius * Math.Cos(a)), t.Map(a => y0 + radius * Math.Sin(a)), color, width);
    }

    /// <summary>The surface z = f(x, y) over a square of half side <paramref name="extent"/> (by default the box of
    /// <see cref="Space"/>), darker where it is lower. Parts above or below the box are cut away.</summary>
    public static void Surface(Func<double, double, double> f, double? extent = null, int cells = 40, string? color = null, double alpha = 0.85)
    {
        double half = extent ?? space * 4 / 3, top = space;
        var corners = new double[cells + 1, cells + 1][];
        for (int i = 0; i <= cells; i++)
            for (int j = 0; j <= cells; j++)
            {
                double x = -half + 2 * half * i / cells, y = -half + 2 * half * j / cells;
                corners[i, j] = [x, y, f(x, y)];
            }
        var paint = SKColor.Parse(color ?? Blue);
        var patch = new Poly3D { Alpha = alpha, FaceColors = [], EdgeColor = SKColor.Parse(Gray), LineWidth = 0.2 };
        for (int i = 0; i < cells; i++)
            for (int j = 0; j < cells; j++)
            {
                List<double[]> polygon = [corners[i, j], corners[i + 1, j], corners[i + 1, j + 1], corners[i, j + 1]];
                polygon = Clip(Clip(polygon, 2, top, 1), 2, top, -1);
                if (polygon.Count < 3) continue;
                double light = Math.Clamp(0.5 + polygon.Average(p => p[2]) / (2 * top), 0, 1);
                byte Mix(byte channel) => (byte)(channel * (1 - light) * 0.9 + channel * light + (255 - channel) * light * 0.6);
                patch.Polygons.Add(polygon.ToArray());
                patch.FaceColors.Add(new SKColor(Mix(paint.Red), Mix(paint.Green), Mix(paint.Blue)));
            }
        if (patch.Polygons.Count == 0) throw new ArgumentException("the surface is outside the box: give Space() a larger radius");
        patch.FaceColor = patch.FaceColors[0];
        SpaceAxes.Add(patch);
    }

    public static void ZLabel(string text) => CurrentAxes.ZLabel = text;
}
