// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using JupyterSharp.Kernels.CSharp;
using MathemaSharp.Circuits;

namespace NDSharp.Science;

public static partial class Lab
{
    /// <summary>Draws a schematic, one element per line, as in MatSharp.</summary>
    public static void Schematic(string title, params string[] lines) => Display.Html(PlotSharp.Schematic.ToSvg(string.Join('\n', lines), title));

    public static DcSolution CircuitDc(params string[] netlist) => CircuitAnalysis.Dc(Netlist.Parse(string.Join('\n', netlist)));
    public static AcSolution CircuitAc(string[] netlist, double[] frequencies) => CircuitAnalysis.Ac(Netlist.Parse(string.Join('\n', netlist)), frequencies);
    public static AcSolution CircuitAc(string[] netlist, double frequency) => CircuitAc(netlist, [frequency]);
    public static TransientSolution CircuitTran(string[] netlist, double step, double end, bool euler = false)
        => CircuitAnalysis.Transient(Netlist.Parse(string.Join('\n', netlist)), step, end, euler ? Integration.BackwardEuler : Integration.Trapezoidal);

    /// <summary>A player for a mono signal. It is scaled to its peak unless normalize is false, when it must lie between -1 and 1.</summary>
    public static void Sound(double[] signal, int rate, bool normalize = true)
    {
        var peak = signal.Length == 0 ? 0 : signal.Max(Math.Abs);
        if (!normalize && peak > 1) throw new ArgumentException("with normalize: false the signal must lie between -1 and 1");
        var scale = normalize && peak > 0 ? peak : 1;
        using var stream = new MemoryStream();
        using (var w = new BinaryWriter(stream))
        {
            w.Write("RIFF"u8); w.Write(36 + 2 * signal.Length); w.Write("WAVEfmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1);
            w.Write(rate); w.Write(2 * rate); w.Write((short)2); w.Write((short)16); w.Write("data"u8); w.Write(2 * signal.Length);
            foreach (var v in signal) w.Write((short)Math.Round(32767 * v / scale));
        }
        Display.Html($"<audio controls src=\"data:audio/wav;base64,{Convert.ToBase64String(stream.ToArray())}\"></audio>");
    }
}
