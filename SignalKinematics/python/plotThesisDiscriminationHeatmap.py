#!/usr/bin/env python3
"""Private-work (thesis) cmsstyle version of the mu-mu-mu pair-assignment heatmaps.

Same content as plotDiscriminationHeatmap.py --private-work (matplotlib): for
each discrimination variable, the percentage of signal events in which the OS
dimuon pair with the SMALLER value of the variable is the pair from A -> mumu
(SKNanoAnalyzer SignalKinematics.cc, PairStudy/correctness), at each simulated
(m_H+, m_A) point. Read from results/<era>/<channel>/discrimination_summary.json;
nothing is recomputed.

  - linear (Delaunay) interpolation between the simulated points over the
    simulated region 15 GeV <= m_A <= m_H+ - 5 GeV, with the boundary
    m_A = m_H+ - 5 GeV drawn and the simulated points marked,
  - red-yellow-green scale from 0 to 100%, white where the point is not
    simulated; the scale is one vertical bar shared by the panels, set to
    the right of them (colorbar.pdf), so each panel has the frame of the other square plots,
  - "Private work (CMS simulation)" (cmsstyle, iPos=11), the channel, era,
    and criterion in the empty m_A > m_H+ corner,
  - PDF output: plots/PW/DiscriminationHeatmaps/<era>/<channel>/<variable>.pdf
    and colorbar.pdf.

  python3 python/plotThesisDiscriminationHeatmap.py --era 2018 --channel SR3Mu
"""
import argparse
import json
import math
import os
from array import array

import ROOT
import cmsstyle as CMS

ROOT.gROOT.SetBatch(True)

WORKDIR = os.environ["WORKDIR"]
PRIVATE_WORK_TEXT = "Private work (CMS simulation)"

MHC_VALUES = [70, 85, 100, 115, 130, 145, 160]
MA_MAP = {
    70: [15, 18, 40, 55, 65],
    85: [15, 21, 70, 80],
    100: [15, 24, 60, 75, 95],
    115: [15, 27, 87, 110],
    130: [15, 30, 55, 83, 90, 100, 125],
    145: [15, 35, 92, 140],
    160: [15, 50, 85, 98, 120, 135, 155],
}
VARIABLES = ("mass", "gamma", "mT")
CRITERIA = {
    "mass": "Smaller m(#mu#mu)",
    "gamma": "Smaller p_{T}(#mu#mu)/m(#mu#mu)",
    "mT": "Smaller m_{T}(#mu, p_{T}^{miss})",
}
CHANNEL_LABELS = {"SR3Mu": "#mu#mu#mu"}

GRID_COLOR = ROOT.kGray + 1
AXIS_LABEL_SIZE = 0.042
INFO_TEXT_SIZE = 0.040     # as the mass label of the other thesis plots
BAR_WIDTH = 130           # px, against the 596 px panels
BAR_TITLE_OFFSET = 1.55
BAR_TITLE_SIZE = 0.05


def set_palette():
    """Red (0%) - yellow (50%) - green (100%), as matplotlib's RdYlGn."""
    hexes = ["#a50026", "#f46d43", "#ffffbf", "#66bd63", "#006837"]
    stops = array("d", [0.0, 0.25, 0.5, 0.75, 1.0])
    rgb = [ROOT.TColor.GetColor(h) for h in hexes]
    red = array("d", [ROOT.gROOT.GetColor(c).GetRed() for c in rgb])
    green = array("d", [ROOT.gROOT.GetColor(c).GetGreen() for c in rgb])
    blue = array("d", [ROOT.gROOT.GetColor(c).GetBlue() for c in rgb])
    ROOT.TColor.CreateGradientColorTable(len(stops), stops, red, green, blue, 100)
    ROOT.gStyle.SetNumberContours(100)


def style():
    CMS.setCMSStyle()
    CMS.SetExtraText("")
    CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
    CMS.SetLumi(None, run="")
    CMS.SetEnergy(13)


MA_RANGE = (15.0, 155.0)
MASS_GAP = 5.0            # simulated grid: m_A <= m_H+ - 5 GeV
N_INTERP = 300            # interpolation bins per axis
BOUNDARY_STYLE = 2
BOUNDARY_LABEL_MHC = 120.0  # GeV, where the label along the boundary starts


def graph(data, variable):
    g = ROOT.TGraph2D()
    g.SetName(f"g_{variable}")
    for mhc in MHC_VALUES:
        for ma in MA_MAP[mhc]:
            point = data.get(f"MHc{mhc}_MA{ma}", {}).get(variable)
            if point is not None:
                g.AddPoint(mhc, ma, point["correctness"])
    return g


def plot(data, variable, era, channel, output):
    x_lo, x_hi = MHC_VALUES[0], MHC_VALUES[-1]
    # The frame is the simulated range: 70 <= m_H+ <= 160 GeV,
    # 15 <= m_A <= 155 GeV.
    frame_x = (x_lo, x_hi)
    # The canvas and margins of the other square thesis plots (no z axis), so
    # the frame has the same size on the page; the colour scale, shared by
    # all panels, is a separate bar (plot_colorbar).
    canv = CMS.cmsCanvas(f"c_{variable}", *frame_x, *MA_RANGE,
                         "m_{H^{+}} [GeV]", "m_{A} [GeV]",
                         square=True, iPos=11, extraSpace=0.0)
    set_palette()
    # Labels every 20 GeV: every 10 GeV crowds the axis at the printed size.
    CMS.GetCmsCanvasHist(canv).GetXaxis().SetNdivisions(505)

    # Linear (Delaunay) interpolation between the simulated points. It is
    # defined inside their convex hull, whose upper edge is the boundary
    # m_A = m_H+ - 5 GeV and whose lower edge is m_A = 15 GeV.
    g = graph(data, variable)
    g.SetNpx(N_INTERP)
    g.SetNpy(N_INTERP)
    surface = g.GetHistogram()
    surface.SetMinimum(0.0)
    surface.SetMaximum(100.0)
    # Outside the hull the histogram is 0, which COL leaves unpainted; a real
    # value of 0 is kept visible by nudging it up.
    for ix in range(1, surface.GetNbinsX() + 1):
        for iy in range(1, surface.GetNbinsY() + 1):
            x = surface.GetXaxis().GetBinCenter(ix)
            y = surface.GetYaxis().GetBinCenter(iy)
            inside = 15.0 <= y <= x - MASS_GAP
            if not inside:
                surface.SetBinContent(ix, iy, 0.0)
            elif surface.GetBinContent(ix, iy) <= 0:
                surface.SetBinContent(ix, iy, 1e-3)
    surface.Draw("COL SAME")

    boundary = ROOT.TLine(x_lo, x_lo - MASS_GAP, x_hi, x_hi - MASS_GAP)
    boundary.SetLineColor(ROOT.kBlack)
    boundary.SetLineStyle(BOUNDARY_STYLE)
    boundary.SetLineWidth(2)
    boundary.Draw()

    # The frame clips markers, so the points are drawn on a transparent pad
    # over the whole canvas (coordinates 0-1 = NDC), and the points on the
    # frame edges come out whole.
    lm, rm = canv.GetLeftMargin(), canv.GetRightMargin()
    bm, tm = canv.GetBottomMargin(), canv.GetTopMargin()

    def ndc(x, y):
        return (lm + (x - frame_x[0]) / (frame_x[1] - frame_x[0]) * (1 - lm - rm),
                bm + (y - MA_RANGE[0]) / (MA_RANGE[1] - MA_RANGE[0]) * (1 - bm - tm))

    overlay = ROOT.TPad(f"overlay_{variable}", "", 0, 0, 1, 1)
    overlay.SetFillStyle(4000)
    overlay.SetFrameFillStyle(4000)
    overlay.SetFrameLineWidth(0)
    overlay.SetMargin(0, 0, 0, 0)
    overlay.Draw()
    overlay.cd()
    keep = [overlay]
    for mhc in MHC_VALUES:
        for ma in MA_MAP[mhc]:
            marker = ROOT.TMarker(*ndc(mhc, ma), 20)
            marker.SetMarkerSize(0.9)
            marker.SetMarkerColor(ROOT.kBlack)
            marker.Draw()
            keep.append(marker)
    canv.cd()

    info = ROOT.TLatex()
    info.SetNDC()
    info.SetTextFont(42)
    info.SetTextSize(INFO_TEXT_SIZE)
    info.SetTextAlign(13)
    left = canv.GetLeftMargin() + 0.045
    info.DrawLatex(left, 0.825, f"{CHANNEL_LABELS.get(channel, channel)}, {era} simulation")
    info.DrawLatex(left, 0.77, CRITERIA[variable])

    # No legend: it would run into the boundary; the caption names the markers.

    # The boundary is labelled along the line, in the empty region above it.
    (x1, y1), (x2, y2) = ndc(x_lo, x_lo - MASS_GAP), ndc(x_hi, x_hi - MASS_GAP)
    angle = math.degrees(math.atan2((y2 - y1) * canv.GetWh(), (x2 - x1) * canv.GetWw()))
    bx, by = ndc(BOUNDARY_LABEL_MHC, BOUNDARY_LABEL_MHC - MASS_GAP)
    boundary_label = ROOT.TLatex()
    boundary_label.SetNDC()
    boundary_label.SetTextFont(42)
    boundary_label.SetTextSize(INFO_TEXT_SIZE)
    boundary_label.SetTextAlign(11)
    boundary_label.SetTextAngle(angle)
    boundary_label.DrawLatex(bx, by + 0.03, "m_{A} = m_{H^{+}} #minus 5 GeV")

    # cmsCanvas has drawn the CMS block (iPos=11) already; drawing it again
    # would print it twice (bolder than in the other plots).
    canv.RedrawAxis()
    os.makedirs(os.path.dirname(output), exist_ok=True)
    CMS.SaveCanvas(canv, output, close=True)


def plot_colorbar(output):
    """Vertical colour scale shared by the panels, set to the right of them.

    The canvas has the panel height (572 px) and the frame's top and bottom
    margins, so printed at BAR_WIDTH / 596 of a panel width the bar spans
    the panel frames and its text has the printed size of the panel axis
    text.
    """
    width, height = BAR_WIDTH, 572
    canv = ROOT.TCanvas("c_colorbar", "", width, height)
    canv.SetCanvasSize(width, height)  # batch mode does not keep the window size
    bar_left = 0.04
    bar_right = bar_left + 22.0 / width
    canv.SetMargin(bar_left, 1 - bar_right, 0.145, 0.07)
    set_palette()
    bar = ROOT.TH2D("h_colorbar", "", 1, 0, 1, 200, 0, 100)
    bar.SetDirectory(0)
    for iy in range(1, 201):
        bar.SetBinContent(1, iy, bar.GetYaxis().GetBinCenter(iy))
    bar.SetMinimum(0.0)
    bar.SetMaximum(100.0)
    bar.SetStats(0)
    for ax in (bar.GetXaxis(), bar.GetYaxis()):
        ax.SetLabelSize(0)
        ax.SetTickLength(0)
        ax.SetNdivisions(0)
    bar.Draw("COL")
    canv.Update()

    # Text sizes are fractions of the narrower side (the width here, the
    # height in the panels), so they are scaled to the panel height.
    scale = height / float(width)
    axis = ROOT.TGaxis(1, 0, 1, 100, 0, 100, 510, "+L")
    axis.SetLabelFont(42)
    axis.SetTitleFont(42)
    axis.SetLabelSize(AXIS_LABEL_SIZE * scale)
    axis.SetLabelOffset(0.01 * scale)
    axis.SetTickLength(0.03)  # fraction of the bar length, as the panel y ticks
    axis.SetTitle("Correct pair assignment [%]")
    axis.SetTitleSize(BAR_TITLE_SIZE * scale)
    axis.SetTitleOffset(BAR_TITLE_OFFSET)
    axis.Draw()

    frame_box = ROOT.TBox(0, 0, 1, 100)
    frame_box.SetFillStyle(0)
    frame_box.SetLineColor(ROOT.kBlack)
    frame_box.Draw()
    os.makedirs(os.path.dirname(output), exist_ok=True)
    canv.SaveAs(output)
    canv.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--era", default="2018")
    parser.add_argument("--channel", default="SR3Mu")
    parser.add_argument("--input", default=None,
                        help="default: results/<era>/<channel>/discrimination_summary.json")
    args = parser.parse_args()

    path = args.input or (f"{WORKDIR}/SignalKinematics/results/{args.era}/"
                          f"{args.channel}/discrimination_summary.json")
    with open(path) as f:
        data = json.load(f)

    style()
    outdir = f"{WORKDIR}/SignalKinematics/plots/PW/DiscriminationHeatmaps/{args.era}/{args.channel}"
    for variable in VARIABLES:
        output = os.path.join(outdir, f"{variable}.pdf")
        plot(data, variable, args.era, args.channel, output)
        print(f"Wrote {output}")
    output = os.path.join(outdir, "colorbar.pdf")
    plot_colorbar(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
