#!/usr/bin/env python3
"""Look-elsewhere diagnostics: the scan curve and its upcrossing ladder.

Two panels per (arm, mHc), the two things a reader has to be able to
check about a Gross-Vitells trials estimate:

  scan.*        observed Z(m_{A}) for the three channels, with the
                threshold ladder drawn -- this is the field whose
                excursions are being counted, so its smoothness and the
                width of its features are visible directly.
  upcrossings.* N_u(u) against u with the fitted N_0 exp(-u/2) overlaid.
                A straight line on this semilog panel is the asymptotic
                law holding; curvature is the warning that the
                extrapolation up to Z_max is not supported.

Reads the same inputs as estimateLEE.py and re-derives the curves through
its loaders, so the plots cannot show a different statistic than the
numbers.

    python3 python/plotLEE.py --all
    python3 python/plotLEE.py --mhc 145 --statistic bandpull
"""
import argparse
import math
import os
from array import array

import ROOT
import cmsstyle as CMS

import estimateLEE
import srspaths
from plotter import LumiInfo, EnergyInfo, get_CoM_energy

ROOT.gROOT.SetBatch(True)

CHANNEL_STYLE = {
    "Combined": (ROOT.kBlack, 20),
    "SR1E2Mu": (ROOT.kAzure + 2, 21),
    "SR3Mu": (ROOT.kRed + 1, 22),
}
CHANNEL_LABEL = {
    "Combined": "e#mu#mu + #mu#mu#mu",
    "SR1E2Mu": "e#mu#mu",
    "SR3Mu": "#mu#mu#mu",
}
# Fixed so every panel of a campaign is read on one scale; the scan
# maxima are ~+3 and the deepest deficits ~-2.6.
Z_RANGE = (-4.0, 6.0)
NU_RANGE = (0.5, 200.0)


def set_lumi_header(era):
    """Same header as plotGoFPValues.py / plotLimits.py."""
    CMS.ResetAdditionalInfo()
    if era == "All":
        CMS.SetLumi(None, run=(
            f"{LumiInfo['Run2']:g} fb^{{#minus1}} "
            f"({EnergyInfo['Run2']:g} TeV) + "
            f"{LumiInfo['Run3']:g} fb^{{#minus1}}"))
        CMS.SetEnergy(0, unit=f"{EnergyInfo['Run3']:g} TeV")
    elif era in ("Run2", "Run3"):
        CMS.SetLumi(None, run=f"{LumiInfo[era]:g} fb^{{#minus1}}")
        CMS.SetEnergy(EnergyInfo[era])
    else:
        CMS.SetLumi(LumiInfo[era], run=era)
        CMS.SetEnergy(get_CoM_energy(era))


def load_curves(args):
    if args.statistic == "significance":
        curves, _ = estimateLEE.load_significance_curves(args.era,
                                                         args.signal_source)
        return curves, None
    calib = estimateLEE.fit_bandpull_calibration(args.era, args.signal_source)
    curves = estimateLEE.load_bandpull_curves(args.era, args.signal_source,
                                              calib["slope"])
    return curves, calib


def base_name(kind, args, method, mhc):
    outdir = os.path.join(srspaths.module_dir(), "plots", "lee")
    os.makedirs(outdir, exist_ok=True)
    stat = "" if args.statistic == "significance" else "bandpull."
    return os.path.join(outdir, f"{kind}.{args.era}.{method}.{stat}"
                                f"{args.signal_source}.MHc{mhc}")


def plot_scan(args, method, mhc, columns):
    """Z(mA) for every channel of one study, with the threshold ladder."""
    xs_all = [ma for pts in columns.values() for ma, _ in pts]
    x_lo, x_hi = min(xs_all) - 2, max(xs_all) + 2

    pw = getattr(args, "private_work_an", False)
    if pw:
        from plotPaperLRModified import PRIVATE_WORK_TEXT
        CMS.SetExtraText("")
        CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
    else:
        CMS.SetExtraText("Preliminary")
    set_lumi_header(args.era)
    canv = CMS.cmsCanvas(f"lee_scan_{method}_{mhc}", x_lo, x_hi,
                         Z_RANGE[0], Z_RANGE[1], "m_{A} [GeV]",
                         "observed local significance Z", square=True,
                         iPos=11, extraSpace=0.01)

    lines = []
    for level in estimateLEE.THRESHOLDS:
        ln = ROOT.TLine(x_lo, level, x_hi, level)
        ln.SetLineStyle(ROOT.kDashed)
        ln.SetLineColor(ROOT.kGray + 1)
        ln.Draw("same")
        lines.append(ln)

    graphs, leg = {}, CMS.cmsLeg(0.58, 0.70, 0.90, 0.90, textSize=0.030)
    if pw:
        arm = "ParticleNet" if method == "ParticleNet" else "m(#mu#mu) only"
        leg.SetHeader(f"m_{{H^{{+}}}} = {mhc} GeV, {arm}")
    else:
        leg.SetHeader(f"m_{{H^{{#pm}}}} = {mhc} GeV, {method}")
    for channel in ("SR3Mu", "SR1E2Mu", "Combined"):
        pts = sorted(columns.get(channel, []))
        if not pts:
            continue
        g = ROOT.TGraph(len(pts), array("d", [p[0] for p in pts]),
                        array("d", [p[1] for p in pts]))
        color, _ = CHANNEL_STYLE[channel]
        g.SetLineColor(color)
        g.SetLineWidth(2)
        CMS.cmsObjectDraw(g, "L same")
        leg.AddEntry(g, CHANNEL_LABEL[channel], "l")
        graphs[channel] = g
    leg.Draw("same")

    base = base_name("scan", args, method, mhc)
    if pw:
        outdir = os.path.join(srspaths.module_dir(), "plots", "PW", "lee")
        os.makedirs(outdir, exist_ok=True)
        base = os.path.join(outdir, os.path.basename(base))
        canv.RedrawAxis()
        canv.SaveAs(f"{base}.pdf")
        return base
    canv.SaveAs(f"{base}.png")
    canv.SaveAs(f"{base}.pdf")
    return base


def plot_upcrossings(args, method, mhc, columns):
    """N_u(u) with the fitted N_0 exp(-u/2); u = Z^2 on the x axis."""
    pw = getattr(args, "private_work_an", False)
    if pw:
        from plotPaperLRModified import PRIVATE_WORK_TEXT
        CMS.SetExtraText("")
        CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
    else:
        CMS.SetExtraText("Preliminary")
    set_lumi_header(args.era)
    u_hi = max(estimateLEE.THRESHOLDS) ** 2 + 1.0
    canv = CMS.cmsCanvas(f"lee_nu_{method}_{mhc}", 0.0, u_hi,
                         NU_RANGE[0], NU_RANGE[1], "u = Z^{2}",
                         "upcrossings N_{u}", square=True, iPos=11,
                         extraSpace=0.01)
    canv.SetLogy(True)

    keep, leg = [], CMS.cmsLeg(0.55, 0.68, 0.90, 0.90, textSize=0.030)
    if pw:
        arm = "ParticleNet" if method == "ParticleNet" else "m(#mu#mu) only"
        leg.SetHeader(f"m_{{H^{{+}}}} = {mhc} GeV, {arm}")
    else:
        leg.SetHeader(f"m_{{H^{{#pm}}}} = {mhc} GeV, {method}")
    for channel in ("SR3Mu", "SR1E2Mu", "Combined"):
        pts = sorted(columns.get(channel, []))
        if not pts:
            continue
        row = estimateLEE.analyse_column(method, channel, mhc, pts)
        us, ns = [], []
        for z in estimateLEE.THRESHOLDS:
            n_u = row["upcrossings"][f"{z:g}"]
            if n_u > 0:
                us.append(z * z)
                ns.append(float(n_u))
        if not us:
            continue
        color, marker = CHANNEL_STYLE[channel]
        g = ROOT.TGraph(len(us), array("d", us), array("d", ns))
        g.SetMarkerColor(color)
        g.SetMarkerStyle(marker)
        g.SetMarkerSize(1.2)
        CMS.cmsObjectDraw(g, "P same")
        keep.append(g)
        if row["n0"]:
            fn = ROOT.TF1(f"n0_{channel}_{mhc}",
                          f"{row['n0']}*exp(-0.5*x)", 0.0, u_hi)
            fn.SetLineColor(color)
            fn.SetLineStyle(ROOT.kDashed)
            fn.SetLineWidth(2)
            fn.Draw("same")
            keep.append(fn)
            leg.AddEntry(g, f"{CHANNEL_LABEL[channel]}  "
                            f"N_{{0}} = {row['n0']:.0f}", "p")
        else:
            leg.AddEntry(g, CHANNEL_LABEL[channel], "p")
    leg.Draw("same")

    base = base_name("upcrossings", args, method, mhc)
    if pw:
        outdir = os.path.join(srspaths.module_dir(), "plots", "PW", "lee")
        os.makedirs(outdir, exist_ok=True)
        base = os.path.join(outdir, os.path.basename(base))
        canv.RedrawAxis()
        canv.SaveAs(f"{base}.pdf")
        return base
    canv.SaveAs(f"{base}.png")
    canv.SaveAs(f"{base}.pdf")
    return base


# --private-work (thesis): one panel per mHc, the combined-channel observed
# local significance against mA, on the arm split of the limit panels
# (plotPaperLimit.py --private-work): dimuon-mass-only (Baseline) for
# mHc < 100, and for mHc >= 100 the ParticleNet points inside the ParticleNet
# window with Baseline outside, the window edges marked by dashed lines.
PW_PNET_WINDOW = (82.5, 97.5)
PW_Z_RANGE = (-4.0, 6.0)
PW_OUTPUT_DIR = os.path.join("plots", "PW", "significance")


def plot_private_work_scan(args, mhc, baseline_pts, pnet_pts):
    """Signed local Z(mA) of the combined channel, "Private work (CMS data)"."""
    from plotPaperLRModified import PRIVATE_WORK_TEXT

    use_pnet = mhc >= 100 and bool(pnet_pts)
    base = sorted(baseline_pts)
    if use_pnet:
        lo, hi = PW_PNET_WINDOW
        segments = [[p for p in base if p[0] <= lo],
                    sorted(pnet_pts),
                    [p for p in base if p[0] >= hi]]
    else:
        segments = [base]
    segments = [seg for seg in segments if seg]
    xs_all = [ma for seg in segments for ma, _ in seg]
    x_lo, x_hi = min(xs_all), max(xs_all)

    CMS.SetExtraText("")
    CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
    set_lumi_header(args.era)
    canv = CMS.cmsCanvas(f"pw_sig_{mhc}", x_lo, x_hi,
                         PW_Z_RANGE[0], PW_Z_RANGE[1], "m_{A} [GeV]",
                         "Observed local significance", square=False,
                         iPos=11, extraSpace=0.01)

    keep = []
    for level in (-3, -2, -1, 0, 1, 2, 3):
        ln = ROOT.TLine(x_lo, level, x_hi, level)
        ln.SetLineColor(ROOT.kGray + 1)
        ln.SetLineStyle(1 if level == 0 else ROOT.kDashed)
        ln.SetLineWidth(1)
        ln.Draw("same")
        keep.append(ln)
    if use_pnet:
        for edge in PW_PNET_WINDOW:
            ln = ROOT.TLine(edge, PW_Z_RANGE[0], edge, 4.0)
            ln.SetLineColor(ROOT.kBlack)
            ln.SetLineStyle(ROOT.kDashed)
            ln.SetLineWidth(2)
            ln.Draw("same")
            keep.append(ln)

    for seg in segments:
        g = ROOT.TGraph(len(seg), array("d", [p[0] for p in seg]),
                        array("d", [p[1] for p in seg]))
        g.SetLineColor(ROOT.kBlack)
        g.SetLineWidth(2)
        CMS.cmsObjectDraw(g, "L same")
        keep.append(g)

    info = ROOT.TLatex()
    info.SetNDC(True)
    info.SetTextFont(42)
    info.SetTextSize(0.045)
    info.SetTextAlign(33)
    x_text = 1.0 - canv.GetRightMargin() - 0.03
    y_top = 1.0 - canv.GetTopMargin() - 0.04
    info.DrawLatex(x_text, y_top, CHANNEL_LABEL["Combined"])
    info.DrawLatex(x_text, y_top - 0.06, f"m_{{H^{{+}}}} = {mhc} GeV")
    keep.append(info)
    canv.RedrawAxis()

    os.makedirs(os.path.join(srspaths.module_dir(), PW_OUTPUT_DIR), exist_ok=True)
    out = os.path.join(srspaths.module_dir(), PW_OUTPUT_DIR,
                       f"significance.{args.era}.MHc{mhc}.pdf")
    canv.SaveAs(out)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-work", action="store_true", dest="private_work",
                        help="thesis panels only: combined-channel local Z(mA) "
                             "per mHc, 'Private work (CMS data)', -> "
                             f"{PW_OUTPUT_DIR}/ (needs --statistic significance)")
    parser.add_argument("--private-work-an", action="store_true", dest="private_work_an",
                        help="thesis: the AN scan panels (both channels and their "
                             "combination) labelled 'Private work (CMS data)' -> plots/PW/lee/")
    parser.add_argument("--mhc", type=int, action="append", default=None)
    parser.add_argument("--all", action="store_true", help="every study")
    parser.add_argument("--method", nargs="+", default=estimateLEE.METHODS,
                        choices=estimateLEE.METHODS)
    parser.add_argument("--statistic", default="significance",
                        choices=["significance", "bandpull"])
    parser.add_argument("--era", default="All")
    parser.add_argument("--signal-source", default="interp-signal",
                        choices=["interp-signal", "mc-signal"])
    parser.add_argument("--min-points", type=int, default=10)
    args = parser.parse_args()
    if not args.all and not args.mhc:
        raise ValueError("use --all or --mhc N")

    curves, calib = load_curves(args)
    if calib:
        print(f"Band-pull calibration: Z = {calib['slope']:.3f} x pull "
              f"(rms {calib['rms']:.3f}, n = {calib['n_points']})")

    if args.private_work:
        if args.statistic != "significance":
            raise ValueError("--private-work draws the significance scan only")
        base_cols = curves.get("Baseline", {}).get("Combined", {})
        pnet_cols = curves.get("ParticleNet", {}).get("Combined", {})
        for mhc in sorted(base_cols):
            if args.mhc and mhc not in args.mhc:
                continue
            out = plot_private_work_scan(args, mhc, base_cols[mhc],
                                         pnet_cols.get(mhc, []))
            print(f"MHc{mhc} -> {out}")
        return

    n_panels = 0
    for method in args.method:
        by_mhc = {}
        for channel, per_mhc in curves.get(method, {}).items():
            for mhc, pts in per_mhc.items():
                if args.mhc and mhc not in args.mhc:
                    continue
                if len(pts) < args.min_points:
                    continue
                by_mhc.setdefault(mhc, {})[channel] = pts
        if not by_mhc:
            print(f"{method}: nothing to plot")
            continue
        for mhc in sorted(by_mhc):
            base = plot_scan(args, method, mhc, by_mhc[mhc])
            if args.private_work_an:
                up = plot_upcrossings(args, method, mhc, by_mhc[mhc])
                n_panels += 2
                print(f"{method} MHc{mhc} -> {base}.pdf, {up}.pdf")
                continue
            plot_upcrossings(args, method, mhc, by_mhc[mhc])
            n_panels += 2
            print(f"{method} MHc{mhc}: {sum(len(v) for v in by_mhc[mhc].values())}"
                  f" scan points -> {base}.png")
    print(f"Wrote {n_panels} panels")


if __name__ == "__main__":
    main()
