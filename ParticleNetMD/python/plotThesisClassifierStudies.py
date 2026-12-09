#!/usr/bin/env python3
"""
Thesis appendix figures for the classifier studies, labelled "Private work (CMS simulation)".

1. Model comparison (ModelComparison/): ROC curves of the five classifiers (BDT, DNN, DNN with
   DisCo, ParticleNet, ParticleNet with DisCo) against each background class, and the ratio of the
   background dimuon-mass shape after LR_modified > 0.7 to the shape without a requirement.
2. Parametric ParticleNet (ParametricPN/): ROC curves of the per-mass-point ParticleNetMD models and
   of the parametric model, read from the predictions written by
   compareParametricPN.py --save-predictions.

No inference is run. Output: plots/PW/Appendix/*.pdf
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
import cmsstyle as CMS  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from ROCCurveCalculator import PALETTE, ROCCurveCalculator  # noqa: E402

BASE = SCRIPT_DIR.parent
OUT = BASE / "plots" / "PW" / "Appendix"

MODELS = ["BDT", "DNN", "DNN_MD", "ParticleNet", "ParticleNet_MD"]
MODEL_LABEL = {"BDT": "BDT", "DNN": "DNN", "DNN_MD": "DNN + dCor",
               "ParticleNet": "ParticleNet", "ParticleNet_MD": "ParticleNet + dCor"}
MODEL_PREFIX = {"BDT": "bdt", "DNN": "dnn", "DNN_MD": "dnn", "ParticleNet": "pn", "ParticleNet_MD": "pn"}
# One colour per architecture; the decorrelated variant is drawn dashed.
MODEL_COLOR = {"BDT": ROOT.TColor.GetColor("#3f90da"),
               "DNN": ROOT.TColor.GetColor("#e76300"), "DNN_MD": ROOT.TColor.GetColor("#e76300"),
               "ParticleNet": ROOT.TColor.GetColor("#832db6"), "ParticleNet_MD": ROOT.TColor.GetColor("#832db6")}
MODEL_STYLE = {"BDT": 1, "DNN": 1, "DNN_MD": 2, "ParticleNet": 1, "ParticleNet_MD": 2}
BKG_LATEX = {1: "nonprompt", 2: "diboson", 3: "t#bar{t}X"}
SIGNALS = ["MHc100_MA95", "MHc130_MA90", "MHc160_MA85"]


def mass_point_label(signal: str) -> str:
    hc, a = signal.replace("MHc", "").split("_MA")
    return f"(m_{{H^{{+}}}}, m_{{A}}) = ({hc}, {a}) GeV"


def style() -> None:
    CMS.setCMSStyle()
    CMS.SetExtraText("")
    CMS.SetCmsText("Private work (CMS simulation)", font=52, size=0.75 * 0.76)
    CMS.SetLumi(None, run="")
    CMS.SetEnergy(0, unit="13/13.6 TeV")


def binary_lr(scores: np.ndarray, bkg: int) -> np.ndarray:
    return scores[:, 0] / (scores[:, 0] + scores[:, bkg] + 1e-10)


def roc_graph(y: np.ndarray, scores: np.ndarray, weight: np.ndarray, bkg: int):
    mask = (y == 0) | (y == bkg)
    fpr, tpr, auc = ROCCurveCalculator().calculate_roc_curve(
        (y[mask] == 0).astype(int), binary_lr(scores[mask], bkg), weight[mask])
    keep = np.isfinite(fpr) & np.isfinite(tpr) & (fpr > 0)
    fpr, tpr = fpr[keep], tpr[keep]
    if len(tpr) > 300:  # resample uniformly in signal efficiency for clean dashes
        order = np.argsort(tpr)
        grid = np.linspace(tpr.min(), tpr.max(), 300)
        fpr, tpr = np.interp(grid, tpr[order], fpr[order]), grid
    g = ROOT.TGraph(len(tpr), tpr.astype("d"), fpr.astype("d"))
    return g, float(auc)


def load_model_comparison(signal: str):
    preds = {}
    for m in MODELS:
        path = BASE / "ModelComparison" / m / "Combined" / signal / "fold-4" / "predictions_test.npz"
        d = np.load(path, allow_pickle=True)
        p = MODEL_PREFIX[m]
        preds[m] = {"y": d["y"], "weight": d["weight"], "mass1": d["mass1"], "mass2": d["mass2"],
                    "scores": d[f"{p}_scores"], "lr": d[f"{p}_lr"]}
    return preds


def roc_canvas(name: str):
    canv = CMS.cmsCanvas(name, 0, 1, 1e-3, 1, "Signal efficiency", "Background efficiency",
                         square=True, iPos=11, extraSpace=0.01)
    canv.SetLogy()
    return canv


def plot_model_rocs(signal: str, preds) -> None:
    for bkg in (1, 2, 3):
        canv = roc_canvas(f"roc_{signal}_{bkg}")
        leg = CMS.cmsLeg(0.19, 0.585, 0.50, 0.745, textSize=0.030)
        keep = []
        for m in MODELS:
            p = preds[m]
            g, auc = roc_graph(p["y"], p["scores"], p["weight"], bkg)
            g.SetLineColor(MODEL_COLOR[m]); g.SetLineWidth(3); g.SetLineStyle(MODEL_STYLE[m])
            g.Draw("L SAME")
            leg.AddEntry(g, f"{MODEL_LABEL[m]} ({auc:.3f})", "L")
            keep.append(g)
        latex = ROOT.TLatex()
        latex.SetNDC()
        latex.SetTextFont(42)
        latex.SetTextSize(0.040)
        latex.DrawLatex(0.19, 0.83, mass_point_label(signal))
        latex.DrawLatex(0.19, 0.775, f"Signal vs {BKG_LATEX[bkg]} (AUC)")
        leg.Draw()
        canv.RedrawAxis()
        CMS.SaveCanvas(canv, str(OUT / f"roc_models_{signal}_bkg{bkg}.pdf"), close=True)


def shape_ratio(p, mass_name: str, name: str):
    mass = p[mass_name]
    sel = (p["y"] != 0) & (mass > 60) & (mass < 120)
    h_all = ROOT.TH1D(f"{name}_all", "", 6, 60, 120)
    h_hi = ROOT.TH1D(f"{name}_hi", "", 6, 60, 120)
    for h in (h_all, h_hi):
        h.Sumw2()
        h.SetDirectory(0)
    hi = sel & (p["lr"] > 0.7)
    h_all.FillN(int(sel.sum()), mass[sel].astype("d"), p["weight"][sel].astype("d"))
    h_hi.FillN(int(hi.sum()), mass[hi].astype("d"), p["weight"][hi].astype("d"))
    h_all.Scale(1.0 / h_all.Integral())
    h_hi.Scale(1.0 / h_hi.Integral())
    h_hi.Divide(h_all)
    return h_hi


def plot_sculpting(signal: str, preds) -> None:
    for mass_name, xtitle in (("mass1", "m_{1} [GeV]"), ("mass2", "m_{2} [GeV]")):
        canv = CMS.cmsCanvas(f"sc_{signal}_{mass_name}", 60, 120, 0.6, 1.8, xtitle,
                             "Shape ratio, LR_{modified} > 0.7 / all", square=True, iPos=11, extraSpace=0.01)
        leg = CMS.cmsLeg(0.19, 0.55, 0.62, 0.77, textSize=0.036)
        keep = []
        max_err = 0.0
        for m in MODELS:
            h = shape_ratio(preds[m], mass_name, f"{signal}_{mass_name}_{m}")
            core = [h.GetBinError(i) for i in range(1, h.GetNbinsX() + 1) if h.GetBinContent(i) > 0]
            max_err = max(max_err, float(np.median(core)))
            CMS.cmsObjectDraw(h, "HIST", LineColor=MODEL_COLOR[m], LineWidth=3, LineStyle=MODEL_STYLE[m],
                              FillStyle=0)
            leg.AddEntry(h, MODEL_LABEL[m], "L")
            keep.append(h)
        line = ROOT.TLine(60, 1, 120, 1)
        line.SetLineStyle(3)
        line.SetLineColor(ROOT.kGray + 2)
        line.Draw()
        latex = ROOT.TLatex()
        latex.SetNDC()
        latex.SetTextFont(42)
        latex.SetTextSize(0.040)
        latex.DrawLatex(0.19, 0.83, mass_point_label(signal))
        leg.Draw()
        canv.RedrawAxis()
        CMS.SaveCanvas(canv, str(OUT / f"sculpting_models_{signal}_{mass_name}.pdf"), close=True)
        print(f"{signal} {mass_name}: median per-bin stat. uncertainty of the ratio (largest model) {max_err:.3f}")


def plot_class_sculpting(signal: str, preds, cls: int = 3, mass_name: str = "mass1", nbins: int = 12,
                         models=("BDT", "ParticleNet_MD")) -> None:
    """Ratio of the class-`cls` dimuon-mass shape after LR_modified > 0.7 to the shape without it."""
    canv = CMS.cmsCanvas(f"csc_{signal}_{cls}_{mass_name}", 60, 120, 0.0, 4.0, "m_{1} [GeV]" if mass_name == "mass1" else "m_{2} [GeV]",
                         "Shape ratio, LR_{modified} > 0.7 / all", square=True, iPos=11, extraSpace=0.01)
    leg = CMS.cmsLeg(0.19, 0.65, 0.50, 0.745, textSize=0.034)
    keep = []
    for m in models:
        p = preds[m]
        mass = p[mass_name]
        sel = (p["y"] == cls) & (mass > 60) & (mass < 120)
        hi = sel & (p["lr"] > 0.7)
        h_all = ROOT.TH1D(f"c{signal}{m}{cls}a", "", nbins, 60, 120)
        h_hi = ROOT.TH1D(f"c{signal}{m}{cls}h", "", nbins, 60, 120)
        for h in (h_all, h_hi):
            h.Sumw2(); h.SetDirectory(0)
        h_all.FillN(int(sel.sum()), mass[sel].astype("d"), p["weight"][sel].astype("d"))
        h_hi.FillN(int(hi.sum()), mass[hi].astype("d"), p["weight"][hi].astype("d"))
        h_all.Scale(1.0 / h_all.Integral()); h_hi.Scale(1.0 / h_hi.Integral())
        h_hi.Divide(h_all)
        errs = [h_hi.GetBinError(i) for i in range(1, nbins + 1)]
        print(f"{signal} class{cls} {m}: high-LR fraction {p['weight'][hi].sum()/p['weight'][sel].sum():.3f}, median bin error {np.median(errs):.3f}")
        h_hi.SetLineColor(MODEL_COLOR[m]); h_hi.SetMarkerColor(MODEL_COLOR[m]); h_hi.SetLineWidth(2)
        h_hi.SetMarkerStyle(20 if m == "BDT" else 21); h_hi.SetMarkerSize(1.2)
        if m != "BDT":  # shift the second set of markers by a quarter bin so the error bars do not overlap
            h_hi.GetXaxis().SetLimits(60 + 1.25, 120 + 1.25)
        h_hi.Draw("E1 X0 SAME")
        leg.AddEntry(h_hi, MODEL_LABEL[m], "PE")
        keep.append(h_hi)
    line = ROOT.TLine(60, 1, 120, 1); line.SetLineStyle(3); line.SetLineColor(ROOT.kGray + 2); line.Draw()
    latex = ROOT.TLatex(); latex.SetNDC(); latex.SetTextFont(42); latex.SetTextSize(0.040)
    latex.DrawLatex(0.19, 0.83, mass_point_label(signal))
    latex.DrawLatex(0.19, 0.775, f"{BKG_LATEX[cls]} class")
    leg.Draw(); canv.RedrawAxis()
    CMS.SaveCanvas(canv, str(OUT / f"sculpting_class{cls}_{signal}_{mass_name}.pdf"), close=True)


def plot_parametric(mhc: int) -> None:
    comp = BASE / "ParametricPN" / "Combined" / f"MHc{mhc}_MA85_MA90_MA95" / "fold-4" / "comparison"
    for ma in (85, 90, 95):
        canv = roc_canvas(f"param_{mhc}_{ma}")
        leg_bkg = CMS.cmsLeg(0.19, 0.58, 0.50, 0.74, textSize=0.036)
        leg_sty = CMS.cmsLeg(0.58, 0.17, 0.92, 0.27, textSize=0.036)
        keep = []
        for key, lstyle in (("baseline", 1), ("parametric", 2)):
            d = np.load(comp / f"MA{ma}" / f"predictions_{key}.npz")
            for bkg in (1, 2, 3):
                g, auc = roc_graph(d["y"], d["scores"], d["weight"], bkg)
                g.SetLineColor(PALETTE[bkg]); g.SetLineWidth(3); g.SetLineStyle(lstyle)
                g.Draw("L SAME")
                keep.append(g)
                print(f"MHc{mhc} MA{ma} {key} bkg{bkg} AUC {auc:.4f}")
                if key == "baseline":
                    leg_bkg.AddEntry(g, f"Signal vs {BKG_LATEX[bkg]}", "L")
        for text, lstyle in (("Per mass point", 1), ("Parametric", 2)):
            g = ROOT.TGraph(1)
            g.SetLineStyle(lstyle)
            g.SetLineWidth(3)
            g.SetLineColor(ROOT.kBlack)
            keep.append(g)
            leg_sty.AddEntry(g, text, "L")
        latex = ROOT.TLatex()
        latex.SetNDC()
        latex.SetTextFont(42)
        latex.SetTextSize(0.040)
        latex.DrawLatex(0.19, 0.83, mass_point_label(f"MHc{mhc}_MA{ma}"))
        leg_bkg.Draw()
        leg_sty.Draw()
        canv.RedrawAxis()
        CMS.SaveCanvas(canv, str(OUT / f"roc_parametric_MHc{mhc}_MA{ma}.pdf"), close=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-parametric", action="store_true")
    parser.add_argument("--parametric-mhc", type=int, nargs="+", default=[130])
    parser.add_argument("--sculpting", action="store_true", help="also draw the (statistically limited) shape-ratio plots")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    if not args.skip_models:
        for signal in SIGNALS:
            preds = load_model_comparison(signal)
            plot_model_rocs(signal, preds)
            plot_class_sculpting(signal, preds, cls=3)
            if args.sculpting:
                plot_sculpting(signal, preds)
    if not args.skip_parametric:
        for mhc in args.parametric_mhc:
            plot_parametric(mhc)


if __name__ == "__main__":
    main()
