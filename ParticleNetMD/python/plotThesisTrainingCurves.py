#!/usr/bin/env python3
"""Private-work (thesis) version of the GA best-model training curves.

Same three panels as visualizeMultiClass.plot_training_curves (cross-entropy
loss, distance-correlation term, multiclass accuracy against the epoch, for
the training and validation folds, with the selected epoch marked), read
from the cached history in GAOptim/<channel>/<masspoint>/fold-<k>/best_model/
model_info.json. Nothing is retrained; only the labels change:

  - "Private work (CMS simulation)" above the first panel and the mass point
    above the last one,
  - the middle panel's quantity is called dCor(s_sig, m_1) + dCor(s_sig, m_2),
    the term of the thesis loss (Eq. pnet_decorrelation_loss) before the
    lambda weight (WeightedLoss.disco_term),
  - "Training" / "Validation" / "Selected epoch (N)", no panel titles,
  - PDF output: plots/PW/training_curves/<masspoint>/training_curves.pdf.

  python3 plotThesisTrainingCurves.py --masspoints MHc100_MA95 MHc130_MA90 MHc160_MA85
"""
import argparse
import json
import os

import ROOT

ROOT.gROOT.SetBatch(True)

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIVATE_WORK_TEXT = "Private work (CMS simulation)"

PANELS = (
    ("ce_loss", "Cross-entropy loss"),
    ("disco_term", "dCor(s_{sig}, m_{1}) + dCor(s_{sig}, m_{2})"),
    ("acc", "Accuracy"),
)


def masspoint_label(masspoint):
    mhc, ma = masspoint.split("_")
    return (f"(m_{{H^{{+}}}}, m_{{A}}) = ({mhc.replace('MHc', '')}, "
            f"{ma.replace('MA', '')}) GeV")


def series(history, key):
    if key == "acc":
        return history["train_acc"], history["valid_acc"]
    return history[f"train_{key}"], history[f"valid_{key}"]


def styled_graph(xs, ys, color, marker):
    g = ROOT.TGraph(len(xs))
    for i, (x, y) in enumerate(zip(xs, ys)):
        g.SetPoint(i, x, y)
    g.SetLineColor(color)
    # The 2100 x 600 canvas is printed on a ~20 cm page, where width 2 reads
    # as a heavy stroke; 1 matches the look of the diagnostic PNG.
    g.SetLineWidth(1)
    g.SetMarkerColor(color)
    g.SetMarkerStyle(marker)
    g.SetMarkerSize(0.8)
    return g


def plot(info_path, masspoint, output):
    with open(info_path) as f:
        info = json.load(f)
    history = info["epoch_history"]
    epochs = history["epoch"]
    best_epoch = info.get("training_summary", {}).get("best_epoch", -1)

    # Plain ROOT style with Helvetica, as the diagnostic plot (cmsstyle's
    # global style thickens the lines and grid in the PDF).
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetOptTitle(0)
    ROOT.gStyle.SetTextFont(42)
    ROOT.gStyle.SetLabelFont(42, "XYZ")
    ROOT.gStyle.SetTitleFont(42, "XYZ")
    ROOT.gStyle.SetGridColor(ROOT.kGray)
    canvas = ROOT.TCanvas("c_training", "", 2100, 600)
    canvas.Divide(3, 1, 0.01, 0.01)
    keep = []

    for ipad, (key, ytitle) in enumerate(PANELS, start=1):
        pad = canvas.cd(ipad)
        pad.SetLeftMargin(0.15)
        pad.SetRightMargin(0.05)
        pad.SetTopMargin(0.09)
        pad.SetBottomMargin(0.13)
        pad.SetGrid()

        train, valid = series(history, key)
        lo, hi = min(min(train), min(valid)), max(max(train), max(valid))
        span = hi - lo if hi > lo else 0.1
        ymin = max(0.0, lo - 0.1 * span)
        ymax = hi + 0.1 * span
        if key == "acc":
            ymax = min(1.0, ymax)

        frame = pad.DrawFrame(min(epochs), ymin, max(epochs), ymax)
        frame.SetTitle("")
        frame.GetXaxis().SetTitle("Epoch")
        frame.GetYaxis().SetTitle(ytitle)
        frame.GetXaxis().SetTitleSize(0.05)
        frame.GetYaxis().SetTitleSize(0.045 if key == "disco_term" else 0.05)
        frame.GetXaxis().SetLabelSize(0.045)
        frame.GetYaxis().SetLabelSize(0.045)
        frame.GetXaxis().SetTitleOffset(1.1)
        frame.GetYaxis().SetTitleOffset(1.5)

        g_train = styled_graph(epochs, train, ROOT.kBlue, 20)
        g_valid = styled_graph(epochs, valid, ROOT.kRed, 21)
        g_train.Draw("LP SAME")
        g_valid.Draw("LP SAME")
        keep += [frame, g_train, g_valid]

        line = None
        if best_epoch >= 0:
            line = ROOT.TLine(best_epoch, ymin, best_epoch, ymax)
            line.SetLineColor(ROOT.kGreen + 2)
            line.SetLineWidth(2)
            line.SetLineStyle(2)
            line.Draw()
            keep.append(line)

        box = (0.45, 0.18, 0.93, 0.42) if key == "acc" else (0.45, 0.64, 0.93, 0.88)
        leg = ROOT.TLegend(*box)
        leg.SetBorderSize(0)
        # Transparent: an opaque box would hide the selected-epoch line.
        leg.SetFillStyle(0)
        leg.SetTextFont(42)
        leg.SetTextSize(0.045)
        leg.AddEntry(g_train, "Training", "LP")
        leg.AddEntry(g_valid, "Validation", "LP")
        if line is not None:
            leg.AddEntry(line, f"Selected epoch ({best_epoch})", "L")
        leg.Draw()
        keep.append(leg)

        lat = ROOT.TLatex()
        lat.SetNDC(True)
        lat.SetTextSize(0.05)
        if ipad == 1:
            lat.SetTextFont(52)
            lat.SetTextAlign(11)
            lat.DrawLatex(pad.GetLeftMargin(), 1 - 0.8 * pad.GetTopMargin(),
                          PRIVATE_WORK_TEXT)
        if ipad == len(PANELS):
            lat.SetTextFont(42)
            lat.SetTextAlign(31)
            lat.DrawLatex(1 - pad.GetRightMargin(), 1 - 0.8 * pad.GetTopMargin(),
                          masspoint_label(masspoint))
        keep.append(lat)
        pad.RedrawAxis()
        pad.Update()

    os.makedirs(os.path.dirname(output), exist_ok=True)
    # A landscape canvas otherwise comes out as a rotated (/Rotate 90) page
    # (same fix as MeasFakeRateV4/python/plotPaperFakeRate.py).
    canvas.Print(output, "pdf Portrait")
    canvas.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masspoints", nargs="+",
                        default=["MHc100_MA95", "MHc130_MA90", "MHc160_MA85"])
    parser.add_argument("--channel", default="Combined")
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--base-dir", default="GAOptim")
    args = parser.parse_args()

    for mp in args.masspoints:
        info_path = os.path.join(MODULE_DIR, args.base_dir, args.channel, mp,
                                 f"fold-{args.fold}", "best_model",
                                 "model_info.json")
        output = os.path.join(MODULE_DIR, "plots", "PW", "training_curves", mp,
                              "training_curves.pdf")
        plot(info_path, mp, output)
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
