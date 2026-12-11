#!/usr/bin/env python3
"""Private-work (thesis) version of the GA best-model training curves.

Two cmsstyle plots per mass point, against the epoch, with the selected epoch
marked. Validation curves are solid, training curves dashed.

  - loss terms: the cross-entropy loss and the distance-correlation term
    dCor(s_sig, m_1) + dCor(s_sig, m_2) of the thesis loss
    (Eq. pnet_decorrelation_loss) before the lambda weight
    (WeightedLoss.disco_term), one colour each,
  - accuracy: the multiclass accuracy.

The history is read from the cached
GAOptim/<channel>/<masspoint>/fold-<k>/best_model/model_info.json; nothing is
retrained. "Private work (CMS simulation)" (cmsstyle, iPos=11), the mass point
below it. PDF output:
plots/PW/training_curves/<masspoint>/training_curves_{loss,acc}.pdf.

  python3 plotThesisTrainingCurves.py --masspoints MHc100_MA95 MHc130_MA90 MHc160_MA85
"""
import argparse
import json
import os

import ROOT
import cmsstyle as CMS

ROOT.gROOT.SetBatch(True)

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIVATE_WORK_TEXT = "Private work (CMS simulation)"

# Same palette as plotThesisClassifierStudies.py.
CE_COLOR = ROOT.TColor.GetColor("#3f90da")
DCOR_COLOR = ROOT.TColor.GetColor("#e76300")
ACC_COLOR = ROOT.TColor.GetColor("#832db6")
EPOCH_COLOR = ROOT.kGray + 2
VALID_STYLE, TRAIN_STYLE = 1, 2

# (output key, y title, [(history key, legend label or None, colour)])
PLOTS = (
    ("loss", "Loss term", [("ce_loss", "Cross-entropy", CE_COLOR),
                           ("disco_term", "Distance correlation", DCOR_COLOR)]),
    ("acc", "Accuracy", [("acc", None, ACC_COLOR)]),
)

# The curves fill the lower part of the frame; the label block (private-work
# line, mass point, legends) sits in the upper part. The frame top is set so
# the highest point lands at DATA_TOP of the frame height.
DATA_TOP = 0.52
# Info block (mass point and legend) at the positions and sizes of the PAS
# ROC plots (plotPaperROCs.py MASS_LABEL_*, PLOT_LEGEND_* before the CWR
# enlargement: text 0.034, width 0.44), which share the thesis figure.
MASS_LABEL_POS = (0.20, 0.762)
MASS_LABEL_TEXT_SIZE = 0.040
LEG_LEFT = 0.19
LEG_TOP = 0.715
LEG_TEXT_SIZE = 0.034
LEG_ROW = 1.45 * LEG_TEXT_SIZE
LEG_SYMBOL_WIDTH = 0.16 * 0.44  # PLOT_LEGEND_MARGIN x PLOT_LEGEND_WIDTH


def make_legend(x1, x2, n_rows):
    leg = CMS.cmsLeg(x1, LEG_TOP - LEG_ROW * n_rows, x2, LEG_TOP, textSize=LEG_TEXT_SIZE)
    leg.SetMargin(LEG_SYMBOL_WIDTH / (x2 - x1))
    return leg


def style():
    CMS.setCMSStyle()
    CMS.SetExtraText("")
    CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
    CMS.SetLumi(None, run="")
    CMS.SetEnergy(0, unit="13/13.6 TeV")


def masspoint_label(masspoint):
    mhc, ma = masspoint.split("_")
    return (f"(m_{{H^{{+}}}}, m_{{A}}) = ({mhc.replace('MHc', '')}, "
            f"{ma.replace('MA', '')}) GeV")


def graph(xs, ys, color, line_style):
    g = ROOT.TGraph(len(xs))
    for i, (x, y) in enumerate(zip(xs, ys)):
        g.SetPoint(i, x, y)
    g.SetLineColor(color)
    g.SetLineWidth(3)
    g.SetLineStyle(line_style)
    return g


def legend_line(color, line_style, width=3):
    """Line-only proxy for a legend entry."""
    line = ROOT.TLine()
    line.SetLineColor(color)
    line.SetLineStyle(line_style)
    line.SetLineWidth(width)
    return line


def plot_one(history, best_epoch, masspoint, ytitle, series, output):
    epochs = history["epoch"]
    values = [v for key, _, _ in series
              for v in history[f"train_{key}"] + history[f"valid_{key}"]]
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else 0.1
    ymin = lo - 0.1 * span
    ymax = ymin + (hi - ymin) / DATA_TOP
    xmax = max(epochs) + 1

    canv = CMS.cmsCanvas(f"c_{masspoint}_{output}", 0, xmax, ymin, ymax, "Epoch", ytitle,
                         square=True, iPos=11, extraSpace=0.0)  # as plotPaperROCs.py
    keep = []
    for key, _, color in series:
        for prefix, line_style in (("train", TRAIN_STYLE), ("valid", VALID_STYLE)):
            g = graph(epochs, history[f"{prefix}_{key}"], color, line_style)
            g.Draw("L SAME")
            keep.append(g)

    epoch_line = None
    if best_epoch >= 0:
        epoch_line = ROOT.TLine(best_epoch, ymin, best_epoch, ymax)
        epoch_line.SetLineColor(EPOCH_COLOR)
        epoch_line.SetLineWidth(2)
        epoch_line.SetLineStyle(3)
        epoch_line.Draw()
        keep.append(epoch_line)

    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextFont(42)
    latex.SetTextSize(MASS_LABEL_TEXT_SIZE)
    latex.SetTextAlign(12)
    latex.DrawLatex(*MASS_LABEL_POS, masspoint_label(masspoint))

    # Line style (validation / training) in black when the colour carries the
    # quantity; in the quantity's colour when there is only one quantity.
    style_color = ROOT.kBlack if len(series) > 1 else series[0][2]
    style_entries = [(legend_line(style_color, VALID_STYLE), "Validation"),
                     (legend_line(style_color, TRAIN_STYLE), "Training")]
    epoch_entry = ([(epoch_line, f"Selected epoch ({best_epoch})")]
                   if epoch_line is not None else [])

    if len(series) > 1:
        # Left column: the quantities (colour) and the selected epoch; right
        # column: the line styles. The long "Selected epoch (N)" label stays
        # in the left column so the right one clears the frame.
        leg_q = make_legend(LEG_LEFT, LEG_LEFT + 0.40, len(series) + len(epoch_entry))
        for key, label, color in series:
            proxy = legend_line(color, VALID_STYLE)
            keep.append(proxy)
            leg_q.AddEntry(proxy, label, "L")
        for obj, label in epoch_entry:
            leg_q.AddEntry(obj, label, "L")
        leg_q.Draw()
        leg_s = make_legend(LEG_LEFT + 0.44, LEG_LEFT + 0.68, len(style_entries))
    else:
        style_entries += epoch_entry
        leg_s = make_legend(LEG_LEFT, LEG_LEFT + 0.44, len(style_entries))
    for obj, label in style_entries:
        keep.append(obj)
        leg_s.AddEntry(obj, label, "L")
    leg_s.Draw()

    canv.RedrawAxis()
    os.makedirs(os.path.dirname(output), exist_ok=True)
    CMS.SaveCanvas(canv, output, close=True)


def plot(info_path, masspoint, outdir):
    with open(info_path) as f:
        info = json.load(f)
    history = info["epoch_history"]
    best_epoch = info.get("training_summary", {}).get("best_epoch", -1)
    outputs = []
    for name, ytitle, series in PLOTS:
        output = os.path.join(outdir, f"training_curves_{name}.pdf")
        plot_one(history, best_epoch, masspoint, ytitle, series, output)
        outputs.append(output)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masspoints", nargs="+",
                        default=["MHc100_MA95", "MHc130_MA90", "MHc160_MA85"])
    parser.add_argument("--channel", default="Combined")
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--base-dir", default="GAOptim")
    args = parser.parse_args()

    style()
    for mp in args.masspoints:
        info_path = os.path.join(MODULE_DIR, args.base_dir, args.channel, mp,
                                 f"fold-{args.fold}", "best_model",
                                 "model_info.json")
        outdir = os.path.join(MODULE_DIR, "plots", "PW", "training_curves", mp)
        for output in plot(info_path, mp, outdir):
            print(f"Wrote {output}")


if __name__ == "__main__":
    main()
