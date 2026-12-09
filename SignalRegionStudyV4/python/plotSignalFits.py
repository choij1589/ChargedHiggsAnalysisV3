#!/usr/bin/env python3
"""Redraw the per-masspoint DCB(+cheb2) signal-fit plots without refitting.

fitInterpShapes.py fits and draws in one go. This script only draws: the
model is rebuilt from the stored frozen-pass parameters in
fits/MHc{X}/dcb_fits.json (exactly as fitInterpShapes.make_fit_plot does),
and the simulated histogram is refilled from the same signal trees
(samples/{era}/{channel}/{masspoint}.root, 'Central'). No fit is run and no
number changes.

--private-work gives the thesis version: "Private work (CMS simulation)",
x axis m(mu+mu-), thesis channel and mass-point labels, PDF output under
plots/PW/signal_model/fits/. Without it the output is the diagnostic PNG of
fitInterpShapes.py, written under the same plots/PW tree with a _diag tag so
the chain's own plots are never overwritten.

  python3 plotSignalFits.py --private-work \\
      --points SR1E2Mu_Run2:MHc130_MA90,SR3Mu_highM_Run2:MHc130_MA90
"""
import argparse
import json
import os
from collections import OrderedDict

import ROOT

import interpolation_config
import srspaths
from dcb_fit_utils import (PARAM_TEX, bkg_components, build_model,
                           canvas_config, make_mc_hist, model_label)
from plotter import FitCanvasWithRatio, LumiInfo  # noqa: E402  (Common/Tools)
import cmsstyle as CMS

ROOT.gROOT.SetBatch(True)

PRIVATE_WORK_TEXT = "Private work (CMS simulation)"
PW_CHANNEL_LABELS = {
    "SR1E2Mu": "e#mu#mu",
    "SR3Mu_lowM": "#mu#mu#mu, lower-mass pair",
    "SR3Mu_highM": "#mu#mu#mu, higher-mass pair",
}
PW_MODEL_LABELS = {"DCB": "DCB", "DCB+cheb": "DCB + Chebyshev"}
PW_COMPONENT_LABELS = {"DCB (signal)": "DCB (resonant)",
                       "cheb (combinatoric)": "Chebyshev (pedestal)"}


def masspoint_label(masspoint):
    mhc, ma = masspoint.split("_")
    return (f"(m_{{H^{{+}}}}, m_{{A}}) = ({mhc.replace('MHc', '')}, "
            f"{ma.replace('MA', '').replace('p', '.')}) GeV")


def draw_params(params, sigma_eff, x=0.2, y=0.60, size=0.026):
    """Fitted parameters as in dcb_fit_utils.draw_dcb_params; a parameter
    fixed in the fit (zero error) is printed without the +- 0.000."""
    lat = ROOT.TLatex()
    lat.SetNDC(True)
    lat.SetTextFont(42)
    lat.SetTextSize(size)
    lat.SetTextAlign(11)
    for name, tex in PARAM_TEX:
        if name not in params:
            continue
        v = params[name]["value"]
        e = params[name]["error"]
        text = (f"{tex} = {v:.3f} #pm {e:.3f}" if e > 0
                else f"{tex} = {v:.3f} (fixed)")
        lat.DrawLatex(x, y, text)
        y -= size + 0.006
    if sigma_eff is not None:
        lat.DrawLatex(x, y, f"#sigma_{{eff}} = {sigma_eff:.3f} GeV")


def draw_fit(chain, fit, period, channel, masspoint, outpath, private_work):
    fit_lo, fit_hi = fit["fit_lo"], fit["fit_hi"]
    p = {k: v["value"] for k, v in fit["params"].items()}

    hist_name = f"h_fit_{period}_{channel}_{masspoint}".replace("-", "_")
    hist = make_mc_hist(chain, hist_name, fit_lo, fit_hi)
    mass_plot = ROOT.RooRealVar("mass_plot", "mass", fit_lo, fit_hi)
    roo_data = ROOT.RooDataHist("data_plot", "", ROOT.RooArgList(mass_plot),
                                hist)
    pdf, _keep = build_model("plot", mass_plot, p)
    npar = sum(1 for pv in fit["params"].values() if pv["error"] > 0)
    label = model_label(fit)
    components = bkg_components(fit, label, "plot")

    if not private_work:
        fit_models = OrderedDict([(label, (pdf, npar, ROOT.kSolid))])
        config = canvas_config(period, channel, masspoint, components)
    else:
        pw_label = PW_MODEL_LABELS.get(label, label)
        fit_models = OrderedDict([(pw_label, (pdf, npar, ROOT.kSolid))])
        for comp in components:
            comp["model"] = pw_label
            comp["label"] = PW_COMPONENT_LABELS.get(comp["label"], comp["label"])
        CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
        config = canvas_config(
            period, PW_CHANNEL_LABELS.get(channel, channel),
            masspoint_label(masspoint), components,
            xTitle="m(#mu^{+}#mu^{-}) [GeV]", rTitle="Fit / sim.",
            extraText="", mcLabel="Simulation", chi2Label="dof",
            iPos=11,
            run_label=f"Run {period[-1]}, {LumiInfo[period]:g} fb^{{#minus1}}",
            channelPosX=0.2, channelPosY=0.80, channelFont=42,
            channelSize=0.036,
            masspointPosX=0.2, masspointPosY=0.75, masspointFont=42,
            masspointSize=0.036,
            # One row per entry, right of the peak as in the diagnostic plot.
            legend=[0.60, 0.80 - 0.045 * (2 + len(components)), 0.93, 0.80],
            legendTextSize=0.028)
        # The private-work label sits inside the frame: leave room above the peak.
        config["frameYScale"] = 1.45

    canvas = FitCanvasWithRatio(roo_data, mass_plot, hist, fit_models, config)
    canvas.drawPadUp()
    canvas.drawPadDown()
    canvas.drawMasspoint()
    canvas.canv.cd(1)
    if private_work:
        draw_params(fit["params"], fit["sigma_eff"], y=0.69)
    else:
        from dcb_fit_utils import draw_dcb_params
        draw_dcb_params(fit["params"], sigma_eff=fit["sigma_eff"])
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    canvas.canv.SaveAs(outpath)
    canvas.canv.Close()
    if private_work:
        CMS.SetCmsText("CMS", font=61, size=0.75)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", required=True,
                        help="comma-separated {category}:{masspoint}, e.g. "
                             "SR1E2Mu_Run2:MHc130_MA90")
    parser.add_argument("--private-work", dest="private_work",
                        action="store_true",
                        help="thesis label and notation, PDF output")
    args = parser.parse_args()

    cats = {interpolation_config.category_key(ch, period): (ch, period, eras)
            for ch, period, eras in interpolation_config.categories()}
    outdir = os.path.join(srspaths.module_dir(), "plots", "PW",
                          "signal_model", "fits")
    for item in args.points.split(","):
        cat_key, masspoint = item.strip().split(":")
        channel, period, suberas = cats[cat_key]
        mhc = int(masspoint.split("_")[0].replace("MHc", ""))
        with open(os.path.join(srspaths.interpolation_fits_dir(mhc),
                               "dcb_fits.json")) as f:
            fit = json.load(f)["results"][cat_key][masspoint]
        chain, missing = interpolation_config.build_signal_chain(
            suberas, channel, masspoint, ROOT)
        if chain is None:
            raise FileNotFoundError(
                f"signal sample missing: {missing} (the preprocessed signal "
                "trees are needed to refill the simulated histogram)")
        tag = "" if args.private_work else "_diag"
        ext = "pdf" if args.private_work else "png"
        outpath = os.path.join(
            outdir, f"signal_fit.{channel}_{period}.{masspoint}{tag}.{ext}")
        draw_fit(chain, fit, period, channel, masspoint, outpath,
                 args.private_work)
        print(f"Wrote {outpath}")


if __name__ == "__main__":
    main()
