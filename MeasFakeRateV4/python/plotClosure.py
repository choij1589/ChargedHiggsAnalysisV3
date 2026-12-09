#!/usr/bin/env python
import os
import math
import logging
import argparse
import ROOT
import json
import numpy as np
from plotter import ComparisonCanvas, get_era_list, get_CoM_energy

def rebin_for_chi2_validity(h_obs, h_exp):
    """
    Merge bins failing ROOT's Chi2Test "WW" validity criteria.

    Chi2Test("WW") requires effective entries n_eff = content² / Σw² ≥ 10 in
    each bin for both histograms. A failing bin is merged into its adjacent
    neighbor with the lower expected yield. Overflow is folded in as the last
    group. Iterates until all bins pass or only one bin remains.

    Output histograms use uniform integer binning [0, n_groups] — physical
    x-edges are discarded because the result is consumed only by Chi2Test,
    not plotted.

    Args:
        h_obs: Observed histogram (MC, weighted — SR)
        h_exp: Expected histogram (MC, weighted — SB)

    Returns:
        Tuple of (h_obs_merged, h_exp_merged)
    """
    nbins = h_obs.GetNbinsX()

    def group_stats(group):
        obs_c    = sum(h_obs.GetBinContent(i) for i in group)
        obs_err2 = sum(h_obs.GetBinError(i)**2 for i in group)
        exp_c    = sum(h_exp.GetBinContent(i) for i in group)
        exp_err2 = sum(h_exp.GetBinError(i)**2 for i in group)
        # Treat non-finite values as 0 effective entries so they get merged away
        if not (math.isfinite(obs_c) and math.isfinite(obs_err2)
                and math.isfinite(exp_c) and math.isfinite(exp_err2)):
            return 0.0, exp_c if math.isfinite(exp_c) else 0.0, 0.0
        obs_neff = obs_c**2 / obs_err2 if obs_err2 > 0 else 0.0
        exp_neff = exp_c**2 / exp_err2 if exp_err2 > 0 else 0.0
        return obs_neff, exp_c, exp_neff

    def fails(group):
        obs_neff, _, exp_neff = group_stats(group)
        return obs_neff < 10 or exp_neff < 10

    # Include overflow (nbins+1) so it can be absorbed if sparse.
    groups = [[i] for i in range(1, nbins + 2)]

    while len(groups) > 1:
        made_change = False
        for idx in range(len(groups)):
            if not fails(groups[idx]):
                continue

            left  = idx - 1 if idx > 0             else None
            right = idx + 1 if idx < len(groups)-1 else None

            if left is None and right is None:
                break
            elif left is None:
                target = right
            elif right is None:
                target = left
            else:
                _, left_exp,  _ = group_stats(groups[left])
                _, right_exp, _ = group_stats(groups[right])
                target = left if left_exp <= right_exp else right

            lo, hi = min(idx, target), max(idx, target)
            groups = groups[:lo] + [sorted(groups[lo] + groups[hi])] + groups[lo+2:]
            made_change = True
            break  # restart after structural change

        if not made_change:
            break

    new_nbins = len(groups)
    logging.debug(f"Chi2 bin merging: {nbins} → {new_nbins} bins")

    if new_nbins == nbins + 1:
        # No merging needed — return clones with consistent names
        h_obs_out = h_obs.Clone(h_obs.GetName() + "_chi2")
        h_exp_out = h_exp.Clone(h_exp.GetName() + "_chi2")
        h_obs_out.SetDirectory(0)
        h_exp_out.SetDirectory(0)
        return h_obs_out, h_exp_out

    h_obs_out = ROOT.TH1D(h_obs.GetName() + "_chi2", "", new_nbins, 0, new_nbins)
    h_exp_out = ROOT.TH1D(h_exp.GetName() + "_chi2", "", new_nbins, 0, new_nbins)
    h_obs_out.SetDirectory(0)
    h_exp_out.SetDirectory(0)
    h_obs_out.Sumw2()
    h_exp_out.Sumw2()

    for new_bin, grp in enumerate(groups, 1):
        obs_c    = sum(h_obs.GetBinContent(i) for i in grp)
        obs_err2 = sum(h_obs.GetBinError(i)**2 for i in grp)
        exp_c    = sum(h_exp.GetBinContent(i) for i in grp)
        exp_err2 = sum(h_exp.GetBinError(i)**2 for i in grp)
        h_obs_out.SetBinContent(new_bin, obs_c)
        h_obs_out.SetBinError(new_bin, np.sqrt(obs_err2))
        h_exp_out.SetBinContent(new_bin, exp_c)
        h_exp_out.SetBinError(new_bin, np.sqrt(exp_err2))

    return h_obs_out, h_exp_out

def calculate_chi2_with_syst(h_obs, h_exp, syst_frac):
    """
    Calculate chi-squared on absolute yields with flat normalization systematic
    added in quadrature to the statistical uncertainty on h_exp.

    Args:
        h_obs: Observed histogram
        h_exp: Expected histogram
        syst_frac: Fractional systematic uncertainty (e.g. 0.20 for 20%)

    Returns:
        tuple: (chi2, ndf)
    """
    chi2 = 0.0
    ndf = 0
    for bin in range(1, h_obs.GetNbinsX() + 1):
        obs_bin = h_obs.GetBinContent(bin)
        exp_bin = h_exp.GetBinContent(bin)
        obs_err = h_obs.GetBinError(bin)
        exp_err = h_exp.GetBinError(bin)

        if exp_bin > 0 and math.isfinite(exp_bin) and math.isfinite(obs_bin):
            sigma2 = obs_err**2 + exp_err**2 + (syst_frac * exp_bin)**2
            if sigma2 > 0 and math.isfinite(sigma2):
                contrib = (obs_bin - exp_bin)**2 / sigma2
                if math.isfinite(contrib):
                    chi2 += contrib
                    ndf += 1

    return chi2, ndf

def calculate_chi2_root(h_obs, h_exp, normalize=True):
    """
    Calculate chi^2 test using ROOT's Chi2Test for weighted vs weighted histograms.

    In closure test, both histograms are MC (SR vs SB from TTLL_powheg),
    so we use "WW" option (weighted vs weighted).

    Note: ROOT's NORM option only works with UU (unweighted). For WW (weighted),
    we must manually normalize the histograms before the test.

    Args:
        h_obs: Observed histogram (MC from signal region)
        h_exp: Expected histogram (MC from sideband region)
        normalize: If True, perform shape-only test (normalize before comparison)

    Returns:
        tuple: (chi2, ndf, p_value)
    """
    h_obs_test = h_obs.Clone("h_obs_chi2_test")
    h_exp_test = h_exp.Clone("h_exp_chi2_test")
    h_obs_test.SetDirectory(0)
    h_exp_test.SetDirectory(0)

    # For shape-only test with weighted histograms, manually normalize
    # ROOT's NORM option only works with UU (unweighted), not WW (weighted)
    if normalize:
        obs_integral = h_obs_test.Integral()
        exp_integral = h_exp_test.Integral()
        if obs_integral > 0 and exp_integral > 0:
            h_obs_test.Scale(1.0 / obs_integral)
            h_exp_test.Scale(1.0 / exp_integral)

    options = "WW"  # weighted vs weighted (MC vs MC); overflow folded in by the merger

    p_value = h_obs_test.Chi2Test(h_exp_test, options)
    chi2 = h_obs_test.Chi2Test(h_exp_test, options + " CHI2")
    chi2_ndf = h_obs_test.Chi2Test(h_exp_test, options + " CHI2/NDF")
    ndf = int(round(chi2 / chi2_ndf)) if chi2_ndf > 0 else 0

    return chi2, ndf, p_value

parser = argparse.ArgumentParser()
parser.add_argument("--era", required=True, type=str, help="era")
parser.add_argument("--channel", required=True, type=str, help="Run1E2Mu / Run3Mu")
parser.add_argument("--histkey", required=True, type=str, help="histkey, e.g. Central/ZCand/mass")
parser.add_argument("--syst", default="Central", type=str, help="SB variation: Central, TT, bjet, cjet, ljet")
parser.add_argument("--rebin", default=5, type=int, help="rebin factor")
parser.add_argument("--debug", default=False, action="store_true", help="debug mode")
parser.add_argument("--private-work", dest="private_work", default=False, action="store_true",
                    help="thesis label 'Private work (CMS simulation)' and thesis wording; "
                         "writes plots/PW/closure/{era}/{channel}/closure_{var}.pdf only "
                         "(no yield JSON, no chi2 profile)")
args = parser.parse_args()

# Validate syst argument
VALID_SYSTS = ["Central", "TT", "bjet", "cjet", "ljet"]
if args.syst not in VALID_SYSTS:
    raise ValueError(f"Invalid --syst value '{args.syst}'. Must be one of {VALID_SYSTS}")

logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

WORKDIR = os.environ['WORKDIR']

with open("configs/histkeys.json") as f:
    config = json.load(f)[args.histkey]

# Handle merged eras
# "All" sums Run 2 and Run 3 (thesis figure); each era keeps its own syst.
if args.era == "All":
    era_list = get_era_list("Run2") + get_era_list("Run3")
else:
    era_list = get_era_list(args.era)
logging.info(f"Processing {args.era} with eras: {era_list}")
logging.info(f"Using SB variation: {args.syst}")

config["era"] = args.era
if args.era == "All":
    # CMS style for multi-energy combinations, as in TriLepton/paper_plotting.py:
    # "138 fb^-1 (13 TeV) + 62 fb^-1 (13.6 TeV)". cmsstyle appends the Run 3 CoM.
    from plotter import LumiInfo, EnergyInfo
    config["CoM"] = f"{EnergyInfo['Run3']:g} TeV"
    config["run_label"] = (f"{LumiInfo['Run2']:g} fb^{{#minus1}} ({EnergyInfo['Run2']:g} TeV) + "
                           f"{LumiInfo['Run3']:g} fb^{{#minus1}}")
else:
    config["CoM"] = get_CoM_energy(args.era)
config["rTitle"] = "Obs / Exp"
config["rRange"] = [0.0, 2.0]
config["systSrc"] = "error, stat"
if args.histkey == "nonprompt/eta" and args.channel == "Run3Mu":
    config["rebin"] = 4

# --private-work (thesis): simulation-only figure, so "Private work (CMS
# simulation)" replaces the CMS mark in the extra-text style, as in
# DiLepton/python/plot.py. Only labels change.
PRIVATE_WORK_TEXT = "Private work (CMS simulation)"
PW_X_TITLES = {
    ("Run1E2Mu", "nonprompt/pt"): "p_{T}(e) [GeV]",
    ("Run1E2Mu", "nonprompt/eta"): "#eta(e)",
    ("Run3Mu", "nonprompt/pt"): "Nonprompt-candidate p_{T}(#mu) [GeV]",
    ("Run3Mu", "nonprompt/eta"): "Nonprompt-candidate #eta(#mu)",
}
PW_OBS_LABEL = "t#bar{t} simulation"
PW_EXP_LABEL = "Prediction"
if args.private_work:
    import cmsstyle as CMS
    # Label drawn after the canvas, further into the frame than cmsstyle puts
    # it (clear of the ticks), and the x title lowered, as in the DiLepton plots.
    CMS.SetCmsText("")
    config["extraText"] = ""
    config["xTitleOffset"] = 1.05
    if args.era in ("Run2", "Run3"):
        from plotter import LumiInfo
        config["run_label"] = f"Run {args.era[-1]}, {LumiInfo[args.era]:g} fb^{{#minus1}}"
    config["rTitle"] = "Sim. / pred."
    config["systSrc"] = "Stat. unc."
    config["xTitle"] = PW_X_TITLES.get((args.channel, args.histkey),
                                       config["xTitle"].replace("M(", "m("))

# Get histograms from all eras and sum them
obs_hists = []
exp_hists = []

for era in era_list:
    file_path = f"{WORKDIR}/SKNanoOutput/ClosFakeRate/{args.channel}/{era}/Skim_TriLep_TTLL_powheg.root"
    
    if not os.path.exists(file_path):
        logging.warning(f"File not found: {file_path}")
        continue
    
    f = ROOT.TFile.Open(file_path)
    if not f or f.IsZombie():
        logging.warning(f"Cannot open file: {file_path}")
        if f: f.Close()
        continue
    
    if args.channel == "Run1E2Mu":
        h_obs_era = f.Get(f"SR1E2Mu/Central/{args.histkey}")
        h_exp_era = f.Get(f"SB1E2Mu/{args.syst}/{args.histkey}")
    elif args.channel == "Run3Mu":
        h_obs_era = f.Get(f"SR3Mu/Central/{args.histkey}")
        h_exp_era = f.Get(f"SB3Mu/{args.syst}/{args.histkey}")
    else:
        f.Close()
        raise KeyError(f"Wrong channel {args.channel}")
    
    if h_obs_era and h_exp_era:
        h_obs_era.SetDirectory(0)
        h_exp_era.SetDirectory(0)
        obs_hists.append(h_obs_era)
        exp_hists.append(h_exp_era)
        logging.debug(f"Loaded histograms from {era}")
    else:
        logging.warning(f"Cannot find histograms for {args.histkey} in {era}")
    
    f.Close()

# Sum histograms across eras
if not obs_hists or not exp_hists:
    raise RuntimeError(f"No valid histograms found for {args.histkey} in {args.channel}")

h_obs = obs_hists[0].Clone("observed_total")
h_exp = exp_hists[0].Clone("expected_total")
h_obs.SetDirectory(0)
h_exp.SetDirectory(0)

for h in obs_hists[1:]:
    h_obs.Add(h)
for h in exp_hists[1:]:
    h_exp.Add(h)

logging.info(f"Successfully merged histograms from {len(obs_hists)} eras")

# Prepare histograms for plotting
h_obs.SetTitle(PW_OBS_LABEL if args.private_work else "Observed")
exp_title = "Expected" if args.syst == "Central" else f"Expected ({args.syst})"
if args.private_work:
    exp_title = PW_EXP_LABEL if args.syst == "Central" else f"{PW_EXP_LABEL} ({args.syst})"
h_exp.SetTitle(exp_title)

obs = h_obs.Integral(0, h_obs.GetNbinsX()+1)
exp = h_exp.Integral(0, h_exp.GetNbinsX()+1)

# Calculate overall rate difference
difference = (obs - exp) / exp if exp != 0 else float('inf')

# Chi2 calculation with systematic uncertainty.
# For individual eras: scan a flat syst in 5% steps, pick the level closest to
# chi2/ndf = 1.
# For Run2/Run3 combined: use per-era systematics from FakeNorm.json applied
# era-by-era, then sum chi2 and ndf across eras.
COMBINED_ERAS = ("Run2", "Run3", "All")

if args.era in COMBINED_ERAS:
    fake_norm_path = f"{WORKDIR}/Common/Data/FakeNorm.json"
    with open(fake_norm_path) as f:
        fake_norm = json.load(f)

    chi2_total, ndf_total = 0.0, 0
    era_chi2_breakdown = {}
    for era, h_obs_era, h_exp_era in zip(era_list, obs_hists, exp_hists):
        syst_frac = fake_norm[args.channel][era]
        chi2_era, ndf_era = calculate_chi2_with_syst(h_obs_era, h_exp_era, syst_frac)
        chi2_total += chi2_era
        ndf_total  += ndf_era
        era_chi2_breakdown[era] = {
            "syst_pct": round(syst_frac * 100),
            "chi2": chi2_era,
            "ndf": ndf_era,
            "chi2_per_ndf": chi2_era / ndf_era if ndf_era > 0 else float('inf'),
        }
        logging.info(f"  {era}: syst={syst_frac*100:.0f}%  chi2/ndf={chi2_era/ndf_era:.3f}" if ndf_era > 0 else f"  {era}: ndf=0")

    chi2_profile = []  # not applicable for combined eras
    recommended_systematic_pct = None  # per-era, stored in era_chi2_breakdown
    rec_chi2_per_ndf = chi2_total / ndf_total if ndf_total > 0 else float('inf')
    rec_p_value      = ROOT.TMath.Prob(chi2_total, ndf_total)

else:
    era_chi2_breakdown = {}
    # Scan flat normalization systematic in 5% steps using the original 1 GeV bins.
    # chi2 is computed on absolute yields (no normalization) because we assign a
    # rate (lnN) uncertainty.  The systematic term (syst_frac × exp_bin)² is added
    # in quadrature to the statistical uncertainties of both histograms, which keeps
    # even sparse bins well-behaved without requiring a minimum-expected rebinning.
    # Recommended uncertainty = syst_frac closest to chi2/ndf = 1.
    syst_levels = [i * 0.05 for i in range(0, 21)]  # 0%, 5%, ..., 100%
    chi2_profile = []
    for syst_frac in syst_levels:
        chi2_s, ndf_s = calculate_chi2_with_syst(h_obs, h_exp, syst_frac)
        chi2_profile.append({
            "syst_pct": round(syst_frac * 100),
            "chi2": chi2_s,
            "ndf": ndf_s,
            "chi2_per_ndf": chi2_s / ndf_s if ndf_s > 0 else float('inf'),
        })

    recommended_systematic_pct = min(
        chi2_profile, key=lambda e: abs(e["chi2_per_ndf"] - 1.0)
    )["syst_pct"]
    rec_entry        = next(e for e in chi2_profile if e["syst_pct"] == recommended_systematic_pct)
    rec_chi2_per_ndf = rec_entry["chi2_per_ndf"]
    rec_p_value      = ROOT.TMath.Prob(rec_entry["chi2"], rec_entry["ndf"])

# Reference chi2 via ROOT Chi2Test — merge bins until n_eff >= 10 on both histograms.
h_obs_chi2, h_exp_chi2 = rebin_for_chi2_validity(h_obs, h_exp)
logging.info(f"Chi-squared reference bins: {h_obs.GetNbinsX()} → {h_obs_chi2.GetNbinsX()}")
chi2_rate, ndf_rate, p_value_rate = calculate_chi2_root(h_obs_chi2, h_exp_chi2, normalize=False)
chi2_shape, ndf_shape, p_value_shape = calculate_chi2_root(h_obs_chi2, h_exp_chi2, normalize=True)

results = {
    "syst": args.syst,
    "observed": obs,
    "expected": exp,
    "difference": difference,
    "chi2_rate": chi2_rate,
    "ndf_rate": ndf_rate,
    "chi2_per_ndf_rate": chi2_rate / ndf_rate if ndf_rate > 0 else 0.0,
    "p_value_rate": p_value_rate,
    "chi2_shape": chi2_shape,
    "ndf_shape": ndf_shape,
    "chi2_per_ndf_shape": chi2_shape / ndf_shape if ndf_shape > 0 else 0.0,
    "p_value_shape": p_value_shape,
    "recommended_systematic_pct": recommended_systematic_pct,
    "chi2_profile": chi2_profile,
    "era_chi2_breakdown": era_chi2_breakdown,
}

# Save results to JSON file
variable_name = args.histkey.replace('/', '_').lower()
json_output_path = f"{WORKDIR}/MeasFakeRateV4/plots/{args.era}/{args.channel}/{args.syst}/closure_{variable_name}_yield.json"
if not args.private_work:
    os.makedirs(os.path.dirname(json_output_path), exist_ok=True)
    with open(json_output_path, 'w') as json_file:
        json.dump(results, json_file, indent=2)

# Create background dictionary for ComparisonCanvas
BKGs = {h_exp.GetTitle() if args.private_work else "Expected": h_exp}

# Create output directory and filename
output_path = f"{WORKDIR}/MeasFakeRateV4/plots/{args.era}/{args.channel}/{args.syst}/closure_{variable_name}.png"
if args.private_work:
    output_path = f"{WORKDIR}/MeasFakeRateV4/plots/PW/closure/{args.era}/{args.channel}/{args.syst}/closure_{variable_name}.pdf"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Create and draw the comparison plot
plotter = ComparisonCanvas(h_obs, BKGs, config)
plotter.drawPadUp()
if args.private_work:
    import cmsstyle as CMS
    plotter.canv.cd(1)
    CMS.drawText(PRIVATE_WORK_TEXT, posX=0.21, posY=0.87, font=52, align=13, size=0.055)

# Add chi-squared test result to the plot.
plotter.canv.cd(1)
import cmsstyle as CMS
if args.era in COMBINED_ERAS:
    rate_text = f"Rate: #chi^{{2}}/ndf = {rec_chi2_per_ndf:.2f} (p = {rec_p_value:.2f})"
else:
    rate_text = f"Rate: #chi^{{2}}/ndf = {rec_chi2_per_ndf:.2f} (p = {rec_p_value:.2f}), syst = {recommended_systematic_pct}%"
shape_chi2ndf_str = f"{chi2_shape/ndf_shape:.2f}" if ndf_shape > 0 else "N/A"
shape_text = f"Shape: #chi^{{2}}/ndf = {shape_chi2ndf_str} (p = {p_value_shape:.2f})"
if args.private_work:
    # Thesis wording: degrees of freedom, and no internal syst-scan annotation.
    rate_text = f"Rate: #chi^{{2}}/dof = {rec_chi2_per_ndf:.2f} (p = {rec_p_value:.2f})"
    shape_text = shape_text.replace("/ndf", "/dof")
CMS.drawText(rate_text,  posX=0.20, posY=0.62, font=42, align=0, size=0.04)
CMS.drawText(shape_text, posX=0.20, posY=0.57, font=42, align=0, size=0.04)

plotter.drawPadDown()
plotter.canv.SaveAs(output_path)

logging.info(f"Closure plot saved to: {output_path}")
rate_per_ndf_str  = f"{chi2_rate/ndf_rate:.2f}"   if ndf_rate  > 0 else "N/A"
shape_per_ndf_str = f"{chi2_shape/ndf_shape:.2f}" if ndf_shape > 0 else "N/A"
logging.info(f"Chi2/ndf rate  (stat only): {chi2_rate:.2f}/{ndf_rate} = {rate_per_ndf_str}, p-value = {p_value_rate:.3f}")
logging.info(f"Chi2/ndf shape (stat only): {chi2_shape:.2f}/{ndf_shape} = {shape_per_ndf_str}, p-value = {p_value_shape:.3f}")
if args.era in COMBINED_ERAS:
    logging.info(f"Rate chi2/ndf (per-era syst): {rec_chi2_per_ndf:.3f}, p-value = {rec_p_value:.3f}")
    for era, breakdown in era_chi2_breakdown.items():
        logging.info(f"  {era}: syst={breakdown['syst_pct']}%  chi2/ndf={breakdown['chi2_per_ndf']:.3f}")
elif not args.private_work:
    logging.info(f"Recommended systematic: {recommended_systematic_pct}%")
    logging.info(f"Chi2/ndf profile:")
    for entry in chi2_profile:
        logging.info(f"  syst = {entry['syst_pct']:3d}%  chi2/ndf = {entry['chi2_per_ndf']:.3f}")

    # Plot chi2/ndf vs systematic uncertainty profile (individual eras only)
    profile_syst   = np.array([e["syst_pct"] for e in chi2_profile], dtype=float)
    profile_chi2ndf = np.array([min(e["chi2_per_ndf"], 10.0) for e in chi2_profile], dtype=float)

    g_profile = ROOT.TGraph(len(profile_syst), profile_syst, profile_chi2ndf)
    g_profile.SetTitle(";Systematic uncertainty [%];#chi^{2}/ndf")
    g_profile.SetLineColor(ROOT.kBlue + 1)
    g_profile.SetLineWidth(2)
    g_profile.SetMarkerColor(ROOT.kBlue + 1)
    g_profile.SetMarkerStyle(20)
    g_profile.SetMarkerSize(0.8)

    line_one = ROOT.TLine(profile_syst[0], 1.0, profile_syst[-1], 1.0)
    line_one.SetLineColor(ROOT.kRed)
    line_one.SetLineWidth(2)
    line_one.SetLineStyle(2)

    line_rec = ROOT.TLine(recommended_systematic_pct, 0.0, recommended_systematic_pct, 1.0)
    line_rec.SetLineColor(ROOT.kGreen + 2)
    line_rec.SetLineWidth(2)
    line_rec.SetLineStyle(3)

    canv_profile = ROOT.TCanvas("canv_profile", "", 600, 500)
    canv_profile.SetLeftMargin(0.15)
    canv_profile.SetBottomMargin(0.15)

    g_profile.GetYaxis().SetRangeUser(0.0, min(profile_chi2ndf[0] * 1.2, 10.0))
    g_profile.Draw("ALP")
    line_one.Draw("same")
    line_rec.Draw("same")

    latex = ROOT.TLatex()
    latex.SetNDC(False)
    latex.SetTextSize(0.035)
    latex.SetTextColor(ROOT.kGreen + 2)
    latex.DrawLatex(recommended_systematic_pct + 1.0, 0.15, f"Rec. = {recommended_systematic_pct}%")

    profile_path = output_path.replace(".png", "_chi2profile.png")
    canv_profile.SaveAs(profile_path)
    logging.info(f"Chi2 profile plot saved to: {profile_path}")
