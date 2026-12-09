#!/usr/bin/env python
import json
import logging
import os
import re
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cmsstyle as CMS
import ROOT

from plotter import (ComparisonCanvas, PALETTE, PALETTE_LONG, EnergyInfo,
                     LumiInfo, get_era_list)
from HistoUtils import (
    setup_missing_histogram_logging,
    load_histogram,
    load_systematic_variations,
    sum_histograms,
    load_era_configs,
    get_sample_lists,
    clip_negative_bins,
    CorrelatedTotalBuilder,
)
from utils import build_sknanoutput_path, scale_with_variations


RUN2_ERAS = ["2016preVFP", "2016postVFP", "2017", "2018"]
RUN3_ERAS = ["2022", "2022EE", "2023", "2023BPix"]

# Flat normalization uncertainty for the "others" category, absent from KFactors.json
OTHERS_XSEC_UNC = 0.50

BKG_COLORS = {
    "nonprompt": PALETTE_LONG[0],
    "diboson": PALETTE_LONG[1],
    "ttX": PALETTE_LONG[2],
    "conv": PALETTE_LONG[3],
    "others": PALETTE_LONG[4],
}
BKG_ORDER = ["others", "conv", "diboson", "ttX", "nonprompt"]
# Legend labels for the paper figures. The internal category names stay as they
# are everywhere else (sample groups, yield tables); only what the reader sees
# is typeset.
BKG_LABELS = {
    "nonprompt": "Nonprompt",
    "diboson": "Diboson",
    "ttX": "t#bar{t}X",
    "conv": "Conversion",
    "others": "Other",
}

# Signals are drawn as unfilled solid outlines: a translucent fill washes out
# against the stacked colours, and a dashed line breaks up at paper size. Hues are
# deliberately disjoint from BKG_COLORS (blue/orange/red/grey/purple) so a signal
# never reads as one of the fills it is drawn over; the mass point that peaks on
# the Z peak, where the stack is busiest, gets black.
SIGNAL_LINE_WIDTH = 3
SIGNAL_COLORS = ["#d81b60", "#2ca02c", "#000000", "#0099b4"]
DATA_LABEL = "Data"
# Ratio-pad title: the paper (and preliminary) figures say "Data", the thesis
# figures keep "Obs.".
PAPER_RATIO_TITLE = "Data / Pred."
PRIVATE_WORK_RATIO_TITLE = "Obs. / Pred."
SYST_LABEL = "Stat.+Syst."
# Uncertainty band style, mirrored from ComparisonCanvas.drawPadUp so the shared
# legend panel shows the same hatching as the plots.
SYST_FILL_STYLE = 3004
SYST_FILL_COLOR = 12

# CMS block. cmsstyle's own in-frame placement sits on the top-left ticks, so the
# paper plots position and size it themselves (see BaseCanvas._configure_cms_label).
PAPER_X_TITLE_OFFSET = 1.05
# x is 0.0008 left of the caption so that the "C" and the "S" of the caption
# below line up on their visible edges (CWR, author).
CMS_LABEL_POS = (0.1992, 0.865)
CMS_LABEL_SIZE = 0.070
# Thesis figures: non-approved, so "Private work (CMS data)" replaces the CMS
# mark, in the extra-text style (font 52, 0.76 of the logo size). Unlike the CMS
# mark it is placed by cmsstyle itself (iPos=11), not by CMS_LABEL_POS.
PRIVATE_WORK_TEXT = "Private work (CMS data)"
# Channel/region caption, directly below the CMS block.
CHANNEL_POS = (0.20, 0.665)
# Preliminary figures: "Preliminary" goes under "CMS" (plotter.draw_cms_label)
# and takes the room left above the caption, so the caption moves down by
# about one such line. Same as SignalRegionStudyV4/python/plotPaperLRModified.py.
PRELIMINARY_TEXT = "Preliminary"
PRELIMINARY_SUFFIX = "_preliminary"
PRELIMINARY_CHANNEL_POS = (CHANNEL_POS[0], CHANNEL_POS[1] - 0.05)
# With the private-work label, the caption sits under cmsstyle's iPos=11 block,
# at the same position as the DiLepton control-region caption.
PRIVATE_WORK_CHANNEL_POS = (0.22, 0.75)
# Thesis grids with the legend in its own panel: same label layout as the
# DiLepton control-region plots (DiLepton/python/plot.py --no-legend). The
# "Private work" label is drawn further into the frame than cmsstyle puts it,
# clear of the ticks, and the caption takes the place of the legend.
PRIVATE_WORK_GRID_LABEL_POS = (0.21, 0.87)
PRIVATE_WORK_GRID_LABEL_SIZE = 0.055
PRIVATE_WORK_GRID_CHANNEL_POS = (0.80, 0.80)
PRIVATE_WORK_GRID_CHANNEL_SIZE = 0.080
# Multiplicities: the overflow is folded into the last bin, and the axis is
# labelled at integers only.
PRIVATE_WORK_X_RANGES = {
    "jets/size": [0, 8],
    "bjets/size": [0, 5],
}
CHANNEL_SIZE = 0.063
# The longest caption, "Z+nonprompt CR", reaches as far as the Z peak at this
# size, so the control regions get more headroom than the signal regions.
CR_Y_HEADROOM_SCALE = 1.2
# The ttZ CR is defined by 60 < m(ee) < 120 GeV (paper Section 5), unlike the
# Z+nonprompt CRs (|m - mZ| < 10 GeV), so its panel shows the full window in
# 2 GeV bins (CWR referee: the 81-101 GeV panel did not match the definition).
TTZ_ZCAND_X_RANGE = [60, 120]
TTZ_ZCAND_REBIN = 2
# Thesis plots: one bin width per quantity in every region -- lepton and jet pT
# in 10 GeV, their eta in 0.2. The rebin factor is derived from the filled
# binning (render_paper_plot), so the width is what is stated here.
PRIVATE_WORK_BIN_WIDTHS = (
    (re.compile(r"^((electrons|muons|jets|bjets)/\d+|nonprompt|convLep)/pt$"), 10.0),
    (re.compile(r"^((electrons|muons|jets|bjets)/\d+|nonprompt|convLep)/eta$"), 0.2),
)
ZG_ZCAND_TITLES = {
    "ZG1E2Mu": "m(e#mu#mu) [GeV]",
    "ZG3Mu": "m(#mu#mu#mu) [GeV]",
}

# In-plot legends, both in the right-hand column: data and backgrounds on top,
# signal mass points below. That column covers the top end of the mass range,
# which is empty in every one of these distributions, so the legends cost no
# headroom -- a middle column would sit over the Z peak and force the axis ~30%
# taller. The mass points share a header so each row fits one column.
BKG_LEGEND = (0.650, 0.545, 0.970, 0.870)
BKG_LEGEND_TEXT_SIZE = 0.036
SIGNAL_LEGEND = (0.650, 0.270, 0.970, 0.515)
SIGNAL_LEGEND_TEXT_SIZE = 0.034
SIGNAL_LEGEND_HEADER = "(m_{H^{+}}, m_{A}) [GeV]"
# Eta distributions are flat, so the right-hand column is not free below the
# background key: the signal key, same size as in the mass plots, moves to the
# left of the background key with their bottoms aligned, and the axis gets more
# headroom to keep the distribution under both.
# Horizontal offset of the signal key from sitting flush against the background
# key (negative = further left).
PRIVATE_WORK_ETA_SIGNAL_SHIFT = 0.07
PRIVATE_WORK_ETA_SIGNAL_LEGEND = (
    BKG_LEGEND[0] - (SIGNAL_LEGEND[2] - SIGNAL_LEGEND[0]) + PRIVATE_WORK_ETA_SIGNAL_SHIFT,
    BKG_LEGEND[1],
    BKG_LEGEND[0] + PRIVATE_WORK_ETA_SIGNAL_SHIFT,
    BKG_LEGEND[1] + (SIGNAL_LEGEND[3] - SIGNAL_LEGEND[1]),
)
PRIVATE_WORK_ETA_HEADROOM_SCALE = 1.4

# Standalone legend panel, published alongside the plots: slides lay the figures
# out without their own legends, and it is also what a 2x2 paper layout would
# spend its fourth panel on. Geometry is in NDC of a canvas the size of a plot.
LEGEND_PANEL_ROW_SPACING = 1.55  # row pitch in units of the text size
# Two side-by-side columns, mirroring the plots: signals on the left, data and
# backgrounds on the right. Each sets its own symbol width (the TLegend margin)
# to leave its text as much room as it needs; the pair is centred on the panel.
LEGEND_PANEL_COLUMN_GAP = 0.10  # room for "Conversion" before the signal column
LEGEND_PANEL_BKG_WIDTH = 0.33
LEGEND_PANEL_BKG_MARGIN = 0.30
LEGEND_PANEL_SIGNAL_WIDTH = 0.34
LEGEND_PANEL_SIGNAL_MARGIN = 0.28

CHANNEL_LABELS = {
    "SR1E2Mu": ("SR", "e#mu#mu"),
    "SR3Mu": ("SR", "#mu#mu#mu"),
    "ZFake1E2Mu": ("Z+nonprompt CR", "e#mu#mu"),
    "ZFake3Mu": ("Z+nonprompt CR", "#mu#mu#mu"),
    "ZG1E2Mu": ("Z+#gamma CR", "e#mu#mu"),
    "ZG3Mu": ("Z+#gamma CR", "#mu#mu#mu"),
    "WZ1E2Mu": ("WZ CR", "e#mu#mu"),
    "WZ3Mu": ("WZ CR", "#mu#mu#mu"),
    "TTZ2E1Mu": ("t#bar{t}Z CR", "ee#mu"),
}


@dataclass
class PaperPlotOptions:
    workdir: str
    output_root: Path
    hist_configs: dict
    signals: list[str]
    signal_scale: float = 2.0
    blind: bool = False
    debug: bool = False
    adaptive_binning: bool = False
    adaptive_min_bkg: float = 10.0
    adaptive_max_width: float = 10.0
    adaptive_base_width: float = 2.0
    signal_colors: list[str] = field(default_factory=lambda: list(SIGNAL_COLORS))
    draw_legends: bool = True
    legend_panel_text_size: float = 0.040
    y_headroom: float = 1.35
    # "All" = Run2+Run3 combined (paper); "Run2"/"Run3" = one run (thesis).
    era: str = "All"
    private_work: bool = False
    # Paper layout with "CMS Preliminary"; written next to the paper PDF.
    preliminary: bool = False
    # False draws the conversion background before the ConvSF normalization
    # (plot.py --exclude ConvSF), into a NoConvSF/ subdirectory.
    conv_sf: bool = True
    # False draws WZ before the WZNjetsSF reweighting (plot.py --exclude WZSF): the
    # _RunNoWZSF inputs, without the WZNjetsSF variation (as sampleBreakdown.py
    # --exclude WZSF), into a NoWZSF/ subdirectory. The SF is Run3 only.
    wz_sf: bool = True


def get_plot_era_list(era):
    if era == "All":
        return RUN2_ERAS + RUN3_ERAS
    return get_era_list(era)


def get_run_period(era):
    if era in RUN2_ERAS or era == "Run2":
        return "Run2"
    if era in RUN3_ERAS or era == "Run3":
        return "Run3"
    raise ValueError(f"Invalid era: {era}")


def get_channel_flags(channel):
    if "1E2Mu" in channel:
        return "Run1E2Mu", "1E2Mu"
    if "2E1Mu" in channel:
        return "Run2E1Mu", "2E1Mu"
    if "3Mu" in channel:
        return "Run3Mu", "3Mu"
    raise ValueError(f"Cannot determine FLAG for channel: {channel}")


def format_signal_label(signal_mass):
    match = re.fullmatch(r"MHc(\d+)_MA(\d+)", signal_mass)
    if not match:
        return signal_mass
    mhc, ma = match.groups()
    # Units and the symbols live in the legend header, so the row is just the pair.
    return f"({mhc}, {ma})"


def load_common_data(workdir):
    with open(f"{workdir}/Common/Data/KFactors.json") as f:
        kfactors = json.load(f)
    with open(f"{workdir}/Common/Data/ConvSF.json") as f:
        conv_sf = json.load(f)
    with open(f"{workdir}/Common/Data/FakeNorm.json") as f:
        fake_norm = json.load(f)
    return kfactors, conv_sf, fake_norm


# Rate uncertainties are reported to CorrelatedTotalBuilder rather than folded into
# bin errors, so that sources shared between processes stay correlated. Bin errors
# must therefore remain pure statistical.

def get_kfactor_info(sample, run, kfactors):
    """Return (K-factor, relative cross-section uncertainty) from KFactors.json."""
    if run not in kfactors or sample not in kfactors[run]:
        return 1.0, 0.0

    entry = kfactors[run][sample]
    return entry["kFactor"], entry.get("xsecErr", 1.0) - 1.0


def get_conv_scale_factor(sample, era, era_samples, channel_flag, conv_sf_data, exclude=None):
    """Return (scale, relative uncertainty) for a conversion sample."""
    if exclude == "ConvSF" or sample not in era_samples[era]["conv"]:
        return 1.0, 0.0

    if channel_flag == "2E1Mu":
        return 1.0, 0.20

    era_data = conv_sf_data.get(channel_flag, {}).get(era)
    if era_data is None:
        logging.warning(f"No ConvSF for {channel_flag}/{era}, using default SF=1.0 ± 20%")
        return 1.0, 0.20

    return era_data["central"], era_data["total"]


def get_mc_rate_uncertainties(sample, era, era_samples, xsec_rel_unc, conv_rel_unc, exclude=None):
    """Rate uncertainties for one (era, sample): (name, value, corr_samples, corr_eras).

    The two axes are independent. Theory priors (cross sections, the flat "others"
    normalization) are the same number every year, so they correlate across eras but
    not across unrelated processes -- a datacard writes them as separate per-process
    lnN. Measured normalizations (ConvSF, WZNjSF) are shared by every sample they
    scale; ConvSF is re-measured per era, while the WZNjSF prior is not.
    """
    rate_uncs = []

    if xsec_rel_unc > 0.0:
        rate_uncs.append((f"xsec_{sample}", xsec_rel_unc, False, True))

    if conv_rel_unc > 0.0:
        rate_uncs.append(("conv_rate", conv_rel_unc, True, False))

    if sample in era_samples[era]["others"]:
        rate_uncs.append(("others_xsec", OTHERS_XSEC_UNC, False, True))

    return rate_uncs


def build_config(histkey, channel, options):
    config = dict(options.hist_configs[histkey])
    config["era"] = options.era
    if options.era == "All":
        # Per-energy luminosities, CMS style for multi-energy combinations:
        # "137.6 fb^-1 (13 TeV) + 62.4 fb^-1 (13.6 TeV)". cmsstyle appends the
        # CoM in parentheses, so the Run3 energy is carried by "CoM" and the
        # Run2 term is baked into "run_label".
        config["CoM"] = f"{EnergyInfo['Run3']:g} TeV"
        config["run_label"] = (f"{LumiInfo['Run2']:g} fb^{{#minus1}} ({EnergyInfo['Run2']:g} TeV) + "
                               f"{LumiInfo['Run3']:g} fb^{{#minus1}}")
    else:
        config["CoM"] = EnergyInfo[options.era]
    config["rTitle"] = PRIVATE_WORK_RATIO_TITLE if options.private_work else PAPER_RATIO_TITLE
    # Enough headroom that the stack stays clear of the in-plot legends.
    config["yHeadroom"] = options.y_headroom
    # Signal regions are statistics-limited over most of the mass range, so the
    # ratio needs the wider window; the control regions stay on the tight one
    # shared with the SignalRegionStudyV3 paper plots.
    config["rRange"] = [0.0, 2.0] if channel.startswith("SR") else [0.5, 1.5]
    config["maxDigits"] = 3
    # Clear of the tick labels (CWR, Greg: "The x axis titles should be lowered").
    config["xTitleOffset"] = PAPER_X_TITLE_OFFSET
    config["blind"] = options.blind
    config["overflow"] = True
    config["iPos"] = 11
    config["cmsPosX"], config["cmsPosY"] = CMS_LABEL_POS
    config["cmsLabelSize"] = CMS_LABEL_SIZE
    # Published paper figures drop "Preliminary"; only the "CMS" mark is drawn.
    config["extraText"] = PRELIMINARY_TEXT if options.preliminary else ""
    if options.private_work:
        del config["cmsPosX"], config["cmsPosY"], config["cmsLabelSize"]
        # Drawn after the canvas (render_paper_plot), clear of the ticks.
        CMS.SetCmsText("")
        if histkey in PRIVATE_WORK_X_RANGES:
            config["xRange"] = PRIVATE_WORK_X_RANGES[histkey]
    config["legend"] = BKG_LEGEND
    config["legendTextSize"] = BKG_LEGEND_TEXT_SIZE
    config["signalLegend"] = SIGNAL_LEGEND
    config["signalLegendTextSize"] = SIGNAL_LEGEND_TEXT_SIZE
    config["signalLegendHeader"] = SIGNAL_LEGEND_HEADER
    # Legends live in the plots; the shared panel is only built when the caller
    # explicitly turns the in-plot ones off.
    config["drawLegend"] = options.draw_legends
    config["drawSignalLegend"] = options.draw_legends
    config["signalLineWidth"] = SIGNAL_LINE_WIDTH
    config["signalFill"] = False
    config["signalColors"] = [ROOT.TColor.GetColor(color) for color in options.signal_colors]
    config["systSrc"] = SYST_LABEL
    config["chi2_test"] = False
    # Equal-width bins: CMS style drops the horizontal bars on the data points
    # (and their ratio), matching the marker-plus-vertical-bar legend entry.
    # Adaptive bins have unequal widths, so there the bars stay.
    config["dataErrorX0"] = not options.adaptive_binning
    if histkey == "ZCand/mass":
        config["yHeadroom"] = options.y_headroom * CR_Y_HEADROOM_SCALE
        config["xRange"] = [81, 101]
        config["yTitle"] = "Events"
        if channel == "TTZ2E1Mu":
            config["xTitle"] = "m(e^{+}e^{-}) [GeV]"
            config["xRange"] = TTZ_ZCAND_X_RANGE
            config["rebin"] = TTZ_ZCAND_REBIN
        # In the Z+gamma CRs the Z candidate is all three leptons (Z -> ll gamma,
        # the photon converted): PromptAnalyzer fills and cuts on m(3l).
        elif channel in ZG_ZCAND_TITLES:
            config["xTitle"] = ZG_ZCAND_TITLES[channel]
        config["overflow"] = False
    if options.blind:
        config["no_ratio"] = True

    config["channel"], config["region"] = CHANNEL_LABELS[channel]
    if options.private_work:
        config["channelPosX"], config["channelPosY"] = PRIVATE_WORK_CHANNEL_POS
    elif options.preliminary:
        config["channelPosX"], config["channelPosY"] = PRELIMINARY_CHANNEL_POS
    else:
        config["channelPosX"], config["channelPosY"] = CHANNEL_POS
    config["channelSize"] = CHANNEL_SIZE
    if options.private_work and not options.draw_legends:
        CMS.SetCmsText("")
        config["channelPosX"], config["channelPosY"] = PRIVATE_WORK_GRID_CHANNEL_POS
        config["channelAlign"] = 22
        config["channelSize"] = PRIVATE_WORK_GRID_CHANNEL_SIZE
    if "1E" in channel and "xTitle" in config:
        # One electron per event, so no ordering index on the axis.
        config["xTitle"] = config["xTitle"].replace("(e1)", "(e)")
    if "1Mu" in channel and "xTitle" in config:
        # Likewise one muon per event.
        config["xTitle"] = config["xTitle"].replace("(#mu1)", "(#mu)")
    # Control regions get the extra headroom in every thesis plot, not only the
    # Z-candidate mass: their captions are the longest, and the falling pT spectra
    # peak in the first bin, right under them.
    if options.private_work and not channel.startswith("SR") and histkey != "ZCand/mass":
        config["yHeadroom"] = options.y_headroom * CR_Y_HEADROOM_SCALE
    if options.private_work and histkey.endswith("/eta"):
        config["signalLegend"] = PRIVATE_WORK_ETA_SIGNAL_LEGEND
        config["yHeadroom"] = options.y_headroom * PRIVATE_WORK_ETA_HEADROOM_SCALE
    return config


def build_output_path(channel, histkey, options):
    suffix = PRELIMINARY_SUFFIX if options.preliminary else ""
    name = f"{histkey.replace('/', '_')}{suffix}.pdf"
    if not options.conv_sf and not options.wz_sf:
        raise ValueError("draw one reweighting off at a time")
    variant = "Central" if options.conv_sf else "NoConvSF"
    if not options.wz_sf:
        variant = "NoWZSF"
    if options.private_work:
        if variant != "Central":
            return options.output_root / options.era / channel / variant / name
        return options.output_root / options.era / channel / name
    return options.output_root / options.era / channel / variant / name


def build_base_edges(xmin, xmax, base_width):
    edges = []
    value = xmin
    while value < xmax:
        edges.append(round(value, 6))
        value += base_width
    if not edges or edges[-1] != xmax:
        edges.append(round(xmax, 6))
    return edges


def build_adaptive_edges(total_bkg, xmin, xmax, min_bkg, max_width, base_width):
    base_edges = build_base_edges(xmin, xmax, base_width)
    base_hist = total_bkg.Rebin(len(base_edges) - 1, f"{total_bkg.GetName()}_adaptive_base", array("d", base_edges))

    adaptive_edges = [base_edges[0]]
    bin_start = base_edges[0]
    content_sum = 0.0

    for ibin in range(1, base_hist.GetNbinsX() + 1):
        content_sum += base_hist.GetBinContent(ibin)
        high_edge = base_hist.GetXaxis().GetBinUpEdge(ibin)
        width = high_edge - bin_start
        is_last = ibin == base_hist.GetNbinsX()

        if content_sum >= min_bkg or width >= max_width or is_last:
            adaptive_edges.append(round(high_edge, 6))
            bin_start = high_edge
            content_sum = 0.0

    if len(adaptive_edges) >= 3:
        last_content = 0.0
        last_low = adaptive_edges[-2]
        last_high = adaptive_edges[-1]
        for ibin in range(1, base_hist.GetNbinsX() + 1):
            low_edge = base_hist.GetXaxis().GetBinLowEdge(ibin)
            high_edge = base_hist.GetXaxis().GetBinUpEdge(ibin)
            if low_edge >= last_low and high_edge <= last_high:
                last_content += base_hist.GetBinContent(ibin)

        merged_width = last_high - adaptive_edges[-3]
        if last_content < min_bkg and merged_width <= max_width:
            adaptive_edges.pop(-2)

    return adaptive_edges


def load_plot_objects(channel, histkey, config, options):
    workdir = options.workdir
    era_list = get_plot_era_list(options.era)
    flag, channel_flag = get_channel_flags(channel)
    kfactors, conv_sf_data, fake_norm = load_common_data(workdir)

    args = SimpleNamespace(
        era=options.era,
        channel=channel,
        histkey=histkey,
        exclude=None,
        noHEMVeto=False,
        blind=options.blind,
        debug=options.debug,
    )
    missing_logger = setup_missing_histogram_logging(args)

    channel_args = SimpleNamespace(channel=channel_flag)
    era_samples, era_systematics = load_era_configs(channel_args, era_list)
    _, mc_categories, mc_list = get_sample_lists(era_samples, ["nonprompt", "conv", "ttX", "diboson", "others"])

    era_data_hists = []
    era_mc_hists = {sample: [] for sample in mc_list}
    era_nonprompt_hists = {sample: [] for sample in mc_categories["nonprompt"]}

    # Accumulated per (era, sample) so each named source stays one nuisance within
    # an era; supplies the uncertainty band instead of stacking per-sample errors.
    total_builder = CorrelatedTotalBuilder("total_background")

    for era in era_list:
        era_data = []
        for sample in era_samples[era]["data"]:
            file_path = build_sknanoutput_path(workdir, channel, flag, era, sample)
            hist_path = f"{channel}/Central/{histkey}"
            hist = load_histogram(file_path, hist_path, era, missing_logger)
            if hist:
                clip_negative_bins(hist)
                era_data.append(hist)
        if era_data:
            era_data_hists.append(sum_histograms(era_data, f"data_{era}"))

        for sample in era_samples[era]["nonprompt"]:
            file_path = build_sknanoutput_path(workdir, channel, flag, era, sample, is_nonprompt=True)
            hist_path = f"{channel}/Central/{histkey}"
            hist = load_histogram(file_path, hist_path, era, missing_logger)
            if hist:
                clip_negative_bins(hist)
                # One fake-rate measurement per era, shared by every data stream, so
                # correlated -- and added alongside the statistical error rather than
                # overwriting it.
                np_unc = fake_norm.get(flag, {}).get(era, 0.30)
                total_builder.add(era, sample, hist,
                                  rate_uncs=[("nonprompt_rate", np_unc, True, False)])
                era_nonprompt_hists[sample].append(hist)

        all_era_samples = (
            era_samples[era]["conv"]
            + era_samples[era]["ttX"]
            + era_samples[era]["diboson"]
            + era_samples[era]["others"]
        )
        era_systs = era_systematics[era]
        if not options.wz_sf:
            era_systs = {k: v for k, v in era_systs.items() if k != "WZNjetsSF"}
        for sample in all_era_samples:
            no_wzsf = not options.wz_sf and "WZTo3LNu" in sample and get_run_period(era) == "Run3"
            file_path = build_sknanoutput_path(workdir, channel, flag, era, sample, run_syst=True,
                                               no_wzsf=no_wzsf)
            hist_path = f"{channel}/Central/{histkey}"
            hist = load_histogram(file_path, hist_path, era, missing_logger)
            if hist:
                clip_negative_bins(hist)
                variations = load_systematic_variations(file_path, channel, histkey,
                                                        era_systs, era,
                                                        missing_logger, clip=True)

                # Scale central and variations together, K-factor before ConvSF
                kfactor, xsec_rel_unc = get_kfactor_info(sample, get_run_period(era), kfactors)
                scale_with_variations(hist, variations, kfactor)
                conv_scale, conv_rel_unc = get_conv_scale_factor(
                    sample, era, era_samples, channel_flag, conv_sf_data,
                    exclude=None if options.conv_sf else "ConvSF")
                scale_with_variations(hist, variations, conv_scale)

                rate_uncs = get_mc_rate_uncertainties(sample, era, era_samples,
                                                      xsec_rel_unc, conv_rel_unc)
                total_builder.add(era, sample, hist, variations=variations,
                                  rate_uncs=rate_uncs)
                era_mc_hists[sample].append(hist)

    data = sum_histograms(era_data_hists, "data_total")
    if data is None:
        raise RuntimeError(f"No valid data histograms found for {histkey} in {channel}")
    data.SetTitle(DATA_LABEL)

    hists = {}
    for sample in mc_categories["nonprompt"]:
        if era_nonprompt_hists[sample]:
            hists[sample] = sum_histograms(era_nonprompt_hists[sample], f"{sample}_total")
    for sample in mc_list:
        if era_mc_hists[sample]:
            hists[sample] = sum_histograms(era_mc_hists[sample], f"{sample}_total")

    if not hists:
        raise RuntimeError(f"No valid MC histograms found for {histkey} in {channel}")

    merged_categories = {cat: None for cat in BKG_ORDER}
    for category, samples in mc_categories.items():
        for sample in samples:
            if sample not in hists:
                continue
            if merged_categories[category] is None:
                merged_categories[category] = hists[sample].Clone(category)
            else:
                merged_categories[category].Add(hists[sample])

    # Keyed by legend label, since ComparisonCanvas labels the stack with the
    # dict keys; colors are collected alongside so they stay aligned with the
    # categories that actually survived.
    bkgs = {}
    config["colors"] = []
    for name in BKG_ORDER:
        if merged_categories.get(name) is None:
            continue
        bkgs[BKG_LABELS[name]] = merged_categories[name]
        config["colors"].append(BKG_COLORS[name])

    return (data, bkgs, load_signals(channel, histkey, flag, era_list, options),
            total_builder.total_hist())


def load_signals(channel, histkey, flag, era_list, options):
    signals = {}
    if channel not in ["SR1E2Mu", "SR3Mu"]:
        return signals

    for signal_mass in options.signals:
        signal_name = f"TTToHcToWAToMuMu-{signal_mass}"
        signal_hist = None

        for era in era_list:
            path = f"{options.workdir}/SKNanoOutput/PromptAnalyzer/{flag}_RunSyst_RunTheoryUnc/{era}/{signal_name}.root"
            if not os.path.exists(path):
                continue
            root_file = ROOT.TFile.Open(path)
            hist = root_file.Get(f"{channel}/Central/{histkey}")
            if not hist:
                root_file.Close()
                continue
            hist.SetDirectory(0)
            hist.Scale(options.signal_scale)
            if signal_hist is None:
                signal_hist = hist.Clone(signal_mass)
                signal_hist.SetDirectory(0)
            else:
                signal_hist.Add(hist)
            root_file.Close()

        if signal_hist:
            signals[format_signal_label(signal_mass)] = signal_hist

    return signals


def apply_adaptive_binning(config, bkgs, options, histkey):
    if not options.adaptive_binning:
        return None
    if histkey == "ZCand/mass":
        return None

    total_bkg = None
    for hist in bkgs.values():
        if total_bkg is None:
            total_bkg = hist.Clone("adaptive_total_bkg")
            total_bkg.SetDirectory(0)
        else:
            total_bkg.Add(hist)

    xmin, xmax = config["xRange"][0], config["xRange"][-1]
    edges = build_adaptive_edges(
        total_bkg,
        xmin,
        xmax,
        options.adaptive_min_bkg,
        options.adaptive_max_width,
        options.adaptive_base_width,
    )
    config["xRange"] = edges
    config.pop("rebin", None)
    return edges


def build_legend_output_path(options, with_signals=True):
    """Signal regions and control regions get their own panel, since only the
    former overlay signals."""
    name = "legend.pdf" if with_signals else "legend_nosignal.pdf"
    return options.output_root / "All" / name


def paper_panel_size(options):
    """Pixel size of one paper plot, so the legend panel matches it exactly.

    Taken from a throwaway canvas built the same way ComparisonCanvas builds
    its own, rather than from hardcoded numbers that would silently drift if
    cmsstyle changed its reference dimensions.
    """
    if options.blind:
        probe = CMS.cmsCanvas("panel_size_probe", 0., 1., 0., 1., "", "",
                              square=True, iPos=11, extraSpace=0)
    else:
        probe = CMS.cmsDiCanvas("panel_size_probe", 0., 1., 0., 1., 0., 1., "", "", "",
                                square=True, iPos=11, extraSpace=0)
    size = (probe.GetWindowWidth(), probe.GetWindowHeight())
    probe.Close()
    return size


def build_legend_proxies(options, prefix="legend"):
    """Dummy objects styled like the drawn ones, plus their legend entries.

    Returns (background_entries, signal_entries, proxies); the caller must keep
    `proxies` alive until the canvas is written, since TLegend does not own them.
    The prefix keeps the ROOT names unique when several panels are built in one
    process.
    """
    proxies = []

    def new_proxy(suffix):
        hist = ROOT.TH1F(f"{prefix}_{suffix}", "", 1, 0., 1.)
        hist.SetDirectory(0)
        hist.SetStats(0)
        proxies.append(hist)
        return hist

    data = new_proxy("data")
    data.SetMarkerStyle(ROOT.kFullCircle)
    data.SetMarkerSize(1.0)
    data.SetMarkerColor(ROOT.kBlack)
    data.SetLineColor(ROOT.kBlack)
    bkg_entries = [(data, DATA_LABEL, "PE")]

    # Same order as the stacked legend: top of the stack listed first.
    for name in reversed(BKG_ORDER):
        proxy = new_proxy(name)
        proxy.SetFillColor(BKG_COLORS[name])
        proxy.SetLineColor(BKG_COLORS[name])
        proxy.SetFillStyle(1001)
        bkg_entries.append((proxy, BKG_LABELS[name], "F"))

    syst = new_proxy("syst")
    syst.SetFillStyle(SYST_FILL_STYLE)
    syst.SetFillColor(SYST_FILL_COLOR)
    syst.SetLineWidth(0)
    syst.SetMarkerSize(0)
    bkg_entries.append((syst, SYST_LABEL, " FE2"))

    signal_entries = []
    for idx, signal_mass in enumerate(options.signals):
        color = ROOT.TColor.GetColor(options.signal_colors[idx % len(options.signal_colors)])
        proxy = new_proxy(f"signal_{signal_mass}")
        proxy.SetLineColor(color)
        proxy.SetLineWidth(SIGNAL_LINE_WIDTH)
        proxy.SetMarkerSize(0)
        # Signals are drawn as bare outlines, so the legend shows a line.
        signal_entries.append((proxy, format_signal_label(signal_mass), "L"))

    return bkg_entries, signal_entries, proxies


def render_paper_legend(options, with_signals=True):
    """Write the shared legend as its own panel, sized like a paper plot."""
    width, height = paper_panel_size(options)
    name = "paper_legend" if with_signals else "paper_legend_nosignal"
    canvas = ROOT.TCanvas(name, name, 50, 50, width, height)
    canvas.SetFillColor(0)
    canvas.SetBorderMode(0)
    canvas.SetFrameFillStyle(0)
    canvas.SetFrameBorderMode(0)
    canvas.cd()

    bkg_entries, signal_entries, proxies = build_legend_proxies(options, prefix=name)
    if not with_signals:
        signal_entries = []
    text_size = options.legend_panel_text_size
    row = text_size * LEGEND_PANEL_ROW_SPACING

    # Each block is centred on the panel's midline, which leaves the shorter
    # signal column sitting in the middle of the background one.
    def block_y(n_entries):
        height = row * n_entries
        return 0.5 - 0.5 * height, 0.5 + 0.5 * height

    if signal_entries:
        total_width = (LEGEND_PANEL_SIGNAL_WIDTH + LEGEND_PANEL_COLUMN_GAP
                       + LEGEND_PANEL_BKG_WIDTH)
        # Backgrounds on the left, signals on the right (CWR, author).
        bkg_x1 = 0.5 * (1.0 - total_width)
        signal_x1 = bkg_x1 + LEGEND_PANEL_BKG_WIDTH + LEGEND_PANEL_COLUMN_GAP
    else:
        # Nothing to sit beside, so the single column is centred instead.
        bkg_x1 = 0.5 * (1.0 - LEGEND_PANEL_BKG_WIDTH)

    legends = []
    if signal_entries:
        # The header occupies a row of its own, so the box has to be sized for
        # one more than the number of entries or TLegend squeezes them all.
        y1, y2 = block_y(len(signal_entries) + 1)
        signal_leg = CMS.cmsLeg(signal_x1, y1, signal_x1 + LEGEND_PANEL_SIGNAL_WIDTH, y2,
                                textSize=text_size)
        signal_leg.SetHeader(SIGNAL_LEGEND_HEADER, "")
        signal_leg.SetMargin(LEGEND_PANEL_SIGNAL_MARGIN)
        CMS.addToLegend(signal_leg, *signal_entries)
        legends.append(signal_leg)

    y1, y2 = block_y(len(bkg_entries))
    bkg_leg = CMS.cmsLeg(bkg_x1, y1, bkg_x1 + LEGEND_PANEL_BKG_WIDTH, y2, textSize=text_size)
    bkg_leg.SetMargin(LEGEND_PANEL_BKG_MARGIN)
    CMS.addToLegend(bkg_leg, *bkg_entries)
    legends.append(bkg_leg)

    canvas.Update()
    output_path = build_legend_output_path(options, with_signals)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.SaveAs(str(output_path))
    canvas.Close()
    del proxies, legends
    return output_path


def set_integer_x_axis(canvas, config):
    """One tick per integer, with no minor ticks and no re-optimisation by ROOT,
    on every pad that carries the x axis."""
    xmin, xmax = config["xRange"][0], config["xRange"][-1]
    pads = [canvas] if config.get("no_ratio") else [canvas.cd(1), canvas.cd(2)]
    for pad in pads:
        # RedrawAxis leaves "hframe_copy" frames in the pad, and they draw the
        # axis too, so every frame gets the divisions.
        for obj in pad.GetListOfPrimitives():
            if obj.InheritsFrom("TH1") and obj.GetName().startswith("hframe"):
                obj.GetXaxis().SetNdivisions(int(xmax - xmin), False)
        pad.Modified()
        pad.Update()


def private_work_bin_width(histkey):
    """Target bin width of a thesis plot, or None to keep histkeys.json's rebin."""
    for pattern, width in PRIVATE_WORK_BIN_WIDTHS:
        if pattern.match(histkey):
            return width
    return None


def set_rebin_to_width(config, hist, width):
    """Rebin factor that turns the filled binning of `hist` into `width`."""
    axis = hist.GetXaxis()
    native = (axis.GetXmax() - axis.GetXmin()) / axis.GetNbins()
    factor = round(width / native)
    if factor < 1 or abs(factor * native - width) > 1e-6 * width:
        raise ValueError(f"{hist.GetName()}: bin width {width} is not a multiple of "
                         f"the filled {native:g}")
    if hist.GetNbinsX() % factor:
        raise ValueError(f"{hist.GetName()}: {hist.GetNbinsX()} bins do not split into {factor}s")
    config["rebin"] = factor


def data_inclusive_y_range(data, total, config, signals=None):
    """[0, headroom x the tallest of prediction (+ its error), data (+ its
    error) and any signal], over the displayed x range only, on the binning that
    is drawn (ComparisonCanvas applies the config's rebin later, so it is applied
    to copies here)."""
    xmin, xmax = config["xRange"]
    y_max = 0.0
    for hist in (data, total, *(signals or {}).values()):
        hist = hist.Clone(f"{hist.GetName()}_yrange")
        hist.SetDirectory(0)
        if config.get("rebin"):
            hist.Rebin(config["rebin"])
        axis = hist.GetXaxis()
        first = max(1, axis.FindFixBin(xmin + 1e-9))
        last = min(hist.GetNbinsX(), axis.FindFixBin(xmax - 1e-9))
        y_max = max(y_max, *(hist.GetBinContent(i) + hist.GetBinError(i)
                             for i in range(first, last + 1)))
    if y_max <= 0:
        raise RuntimeError("empty control-region plot")
    return [0.0, y_max * config["yHeadroom"]]


def set_bin_width_y_title(config, data):
    """Paper mass plots have fixed bins, so the y axis states the bin width
    ("Events / 2 GeV"), as the CMS publication guidelines ask (CWR, Greg)."""
    axis = data.GetXaxis()
    widths = {round(axis.GetBinWidth(i), 6) for i in range(1, axis.GetNbins() + 1)}
    if len(widths) != 1:
        return
    width = widths.pop() * config.get("rebin", 1)
    config["yTitle"] = f"Events / {width:g} GeV"


def render_paper_plot(channel, histkey, options):
    config = build_config(histkey, channel, options)
    data, bkgs, signals, total_syst = load_plot_objects(channel, histkey, config, options)
    width = private_work_bin_width(histkey) if options.private_work else None
    if width is not None:
        set_rebin_to_width(config, data, width)
    adaptive_edges = apply_adaptive_binning(config, bkgs, options, histkey)
    if not options.private_work and not adaptive_edges and histkey.endswith("mass"):
        set_bin_width_y_title(config, data)

    output_path = build_output_path(channel, histkey, options)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ComparisonCanvas sizes the axis on the prediction alone, so a data point
    # above it can reach the caption. Thesis plots therefore count the tallest
    # data bar too: all control-region plots, and the signal-region lepton and
    # jet pT/eta (left-peaked spectra under the caption). The signal-region masses
    # keep the published layout.
    if options.private_work and (not channel.startswith("SR") or width is not None):
        config["yRange"] = data_inclusive_y_range(data, total_syst, config, signals)

    plotter = ComparisonCanvas(data, bkgs, config, total_syst=total_syst)
    plotter.drawPadUp()
    if options.private_work:
        plotter.canv.cd(1)
        CMS.drawText(PRIVATE_WORK_TEXT, posX=PRIVATE_WORK_GRID_LABEL_POS[0],
                     posY=PRIVATE_WORK_GRID_LABEL_POS[1], font=52, align=13,
                     size=PRIVATE_WORK_GRID_LABEL_SIZE)
    if signals:
        plotter.drawSignals(signals)
    plotter.drawPadDown()
    if options.private_work and histkey in PRIVATE_WORK_X_RANGES:
        set_integer_x_axis(plotter.canv, config)
    plotter.canv.SaveAs(str(output_path))

    return output_path, adaptive_edges
