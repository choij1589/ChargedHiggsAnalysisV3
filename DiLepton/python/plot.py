#!/usr/bin/env python
import os
import argparse
import logging
import json
import ROOT
import cmsstyle as CMS
from math import pow, sqrt
from plotter import (ComparisonCanvas, get_era_list, get_CoM_energy, LumiInfo, EnergyInfo,
                     PALETTE_LONG)
from HistoUtils import (setup_missing_histogram_logging, load_histogram,
                        calculate_systematics, sum_histograms, load_era_configs,
                        merge_systematics, get_sample_lists)
ROOT.gROOT.SetBatch(True)

parser = argparse.ArgumentParser()
parser.add_argument("--era", required=True, type=str, help="era")
parser.add_argument("--channel", required=True, type=str, help="channel")
parser.add_argument("--histkey", required=True, type=str, help="histkey")
parser.add_argument("--exclude", default=None, type=str, help="exclude weight")
parser.add_argument("--debug", default=False, action="store_true", help="debug mode")
parser.add_argument("--private-work", default=False, action="store_true", dest="private_work",
                    help="thesis label 'Private work (CMS data)' instead of 'CMS Preliminary'; writes PW/<histkey>.pdf (central only)")
parser.add_argument("--no-legend", default=False, action="store_true", dest="no_legend",
                    help="no legend in the plot; the legend is published as a separate panel (thesis)")
parser.add_argument("--legend-panel", default=False, action="store_true", dest="legend_panel",
                    help="also write the legend alone as <outdir>/legend.pdf, sized like one plot")
parser.add_argument("--logy", default=False, action="store_true",
                    help="log scale on the y axis, so that the small backgrounds are visible")
args = parser.parse_args()
if args.private_work and args.exclude:
    parser.error("--private-work makes central plots only; drop --exclude")
if args.era == "All" and not args.private_work:
    parser.error("--era All (Run2+Run3 combined) is only available with --private-work")

logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

WORKDIR = os.environ['WORKDIR']

# Setup missing histogram logging
missing_logger = setup_missing_histogram_logging(args)

with open("configs/histkeys.json") as f:
    config = json.load(f)[args.histkey]
config["era"] = args.era
if args.channel == "EMU" and "xTitle" in config:
    # One electron and one muon per event, so no ordering index on the axis.
    config["xTitle"] = config["xTitle"].replace("(e1)", "(e)").replace("(#mu1)", "(#mu)")
config["rTitle"] = "Obs. / Pred."
config["systSrc"] = "Stat.+Syst."
# Legend box and text size shared with the TriLepton paper-style figures.
config["legend"] = (0.650, 0.545, 0.970, 0.870)
config["legendTextSize"] = 0.036
config["maxDigits"] = 3
if args.era == "All":
    # Per-energy luminosities, CMS style for multi-energy combinations (as in the
    # TriLepton paper figures): cmsstyle appends the Run3 CoM in parentheses.
    config["CoM"] = f"{EnergyInfo['Run3']:g} TeV"
    config["run_label"] = (f"{LumiInfo['Run2']:g} fb^{{#minus1}} ({EnergyInfo['Run2']:g} TeV) + "
                           f"{LumiInfo['Run3']:g} fb^{{#minus1}}")
else:
    config["CoM"] = get_CoM_energy(args.era)
# Equal-width bins: data points without horizontal bars (ComparisonCanvas
# refuses this for variable-width bins).
config["dataErrorX0"] = True

# Non-approved figures with collision data: "Private work (CMS data)" replaces the
# CMS logo, in the extra-text style (font 52, 0.76 of the logo size). Simulation-only
# figures would say "(CMS simulation)" instead. The luminosity header is kept.
PRIVATE_WORK_TEXT = "Private work (CMS data)"
PW_LABEL_POS = (0.21, 0.87)   # upper pad NDC, top-left of the text
PW_LABEL_SIZE = 0.055
if args.private_work:
    CMS.SetCmsText(PRIVATE_WORK_TEXT, font=52, size=0.75 * 0.76)
    config["extraText"] = ""

#### Configurations
# Get era list for merging
era_list = get_era_list("Run2") + get_era_list("Run3") if args.era == "All" else get_era_list(args.era)

if args.era in ["2016preVFP", "2016postVFP", "2017", "2018", "Run2"]:
    RUN = "Run2"
elif args.era in ["2022", "2022EE", "2023", "2023BPix", "Run3"]:
    RUN = "Run3"
elif args.era == "All":
    RUN = "All"
else:
    raise ValueError(f"Invalid era: {args.era}")

if args.channel == "DIMU":
    FLAG = "RunDiMu"
    config["channel"] = "DiMu"
elif args.channel == "EMU":
    FLAG = "RunEMu"
    config["channel"] = "EMu"
else:
    raise ValueError(f"Invalid channel: {args.channel}")

# Private work: TriLepton-style caption, bold region over the lepton flavours.
PW_CHANNEL_LABELS = {
    "DIMU": ("DiLepton CR", "#mu#mu"),
    "EMU":  ("DiLepton CR", "e#mu"),
}
if args.private_work:
    config["channel"], config["region"] = PW_CHANNEL_LABELS[args.channel]
    config["channelPosY"] = 0.75
    config["channelPosX"] = 0.22
    config["channelSize"] = 0.063   # same as the TriLepton captions
    # Thesis (Final review, 04-FLT-005): no "DiLepton CR" jargon, only the lepton
    # flavours; header "Run 2, 138 fb^-1 (13 TeV)" with a space in the run name.
    config["channel"] = config.pop("region")
    config["channelFont"] = 42
    if args.era in ("Run2", "Run3"):
        config["run_label"] = f"Run {args.era[-1]}, {LumiInfo[args.era]:g} fb^{{#minus1}}"

# Load configurations
ERA_SAMPLES, ERA_SYSTEMATICS = load_era_configs(args, era_list)
DATAPERIODs, MC_CATEGORIES, MCList = get_sample_lists(ERA_SAMPLES, ["W", "Z", "TT", "ST", "VV"])
SYSTs = merge_systematics(ERA_SYSTEMATICS)

# Unpack MC categories for backward compatibility
W, Z, TT, ST, VV = MC_CATEGORIES["W"], MC_CATEGORIES["Z"], MC_CATEGORIES["TT"], MC_CATEGORIES["ST"], MC_CATEGORIES["VV"]

histname = args.histkey.replace('/', '_')
if args.private_work:
    OUTPUTPATH = f"{WORKDIR}/DiLepton/plots/PW/{args.era}/{args.channel}/{histname}.pdf"
elif args.exclude:
    OUTPUTPATH = f"{WORKDIR}/DiLepton/plots/{args.era}/{args.channel}/No{args.exclude}/{histname}.png"
else:
    OUTPUTPATH = f"{WORKDIR}/DiLepton/plots/{args.era}/{args.channel}/Central/{histname}.png"

os.makedirs(os.path.dirname(OUTPUTPATH), exist_ok=True)


#### Get Histograms
# Step 1: Load histograms from each era
era_data_hists = []
era_mc_hists = {sample: [] for sample in MCList}
eras_with_data = []
eras_without_data = []

for era in era_list:
    # Load data for this era
    era_data = []
    for sample in ERA_SAMPLES[era]["data"]:
        file_path = f"{WORKDIR}/SKNanoOutput/DiLepton/{FLAG}_RunSyst/{era}/{sample}.root"
        # Data always uses Central path - systematics only apply to MC
        hist_path = f"{args.channel}/Central/{args.histkey}"
        
        h = load_histogram(file_path, hist_path, era, missing_logger)
        if h:
            era_data.append(h)
    
    # Sum data for this era and track which eras have data
    if era_data:
        era_data_sum = sum_histograms(era_data, f"data_{era}")
        era_data_hists.append(era_data_sum)
        eras_with_data.append(era)
    else:
        eras_without_data.append(era)
    
    # Load MC for this era
    all_era_samples = sum([ERA_SAMPLES[era][cat] for cat in ["W", "Z", "TT", "ST", "VV"]], [])
    for sample in all_era_samples:
        file_path = f"{WORKDIR}/SKNanoOutput/DiLepton/{FLAG}_RunSyst/{era}/{sample}.root"
        hist_path = f"{args.channel}/Central/{args.histkey}"
        if args.exclude:
            hist_path = f"{args.channel}/{args.exclude}_NotImplemented/{args.histkey}"
        
        h = load_histogram(file_path, hist_path, era, missing_logger)
        if h:
            h = calculate_systematics(h, ERA_SYSTEMATICS[era], file_path, args, era, missing_logger)
            era_mc_hists[sample].append(h)

# Step 2: Sum histograms across eras

data = sum_histograms(era_data_hists, "data_total")
if data:
    data.SetTitle("Data")
HISTs = {}
for sample in MCList:
    if era_mc_hists[sample]:
        HISTs[sample] = sum_histograms(era_mc_hists[sample], f"{sample}_total")

# Check if we have any valid data (only after processing all eras)
if data is None:
    logging.error(f"No valid data histograms found for {args.histkey} in any of the eras: {era_list}")
    logging.error("Cannot proceed with plotting without data. Exiting...")
    exit(1)
else:
    # Report which eras contributed data
    if eras_without_data:
        logging.warning(f"Data for {args.histkey} completely missing in eras: {eras_without_data}")

# Check the final MC histograms
valid_mc_samples = 0
for sample in MCList:
    if sample in HISTs and HISTs[sample] is not None:
        valid_mc_samples += 1
    else:
        logging.warning(f"No histograms found for sample {sample}")

# Check if we have at least some MC samples
if valid_mc_samples == 0:
    logging.error("No valid MC histograms found for any sample!")
    logging.error("Cannot proceed with plotting without any MC. Exiting...")
    exit(1)

#### merge background
def add_hist(name, hist, histDict):
    # content of dictionary should be initialized as "None"
    if not histDict[name]:
        histDict[name] = hist.Clone(name)
    else:
        histDict[name].Add(hist)

temp_dict = { "W": None, "Z": None, "TT": None, "ST": None, "VV": None }
for sample in W:
    if not sample in HISTs.keys(): continue
    add_hist("W", HISTs[sample], temp_dict)
for sample in Z:
    if not sample in HISTs.keys(): continue
    add_hist("Z", HISTs[sample], temp_dict)
for sample in TT:
    if not sample in HISTs.keys(): continue
    add_hist("TT", HISTs[sample], temp_dict)
for sample in VV:
    if not sample in HISTs.keys(): continue
    add_hist("VV", HISTs[sample], temp_dict)
for sample in ST:
    if not sample in HISTs.keys(): continue
    add_hist("ST", HISTs[sample], temp_dict)

# Fixed stack order (bottom to top) and colours, mirroring the TriLepton figures:
# the dominant background (Drell-Yan / Nonprompt) on top in blue, top quark pairs
# (ttbar / ttX) in red, Diboson in orange, the two small ones in grey and purple.
BKG_ORDER = ["ST", "W", "VV", "TT", "Z"]
BKG_COLORS = {
    "Z": PALETTE_LONG[0],
    "VV": PALETTE_LONG[1],
    "TT": PALETTE_LONG[2],
    "W": PALETTE_LONG[3],
    "ST": PALETTE_LONG[4],
}
BKG_LABELS = {"W": "W+jets", "VV": "Diboson", "ST": "Single t", "TT": "t#bar{t}", "Z": "Drell-Yan"}
# Keyed by legend label, with colours collected alongside so they stay aligned
# with the categories that actually survived.
BKGs = {}
config["colors"] = []
for name in BKG_ORDER:
    if temp_dict[name] is None:
        continue
    BKGs[BKG_LABELS[name]] = temp_dict[name]
    config["colors"].append(BKG_COLORS[name])

if args.private_work:
    # y axis title with the bin width after rebinning (thesis, 04-FLT-005)
    width = data.GetXaxis().GetBinWidth(1) * config.get("rebin", 1)
    xtitle = config.get("xTitle", "")
    if xtitle.startswith("N_{"):
        config["yTitle"] = "Events"
    elif xtitle.endswith("[GeV]"):
        config["yTitle"] = f"Events / {width:g} GeV"
    else:
        config["yTitle"] = f"Events / {width:g}"

if args.logy:
    config["logy"] = True
    # Floor at half the smallest positive bin of the lowest stacked background,
    # so that every background is visible, and ceiling such that the tallest
    # bin sits at two thirds of the log range, leaving room for the labels.
    def in_range_contents(hist):
        lo, hi = config.get("xRange", [None, None])[0], config.get("xRange", [None, None])[-1]
        for ibin in range(1, hist.GetNbinsX() + 1):
            center = hist.GetBinCenter(ibin)
            if lo is not None and not (lo <= center <= hi):
                continue
            yield hist.GetBinContent(ibin)
    bottom = BKGs[next(iter(BKGs))]
    total = sum_histograms(list(BKGs.values()), "total_for_range")
    positive = [c for c in in_range_contents(bottom) if c > 0]
    ymin = max(0.5 * min(positive), 1e-1) if positive else 1e-1
    ymax_data = max(max(in_range_contents(total)), max(in_range_contents(data)))
    ymax_data *= config.get("rebin", 1)
    ymax = ymin * pow(ymax_data / ymin, 1.5)
    config["yRange"] = [ymin, ymax]
if args.no_legend or args.legend_panel:
    # The legend is shown once, in its own panel of the figure grid, and the
    # channel label takes its place in the upper right corner.
    config["drawLegend"] = False
    config["channelPosX"] = 0.80
    config["channelPosY"] = 0.80
    config["channelAlign"] = 22
    # Larger labels, since the plots are shown three to a row in the thesis.
    config["channelSize"] = 0.080
    # cmsstyle puts its label 3.5% of the frame from the corner, on the axis
    # ticks, so the "Private work" label is drawn here instead, further in.
    if args.private_work:
        CMS.SetCmsText("")
    # The x axis title is lowered clear of the tick labels, as in the paper.
    config["xTitleOffset"] = 1.05

plotter = ComparisonCanvas(data, BKGs, config)
if args.logy:
    # ComparisonCanvas sets the log-scale y range but leaves the pad linear.
    plotter.canv.cd(1).SetLogy()
plotter.drawPadUp()
if (args.no_legend or args.legend_panel) and args.private_work:
    plotter.canv.cd(1)
    CMS.drawText(PRIVATE_WORK_TEXT, posX=PW_LABEL_POS[0], posY=PW_LABEL_POS[1],
                 font=52, align=13, size=PW_LABEL_SIZE)
plotter.drawPadDown()
plotter.canv.SaveAs(OUTPUTPATH)

if args.legend_panel:
    # The plot's own legend, with the same entries and styles, drawn alone on a
    # canvas of the same size so that it fills one cell of the figure grid.
    LEGEND_TEXT_SIZE = 0.055
    LEGEND_ROW_SPACING = 1.55
    width, height = plotter.canv.GetWindowWidth(), plotter.canv.GetWindowHeight()
    lcanv = ROOT.TCanvas("legend_panel", "legend_panel", 50, 50, width, height)
    lcanv.SetFillColor(0)
    lcanv.SetBorderMode(0)
    lcanv.cd()
    entries = [(e.GetObject(), e.GetLabel(), e.GetOption())
               for e in plotter.leg.GetListOfPrimitives()]
    half = 0.5 * LEGEND_TEXT_SIZE * LEGEND_ROW_SPACING * len(entries)
    leg = ROOT.TLegend(0.25, 0.5 - half, 0.80, 0.5 + half)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextFont(42)
    leg.SetTextSize(LEGEND_TEXT_SIZE)
    leg.SetMargin(0.30)
    for obj, label, option in entries:
        leg.AddEntry(obj, label, option)
    leg.Draw()
    lcanv.Update()
    logging.debug(f"legend panel {lcanv.GetWw()}x{lcanv.GetWh()}, NDC y {leg.GetY1NDC():.3f}-{leg.GetY2NDC():.3f}, rows {leg.GetNRows()}")
    lcanv.SaveAs(os.path.join(os.path.dirname(OUTPUTPATH), "legend.pdf"))
