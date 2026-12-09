import os
import json
import ROOT
import cmsstyle as CMS
from array import array
from HistoUtils import calculate_chi2
CMS.setCMSStyle()

# Load luminosity configuration from JSON
_LUMI_JSON_PATH = os.path.join(os.path.dirname(__file__), "..", "Data", "Luminosity.json")
with open(_LUMI_JSON_PATH, "r") as f:
    _LUMI_CONFIG = json.load(f)

# Keys that describe the period itself rather than one of its eras. Anything
# non-numeric (e.g. the "note" strings) is metadata too, so filter on the value.
_NON_ERA_KEYS = ("combined", "energy_TeV")


def _era_lumis(period):
    return {era: lumi for era, lumi in _LUMI_CONFIG[period].items()
            if era not in _NON_ERA_KEYS and isinstance(lumi, (int, float))}


# Build LumiInfo dictionary for backward compatibility
LumiInfo = {}  # /fb
LumiInfo.update(_era_lumis("Run2"))
LumiInfo.update(_era_lumis("Run3"))
LumiInfo["Run2"] = _LUMI_CONFIG["Run2"]["combined"]
LumiInfo["Run3"] = _LUMI_CONFIG["Run3"]["combined"]
LumiInfo["All"] = _LUMI_CONFIG["All"]["combined"]

# Un-rounded per-period sums. LumiInfo carries the rounded display values that
# CMS quotes for a single period (Run2 -> 138, from 137.6). Figures that print
# the periods side by side ("137.6 fb^-1 (13 TeV) + 62.4 fb^-1 (13.6 TeV)")
# need the exact sums so the two terms add up to the combined total.
LumiInfoExact = {
    period: sum(_era_lumis(period).values())
    for period in ("Run2", "Run3")
}
LumiInfoExact["All"] = LumiInfoExact["Run2"] + LumiInfoExact["Run3"]

# Energy info from JSON
EnergyInfo = {
    "Run2": _LUMI_CONFIG["Run2"]["energy_TeV"],
    "Run3": _LUMI_CONFIG["Run3"]["energy_TeV"],
}
PALETTE = [
    ROOT.TColor.GetColor("#5790fc"),
    ROOT.TColor.GetColor("#f89c20"),
    ROOT.TColor.GetColor("#e42536"),
    ROOT.TColor.GetColor("#964a8b"),
    ROOT.TColor.GetColor("#9c9ca1"),
    ROOT.TColor.GetColor("#7a21dd")
]
PALETTE_LONG = [
    ROOT.TColor.GetColor("#3f90da"),
    ROOT.TColor.GetColor("#ffa90e"),
    ROOT.TColor.GetColor("#bd1f01"),
    ROOT.TColor.GetColor("#94a4a2"),
    ROOT.TColor.GetColor("#832db6"),
    ROOT.TColor.GetColor("#a96b59"),
    ROOT.TColor.GetColor("#e76300"),
    ROOT.TColor.GetColor("#b9ac70"),
    ROOT.TColor.GetColor("#717581"),
    ROOT.TColor.GetColor("#92dadd")
]

def get_era_list(era):
    """Convert Run2/Run3 to list of individual eras"""
    if era == "Run2":
        return ["2016preVFP", "2016postVFP", "2017", "2018"]
    elif era == "Run3":
        return ["2022", "2022EE", "2023", "2023BPix"]
    else:
        return [era]

def get_datastream(era):
    """Get appropriate datastream name for era"""
    if era in ["2016preVFP", "2016postVFP", "2017", "2018", "Run2"]:
        return "SingleMuon"
    elif era in ["2022", "2022EE", "2023", "2023BPix", "Run3"]:
        return "Muon"
    else:
        raise ValueError(f"Unknown era: {era}")

def get_CoM_energy(era):
    """Get center-of-mass energy for era"""
    if era in ["2016preVFP", "2016postVFP", "2017", "2018", "Run2"]:
        return EnergyInfo["Run2"]
    elif era in ["2022", "2022EE", "2023", "2023BPix", "Run3"]:
        return EnergyInfo["Run3"]
    else:
        raise ValueError(f"Unknown era: {era}")

def configure_cms_label(config):
    """Take the CMS block over from cmsstyle when the figure places it itself.

    cmsstyle hardcodes the in-frame offsets of "CMS"/"Preliminary" at 3.5% of the
    frame from its top-left corner, which at paper panel sizes puts the text right
    on the axis ticks. When the config supplies cmsPosX/cmsPosY, cmsstyle is told
    to draw neither string and draw_cms_label() draws the block instead.

    Must be called immediately BEFORE the canvas is created, since that is what
    triggers cmsstyle's CMS_lumi(). Returns the state to hand to draw_cms_label()
    and restore_cms_label(), or None when the figure wants cmsstyle's own block.
    """
    if "cmsPosX" not in config and "cmsPosY" not in config:
        return None

    state = {
        "cmsText": config.get("cmsText", "CMS"),
        "extraText": config.get("extraText", "Preliminary"),
        "posX": config.get("cmsPosX", 0.20),
        "posY": config.get("cmsPosY", 0.86),
        "size": config.get("cmsLabelSize", 0.06),
    }
    CMS.SetCmsText("")
    CMS.SetExtraText("")
    return state


def restore_cms_label(state):
    """Put cmsstyle's globals back, so the override cannot leak into the next
    canvas built in the same process."""
    if state is None:
        return
    CMS.SetCmsText("CMS")
    CMS.SetExtraText(state["extraText"])


def draw_cms_label(state):
    """Draw the CMS block at the configured position, top-left aligned like
    cmsstyle's in-frame variant."""
    if state is None:
        return
    size = state["size"]
    CMS.drawText(state["cmsText"], posX=state["posX"], posY=state["posY"],
                 font=61, align=13, size=size)
    if state["extraText"]:
        # Same relative offset and size ratio cmsstyle uses between the two.
        CMS.drawText(state["extraText"], posX=state["posX"],
                     posY=state["posY"] - 1.2 * size,
                     font=52, align=13, size=0.76 * size)


# cmsstyle right-aligns the luminosity header on the ADVANCE width, and the
# header ends in ")", whose right side bearing leaves the INK about a fifth of a
# glyph height short of the anchor. Pushing the anchor out by that puts the ink,
# not the advance, on the axis.
LUMI_RIGHT_BEARING = 0.20


def reanchor_lumi_header(pad, canvas_width, canvas_height,
                         bearing=LUMI_RIGHT_BEARING):
    """Re-align the luminosity header to the pad's CURRENT right margin.

    cmsstyle's CMS_lumi() runs while the canvas is built, so a figure that
    changes its margins or shape afterwards leaves the header anchored to the
    margin cmsstyle saw. The header is the pad's only right-aligned (align 31)
    TLatex, which is what identifies it here.
    """
    for primitive in pad.GetListOfPrimitives():
        if isinstance(primitive, ROOT.TLatex) and primitive.GetTextAlign() == 31:
            # Text size is a fraction of PAD height; SetX wants a fraction of
            # CANVAS width, so the bearing is converted between the two.
            text_height = primitive.GetTextSize() * pad.GetHNDC()
            shift = bearing * text_height * canvas_height / canvas_width
            primitive.SetX(1.0 - pad.GetRightMargin() + shift)


class BaseCanvas():
    """
    Base class for all canvas types with common configuration handling and utilities.

    This class provides:
    - Config management with defaults via config.get()
    - Palette selection (standard vs long)
    - Binning operations (fixed-width and variable)
    - Overflow handling
    - Axis range extraction
    - CMS style configuration
    - Legend creation
    - Channel text drawing
    - Normalization utilities
    """

    def __init__(self):
        """Base initialization - subclasses should call super().__init__()"""
        pass

    def _select_palette(self, num_hists, config=None):
        """
        Select appropriate color palette based on number of histograms.

        If config contains 'colors' key with a list, use that instead of defaults.

        Args:
            num_hists (int): Number of histograms to display
            config (dict, optional): Configuration dictionary that may contain 'colors'

        Returns:
            list: List of ROOT color codes
        """
        if config is not None and 'colors' in config:
            return config['colors'][:num_hists]

        if num_hists > 6:
            return PALETTE_LONG[:num_hists]
        else:
            return PALETTE[:num_hists]

    def _apply_binning(self, hists, config):
        """
        Apply binning (fixed or variable) to histograms.

        Args:
            hists: Either a single histogram or dict of histograms
            config (dict): Configuration dictionary

        Returns:
            Same type as input (single hist or dict) with binning applied
        """
        is_dict = isinstance(hists, dict)
        hist_list = hists if not is_dict else hists.values()

        if "rebin" in config.keys():
            # Fixed-width rebinning
            for hist in (hist_list if is_dict else [hists]):
                hist.Rebin(config["rebin"])
            return hists
        elif len(config.get("xRange", [])) > 2:
            # Variable binning
            bins = array('d', config["xRange"])
            nbins = len(bins) - 1

            if is_dict:
                rebinned = {}
                for name, hist in hists.items():
                    rebinned[name] = hist.Rebin(nbins, hist.GetName()+"_rebin", bins)
                return rebinned
            else:
                return hists.Rebin(nbins, hists.GetName()+"_rebin", bins)
        else:
            # No rebinning
            return hists

    def _get_axis_range(self, config, hist=None):
        """
        Extract x-axis range from config, handling both simple and variable binning.

        Args:
            config (dict): Configuration dictionary
            hist (TH1, optional): Histogram to get default range from

        Returns:
            tuple: (xmin, xmax)
        """
        if hist is not None:
            default_range = [hist.GetXaxis().GetXmin(), hist.GetXaxis().GetXmax()]
        else:
            default_range = [0, 100]

        xRange = config.get("xRange", default_range)
        return xRange[0], xRange[-1]  # First and last elements

    def _set_overflow(self, hist, config):
        """
        Handle overflow bins by accumulating them into the last visible bin.
        Only applies to asymmetric ranges where abs(xmin) != abs(xmax).

        Args:
            hist (TH1): Histogram to process
            config (dict): Configuration dictionary with xRange
        """
        if not config.get("overflow", False):
            return

        xRange = config.get("xRange", [])
        if len(xRange) < 2:
            return

        xmin, xmax = xRange[0], xRange[-1]

        # Only apply overflow to asymmetric ranges
        if abs(xmin) == abs(xmax):
            return

        last_bin = hist.FindBin(xmax) - 1
        overflow, overflow_err2 = 0., 0.
        for idx in range(last_bin, hist.GetNbinsX()+1):
            overflow += hist.GetBinContent(idx)
            overflow_err2 += hist.GetBinError(idx)**2
        hist.SetBinContent(last_bin, hist.GetBinContent(last_bin) + overflow)
        hist.SetBinError(last_bin, ROOT.TMath.Sqrt(hist.GetBinError(last_bin)**2 + overflow_err2))

    def _configure_cms_style(self, config):
        """
        Configure CMS style parameters (energy, lumi, extra text).

        Args:
            config (dict): Configuration dictionary

        Returns:
            tuple: (lumiInfo, run) for canvas creation
        """
        if "run_label" in config:
            lumiInfo = None
            run = config["run_label"]
        elif config.get("prescaled", False):
            lumiInfo = None
            run = f"{config['era']}, Prescaled"
        else:
            lumiInfo = LumiInfo[config["era"]]
            run = config["era"]

        com = config["CoM"] if "CoM" in config else get_CoM_energy(config["era"])
        # String CoM (e.g. "13/13.6" for Run2+Run3 combined) must be passed as unit
        if isinstance(com, str):
            unit = com if com.endswith("TeV") else f"{com} TeV"
            CMS.SetEnergy(0, unit=unit)
        else:
            CMS.SetEnergy(com)
        CMS.SetLumi(lumiInfo, run=run)

        return lumiInfo, run

    def _configure_cms_label(self, config):
        """Take the CMS block over from cmsstyle when the figure places it itself."""
        self._cms_label = configure_cms_label(config)

    def _restore_cms_label(self):
        """Put cmsstyle's globals back, so the override cannot leak into the next
        canvas built in the same process."""
        restore_cms_label(getattr(self, "_cms_label", None))

    def _draw_cms_label(self):
        """Draw the CMS block at the config's position."""
        draw_cms_label(getattr(self, "_cms_label", None))

    def _make_legend(self, coords, textSize, columns=None, draw=True):
        """
        Build a CMS-style legend.

        With draw=False the legend is created but never attached to the pad, so
        entries can still be collected while nothing is shown -- used by figures
        whose legend is published as a separate panel.

        Args:
            coords (tuple): (x1, y1, x2, y2) in NDC
            textSize (float): Legend text size
            columns (int, optional): Number of legend columns
            draw (bool): Whether to draw the legend on the current pad

        Returns:
            TLegend: Configured legend object
        """
        if draw:
            return CMS.cmsLeg(*coords, textSize=textSize, columns=columns)

        leg = ROOT.TLegend(*coords, "", "brNDC")
        leg.SetTextSize(textSize)
        leg.SetTextFont(42)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)
        leg.SetFillColor(0)
        if columns:
            leg.SetNColumns(columns)
        return leg

    def _create_legend(self, config):
        """
        Create CMS legend with default or custom parameters.

        Args:
            config (dict): Configuration dictionary

        Returns:
            TLegend: Configured legend object
        """
        textSize = config.get("legendTextSize", 0.04)
        columns = config.get("legendColumns", 1)
        coords = config.get("legend") or (0.7, 0.89 - 0.05 * 7, 0.99, 0.89)
        return self._make_legend(coords, textSize, columns=columns,
                                 draw=config.get("drawLegend", True))

    def _draw_channel_text(self, config):
        """
        Draw channel identification text on the canvas.

        Args:
            config (dict): Configuration dictionary
        """
        if "channel" not in config.keys():
            return

        posX = config.get("channelPosX", 0.2)
        posY = config.get("channelPosY", 0.7)
        font = config.get("channelFont", 62)
        align = config.get("channelAlign", 0)
        size = config.get("channelSize", 0.05)
        CMS.drawText(config['channel'], posX=posX, posY=posY, font=font, align=align, size=size)
        if "region" in config:
            CMS.drawText(config['region'], posX=posX, posY=posY - size, font=42, align=align, size=size)

    def _normalize_histogram(self, hist):
        """
        Normalize histogram to unit area (including overflow/underflow).

        Args:
            hist (TH1): Histogram to normalize
        """
        integral = hist.Integral(0, hist.GetNbinsX()+1)
        if integral > 0:
            hist.Scale(1.0/integral)

    def _get_y_range(self, hists, config):
        """
        Calculate y-axis range based on histogram content and config.

        Args:
            hists: List or dict of histograms
            config (dict): Configuration dictionary

        Returns:
            tuple: (ymin, ymax)
        """
        if config.get("yRange") is not None:
            return config["yRange"]

        hist_list = hists.values() if isinstance(hists, dict) else hists
        minimums = [h.GetMinimum() for h in hist_list]
        maximums = [h.GetMaximum() for h in hist_list]

        if config.get('logy', False):
            ymin = min(minimums) * 0.5
            if not ymin > 0:
                ymin = 1e-3
            ymax = max(maximums) * 100
        else:
            ymin = 0.
            ymax = max(maximums) * 2

        return ymin, ymax


def build_ratio_uncertainty_band(denominator, name=None):
    """Return denominator uncertainty as a ratio band centered at 1."""
    ratio_band = denominator.Clone(name or f"{denominator.GetName()}_ratio_uncertainty")
    ratio_band.SetDirectory(0)
    for ibin in range(1, ratio_band.GetNbinsX() + 1):
        denom = denominator.GetBinContent(ibin)
        if denom > 0:
            ratio_band.SetBinContent(ibin, 1.0)
            ratio_band.SetBinError(ibin, denominator.GetBinError(ibin) / denom)
        else:
            ratio_band.SetBinContent(ibin, 0.0)
            ratio_band.SetBinError(ibin, 0.0)
    return ratio_band


def build_ratio_histogram(numerator, denominator, name=None):
    """Return numerator/denominator with numerator-only bin errors."""
    ratio = numerator.Clone(name or f"{numerator.GetName()}_ratio")
    ratio.SetDirectory(0)
    for ibin in range(1, ratio.GetNbinsX() + 1):
        denom = denominator.GetBinContent(ibin)
        if denom > 0:
            ratio.SetBinContent(ibin, numerator.GetBinContent(ibin) / denom)
            ratio.SetBinError(ibin, numerator.GetBinError(ibin) / denom)
        else:
            ratio.SetBinContent(ibin, 0.0)
            ratio.SetBinError(ibin, 0.0)
    return ratio


class ComparisonCanvas(BaseCanvas):
    def __init__(self, incl, hists, config, total_syst=None):
        """
        Args:
            incl: Inclusive (data) histogram, drawn on top
            hists: Dict of histograms to stack
            total_syst: Optional histogram supplying the uncertainty band's bin
                errors. Stacking the inputs adds their bin errors in quadrature,
                which treats each systematic as independent per process; pass a
                histogram built with HistoUtils.CorrelatedTotalBuilder to keep
                shared sources correlated. Only the bin errors are taken -- the
                bin contents still come from the stack, so the band cannot drift
                away from the histograms actually drawn.

                Note that rebinning still merges bin errors in quadrature, which
                understates a source correlated across the merged bins. That
                limitation predates this argument and applies equally to the
                stacked inputs; it only affects rebinned plots, not the yields
                reported by TriLepton/python/sampleBreakdown.py.
        """
        super().__init__()
        self.config = config

        # Store histograms
        self.incl = incl    # Inclusive histogram, will plot on top
        self.hists = hists  # Histograms to be plotted as a stack

        # Select palette based on number of histograms (supports custom colors via config)
        self.palette = self._select_palette(len(self.hists), config)

        # Apply binning (fixed-width or variable)
        self.incl = self._apply_binning(self.incl, config)
        self.hists = self._apply_binning(self.hists, config)
        if total_syst is not None:
            total_syst = self._apply_binning(total_syst, config)

        # Apply overflow handling if requested (NEW FEATURE for ComparisonCanvas)
        self._set_overflow(self.incl, config)
        for hist in self.hists.values():
            self._set_overflow(hist, config)
        if total_syst is not None:
            self._set_overflow(total_syst, config)

        # Create systematics histogram (sum of all backgrounds)
        self.systematics = None
        for hist in self.hists.values():
            if self.systematics is None:
                self.systematics = hist.Clone("syst")
            else:
                self.systematics.Add(hist)

        # Adopt correlated bin errors, keeping the stacked contents
        if total_syst is not None and self.systematics is not None:
            if total_syst.GetNbinsX() != self.systematics.GetNbinsX():
                raise ValueError(
                    f"total_syst has {total_syst.GetNbinsX()} bins but the stack has "
                    f"{self.systematics.GetNbinsX()}; they must share a binning")
            for ibin in range(self.systematics.GetNcells()):
                self.systematics.SetBinError(ibin, total_syst.GetBinError(ibin))

        # Calculate chi^2 if requested (before blind mode replaces data)
        self.chi2_result = None
        if config.get("chi2_test", False) and not config.get("blind", False):
            chi2, ndf, p_value = calculate_chi2(self.incl, self.systematics,
                                                 normalize=config.get("normalize_chi2", False))
            if ndf > 0:
                self.chi2_result = {"chi2": chi2, "ndf": ndf, "p_value": p_value}

        # If blind mode is requested, replace data with systematics
        # This ensures data and systematics are EXACTLY the same
        if config.get("blind", False):
            self.incl = self.systematics.Clone("data_blind")
            self.incl.SetTitle("Data")
            self.incl.SetDirectory(0)

        # Create ratio histogram (only when ratio pad is needed)
        no_ratio = config.get("no_ratio", False)
        if not no_ratio:
            self.ratio_band = build_ratio_uncertainty_band(self.systematics, "ratio_uncertainty")
            self.ratio = build_ratio_histogram(self.incl, self.systematics, "ratio")

        # Get axis ranges
        xmin, xmax = self._get_axis_range(config, self.systematics)

        # Calculate y-range with specific logic for ComparisonCanvas.
        # yHeadroom is the linear-scale multiplier above the tallest bin; the
        # default leaves room for an in-plot legend, figures that publish their
        # legend elsewhere can ask for less.
        if config.get("yRange") is None:
            ymin = 0.
            ymax = self.systematics.GetMaximum() * config.get("yHeadroom", 2.0)
            if config.get('logy', False):
                ymin = self.systematics.GetMinimum() * 0.5
                if not ymin > 0:
                    ymin = 1e-3
                ymax = self.systematics.GetMaximum() * 1e3
        else:
            ymin, ymax = config.get("yRange")

        # Configure CMS style
        lumiInfo, run = self._configure_cms_style(config)
        CMS.SetExtraText(config.get("extraText", "Preliminary"))

        # Create canvas — single-pad when no_ratio, two-pad otherwise
        self._configure_cms_label(config)
        if no_ratio:
            self.canv = CMS.cmsCanvas("", xmin, xmax,
                                          ymin, ymax,
                                          config.get("xTitle", ""),
                                          config.get("yTitle", "Events"),
                                          square=True,
                                          iPos=config.get("iPos", 11),
                                          extraSpace=0)
            if config.get('logx', False):
                self.canv.SetLogx()
            hdf = CMS.GetCmsCanvasHist(self.canv)
        else:
            rmin, rmax = config.get("rRange", [0.5, 1.5])
            self.canv = CMS.cmsDiCanvas("", xmin, xmax,
                                            ymin, ymax,
                                            rmin, rmax,
                                            config.get("xTitle", ""),
                                            config.get("yTitle", "Events"),
                                            config.get("rTitle", "Data / Pred"),
                                            square=True,
                                            iPos=config.get("iPos", 11),
                                            extraSpace=0)
            if config.get('logx', False):
                self.canv.cd(1).SetLogx()
                self.canv.cd(2).SetLogx()
            hdf = CMS.GetCmsCanvasHist(self.canv.cd(1))

        self._restore_cms_label()

        # cmsDiCanvas gives the upper pad a 1.5% bottom margin, but it also
        # scales the y-label size up by H_ref/Hup (0.04 -> ~0.058), so a label
        # sitting on the axis origin is more than half a glyph taller than the
        # margin and the pad edge cuts it in half. Enlarging the margin would
        # fix the glyph but open a white strip between the two frames, so the
        # label is dropped instead -- the ratio pad's axis starts immediately
        # below and carries the reader past the origin anyway. Guarded on the
        # axis actually starting at zero, so this can never hide a real value.
        if config.get("hideOriginYLabel") and not no_ratio:
            if hdf.GetMinimum() == 0.0:
                hdf.GetYaxis().ChangeLabel(1, -1, 0.0)

        hdf.GetYaxis().SetMaxDigits(config.get("maxDigits", 3))

        # Optional: move the x axis title of the bottom pad away from the tick
        # labels (paper figures, CWR).
        if config.get("xTitleOffset") is not None and not no_ratio:
            CMS.GetCmsCanvasHist(self.canv.cd(2)).GetXaxis().SetTitleOffset(config["xTitleOffset"])
            self.canv.cd(1)

        # Create legend AFTER setting log scales
        self.leg = self._create_legend(config)

    def update_y_scale(self, additional_hists=None):
        """
        Update y-axis scale to accommodate all histograms including optional additional ones.

        Args:
            additional_hists (list or dict, optional): Additional histograms to consider for scaling
        """
        # Skip if yRange is explicitly set in config
        if self.config.get("yRange") is not None:
            return

        # Find maximum among systematics (background stack)
        hist_max = self.systematics.GetMaximum()

        # Consider additional histograms (e.g., signals) if provided
        if additional_hists is not None:
            hist_list = additional_hists.values() if isinstance(additional_hists, dict) else additional_hists
            for hist in hist_list:
                hist_max = max(hist_max, hist.GetMaximum())

        # Calculate new y-axis range
        if self.config.get('logy', False):
            ymin = self.systematics.GetMinimum() * 0.5
            if not ymin > 0:
                ymin = 1e-3
            ymax = hist_max * 100
        else:
            ymin = 0.
            ymax = hist_max * self.config.get("yHeadroom", 2.0)

        # Update the canvas histogram's y-axis
        pad = self.canv.cd() if self.config.get("no_ratio", False) else self.canv.cd(1)
        hdf = CMS.GetCmsCanvasHist(pad)
        hdf.SetMinimum(ymin)
        hdf.SetMaximum(ymax)

    def data_draw_option(self):
        """Draw option for the data points and their ratio.

        With config["dataErrorX0"] the horizontal bars are dropped ("X0"), as
        CMS style asks for equal-width bins. Variable-width bins need the bars
        to show each bin's extent, so asking for X0 on them is a hard error.
        """
        if not self.config.get("dataErrorX0", False):
            return "PE"
        axis = self.incl.GetXaxis()
        widths = [axis.GetBinWidth(i) for i in range(1, axis.GetNbins() + 1)]
        if max(widths) - min(widths) > 1e-6 * max(widths):
            raise ValueError(f"dataErrorX0 requested for {self.incl.GetName()}, "
                             f"but its bins are not equal width: {widths}")
        return "PE X0"

    def data_legend_option(self):
        """Legend option that reproduces the data marker as drawn.

        TLegend's "PE" gives a marker with a vertical bar only, which matches
        X0 points. Points that keep their horizontal bars get "PLE", whose "L"
        adds the horizontal stroke, so the entry shows the same cross.
        """
        if self.config.get("dataErrorX0", False):
            return "PE"
        return "PLE"

    def _cd_main(self):
        """Switch to the main (upper) pad, supporting both single- and two-pad canvases."""
        if self.config.get("no_ratio", False):
            return self.canv.cd()
        return self.canv.cd(1)

    def drawPadUp(self):
        self._cd_main()
        self.hs = CMS.buildTHStack(list(self.hists.values()), self.palette, LineColor=-1, FillColor=-1)
        CMS.cmsObjectDraw(self.hs, "hist")
        CMS.cmsObjectDraw(self.systematics, "FE2", FillStyle=3004, LineWidth=0, FillColor=12, MarkerSize=0)
        if not self.config.get("no_ratio", False):
            CMS.cmsObjectDraw(self.incl, self.data_draw_option(), MarkerStyle=ROOT.kFullCircle, MarkerSize=1.0, MarkerColor=1)
            CMS.addToLegend(self.leg, (self.incl, self.incl.GetTitle(), self.data_legend_option()))
        # Reverse order so legend matches visual stack (top of stack = first in legend)
        CMS.addToLegend(self.leg, *[(self.hists[name], name, "F") for name in reversed(list(self.hists.keys()))])
        CMS.addToLegend(self.leg, (self.systematics, self.config.get("systSrc", "Stat+Syst"), " FE2"))

        # Draw channel text using base class method
        self._draw_cms_label()
        self._draw_channel_text(self.config)

        # Draw chi^2 text if calculated
        if self.chi2_result is not None:
            chi2 = self.chi2_result["chi2"]
            ndf = self.chi2_result["ndf"]
            p_value = self.chi2_result["p_value"]
            chi2_text = f"#chi^{{2}}/ndf = {chi2/ndf:.2f} (p = {p_value:.2f})"
            chi2_posX = self.config.get("chi2_posX", 0.20)
            chi2_posY = self.config.get("chi2_posY", 0.62)
            CMS.drawText(chi2_text, posX=chi2_posX, posY=chi2_posY, font=42, align=0, size=0.04)

        self._cd_main().RedrawAxis()

    def drawSignals(self, signals):
        self._cd_main()
        self.signals = {}
        sig_legend = self.config.get("signalLegend", (0.30, 0.73, 0.69, 0.88))
        sig_text_size = self.config.get("signalLegendTextSize", 0.026)
        sig_columns = self.config.get("signalLegendColumns", 1)
        draw_sigleg = self.config.get("drawSignalLegend", True)
        self.sigleg = self._make_legend(sig_legend, sig_text_size,
                                        columns=sig_columns, draw=draw_sigleg)
        sig_header = self.config.get("signalLegendHeader")
        if sig_header:
            self.sigleg.SetHeader(sig_header, "")

        # Process all signals
        for idx, (name, hist) in enumerate(signals.items()):
            # Clone with unique name to avoid ROOT histogram registry conflicts
            hist_clone = hist.Clone(f"signal_{name}")
            # Apply same binning as main histograms using base class method
            rebinned_hist = self._apply_binning(hist_clone, self.config)
            self.signals[name] = rebinned_hist

        # Update y-axis scale to accommodate signals
        self.update_y_scale(self.signals)

        # Now draw all signals
        n_signals = len(self.signals)
        # self.palette is truncated to the number of stacked backgrounds, so it can be
        # shorter than the signal list when a category is empty -- high jet-multiplicity
        # bins, for instance. Fall back to PALETTE_LONG rather than indexing past its end.
        use_extended = n_signals > min(len(PALETTE_LONG), len(self.palette))
        signal_colors = self.config.get("signalColors")
        signal_line_width = self.config.get("signalLineWidth", 2)
        signal_fill = self.config.get("signalFill", False)
        signal_fill_alpha = self.config.get("signalFillAlpha", 0.20)
        signal_fill_style = self.config.get("signalFillStyle", 1001)
        for idx, (name, hist) in enumerate(self.signals.items()):
            if signal_colors:
                color = signal_colors[idx % len(signal_colors)]
            else:
                color = ROOT.TColor.GetColorDark(PALETTE_LONG[idx % len(PALETTE_LONG)] if use_extended else self.palette[idx])
            line_style = ROOT.kSolid
            hist.SetStats(0)
            if signal_fill:
                hist.SetFillColorAlpha(color, signal_fill_alpha)
                CMS.cmsObjectDraw(
                    hist, "hist",
                    LineColor=color,
                    LineWidth=0,
                    LineStyle=line_style,
                    FillStyle=signal_fill_style,
                    MarkerSize=0,
                )
            CMS.cmsObjectDraw(hist, "hist", LineColor=color, LineWidth=signal_line_width, LineStyle=line_style, MarkerSize=0)
            # A filled signal is shown as a box so the legend matches what is drawn.
            CMS.addToLegend(self.sigleg, (hist, name, "F" if signal_fill else "L"))
        if draw_sigleg:
            self.sigleg.Draw()
        self._cd_main().RedrawAxis()

    def drawPadDown(self):
        if self.config.get("no_ratio", False):
            return
        self.canv.cd(2)

        # Draw reference line at y=1
        xmin, xmax = self._get_axis_range(self.config, self.systematics)
        ref_line = ROOT.TLine()
        ref_line.SetLineStyle(ROOT.kDotted)
        ref_line.SetLineColor(ROOT.kBlack)
        ref_line.SetLineWidth(2)
        ref_line.DrawLine(xmin, 1.0, xmax, 1.0)
        CMS.cmsObjectDraw(self.ratio_band, "FE2", FillStyle=3004, LineWidth=0, FillColor=12, MarkerSize=0)
        CMS.cmsObjectDraw(self.ratio, self.data_draw_option(), MarkerStyle=ROOT.kFullCircle, MarkerSize=1.0, MarkerColor=1)

        self.canv.cd(2).RedrawAxis()


class KinematicCanvas(BaseCanvas):
    def __init__(self, hists, config, ref=None):
        super().__init__()
        self.config = config
        self.ref = ref
        self.hists = hists

        # Select palette based on number of histograms
        self.palette = self._select_palette(len(self.hists))

        # Apply binning to histograms
        self.hists = self._apply_binning(self.hists, config)
        if ref is not None:
            self.ref = self._apply_binning(ref, config)

        # Apply overflow handling
        for hist in self.hists.values():
            self._set_overflow(hist, config)
        if ref is not None:
            self._set_overflow(ref, config)

        # Normalize histograms if requested
        if config.get("normalize", False):
            for hist in self.hists.values():
                self._normalize_histogram(hist)
            if ref is not None:
                self._normalize_histogram(ref)

        # Get axis ranges
        xmin, xmax = self._get_axis_range(config)
        ymin, ymax = self._get_y_range(self.hists, config)

        # Configure CMS style
        lumiInfo, run = self._configure_cms_style(config)
        CMS.SetExtraText(config.get("extraText", "Simulation Preliminary"))

        # Create canvas
        self.canv = CMS.cmsCanvas("", xmin, xmax,
                                      ymin, ymax,
                                      config.get("xTitle", ""),
                                      config.get("yTitle", "Events"),
                                      square=True,
                                      iPos=config.get("iPos", 11),
                                      extraSpace=0.)

        # Apply log scales BEFORE creating legend
        if config.get('logy', False):
            self.canv.SetLogy()
        if config.get('logx', False):
            self.canv.SetLogx()

        if config.get("maxDigits") is not None:
            hdf = CMS.GetCmsCanvasHist(self.canv)
            hdf.GetYaxis().SetMaxDigits(config["maxDigits"])

        # Create legend AFTER setting log scales
        self.leg = self._create_legend(config)
    
    def drawPad(self):
        self.canv.cd()

        for idx, (name, hist) in enumerate(self.hists.items()):
            CMS.cmsObjectDraw(hist, "hist", LineColor=self.palette[idx], LineWidth=2, LineStyle=ROOT.kSolid)
            CMS.cmsObjectDraw(hist, "LE", LineColor=self.palette[idx], LineWidth=2, LineStyle=ROOT.kSolid, FillColor=ROOT.kWhite, MarkerSize=0)
            CMS.addToLegend(self.leg, (hist, name, "LE"))
        if self.ref is not None:
            CMS.cmsObjectDraw(self.ref, "PLE", FillColor=ROOT.kWhite, LineColor=ROOT.kBlack, LineWidth=2, MarkerColor=ROOT.kBlack, MarkerSize=1.0)
            CMS.addToLegend(self.leg, (self.ref, "LEGACY", "PLE"))

        # Draw channel text using base class method
        self._draw_channel_text(self.config)

        #self.leg.Draw()
        self.canv.RedrawAxis()


class KinematicCanvasWithRatio(BaseCanvas):
    def __init__(self, hists, config, ref=None):
        super().__init__()
        self.config = config
        self.ref = ref
        self.hists = hists

        # Select palette based on number of histograms
        self.palette = self._select_palette(len(self.hists))

        # Store the first histogram as reference for ratio calculation (before rebinning)
        first_key = list(self.hists.keys())[0]

        # Apply binning to histograms
        self.hists = self._apply_binning(self.hists, config)
        if ref is not None:
            self.ref = self._apply_binning(ref, config)

        # Update reference after rebinning
        self.reference_hist = self.hists[first_key]

        # Apply overflow handling
        for hist in self.hists.values():
            self._set_overflow(hist, config)
        if ref is not None:
            self._set_overflow(ref, config)

        # Normalize histograms if requested
        if config.get("normalize", False):
            for hist in self.hists.values():
                self._normalize_histogram(hist)
            if ref is not None:
                self._normalize_histogram(ref)

        # Get axis ranges
        xmin, xmax = self._get_axis_range(config)
        ymin, ymax = self._get_y_range(self.hists, config)
        rmin, rmax = config.get("rRange", [0.5, 1.5])

        # Configure CMS style
        lumiInfo, run = self._configure_cms_style(config)
        CMS.SetExtraText(config.get("extraText", "Simulation Preliminary"))

        # Create canvas
        self.canv = CMS.cmsDiCanvas("", xmin, xmax,
                                        ymin, ymax,
                                        rmin, rmax,
                                        config.get("xTitle", ""),
                                        config.get("yTitle", "Events"),
                                        config.get("rTitle", "Ratio"),
                                        square=True,
                                        iPos=config.get("iPos", 11),
                                        extraSpace=0)

        # Apply log scales BEFORE creating legend
        if config.get('logy', False):
            self.canv.cd(1).SetLogy()
        if config.get('logx', False):
            self.canv.cd(1).SetLogx()
            self.canv.cd(2).SetLogx()

        if config.get("maxDigits") is not None:
            hdf = CMS.GetCmsCanvasHist(self.canv.cd(1))
            hdf.GetYaxis().SetMaxDigits(config["maxDigits"])

        # Create legend AFTER setting log scales
        self.leg = self._create_legend(config)

        # Create ratio histograms
        self.ratio_band = build_ratio_uncertainty_band(self.reference_hist, "ratio_uncertainty")
        self.ratio_hists = {}
        self.ratio_colors = {}
        for idx, (name, hist) in enumerate(self.hists.items()):
            if name == first_key:
                continue
            self.ratio_hists[name] = build_ratio_histogram(hist, self.reference_hist, f"{name}_ratio")
            self.ratio_colors[name] = self.palette[idx]
    
    def drawPadUp(self):
        self.canv.cd(1)

        for idx, (name, hist) in enumerate(self.hists.items()):
            CMS.cmsObjectDraw(hist, "hist", LineColor=self.palette[idx], LineWidth=2, LineStyle=ROOT.kSolid)
            CMS.cmsObjectDraw(hist, "LE", LineColor=self.palette[idx], LineWidth=2, LineStyle=ROOT.kSolid, FillColor=ROOT.kWhite, MarkerSize=0)
            CMS.addToLegend(self.leg, (hist, name, "LE"))
        if self.ref is not None:
            CMS.cmsObjectDraw(self.ref, "PLE", FillColor=ROOT.kWhite, LineColor=ROOT.kBlack, LineWidth=2, MarkerColor=ROOT.kBlack, MarkerSize=1.0)
            CMS.addToLegend(self.leg, (self.ref, "LEGACY", "PLE"))

        self.leg.Draw()

        # Draw channel text using base class method
        self._draw_channel_text(self.config)

        self.canv.cd(1).RedrawAxis()

    def drawPadDown(self):
        self.canv.cd(2)

        # Draw reference line at y=1
        xmin, xmax = self._get_axis_range(self.config)
        ref_line = ROOT.TLine()
        ref_line.SetLineStyle(ROOT.kDotted)
        ref_line.SetLineColor(ROOT.kBlack)
        ref_line.SetLineWidth(2)
        ref_line.DrawLine(xmin, 1.0, xmax, 1.0)
        CMS.cmsObjectDraw(self.ratio_band, "FE2", FillStyle=3004, LineWidth=0, FillColor=12, MarkerSize=0)

        # Draw ratio histograms
        for name, ratio in self.ratio_hists.items():
            color = self.ratio_colors[name]
            CMS.cmsObjectDraw(ratio, "hist", LineColor=color, LineWidth=2, LineStyle=ROOT.kSolid)
            CMS.cmsObjectDraw(ratio, "LE", LineColor=color, LineWidth=2, LineStyle=ROOT.kSolid, FillColor=ROOT.kWhite, MarkerSize=0)

        self.canv.cd(2).RedrawAxis()


class FitCanvasWithRatio(BaseCanvas):
    """
    Canvas for comparing fit functions against MC histogram.

    Upper pad: RooPlot frame with MC data points + overlaid fit curves.
    Lower pad: Fit/MC ratio histograms overlaid with reference line at 1.0.

    Args:
        roo_data: RooDataHist to plot as data points
        mass_var: RooRealVar observable (x-axis)
        mc_hist: TH1 histogram of MC (for ratio computation)
        fit_models: OrderedDict of {name: (RooAbsPdf, npar, line_style)}
            - name: legend label (e.g., "Voigtian")
            - RooAbsPdf: fitted model
            - npar: number of free parameters (for chi2/ndf)
            - line_style: ROOT line style (e.g., ROOT.kDashed)
        config: dict with keys:
            - era: data-taking period (for lumi/energy labels)
            - channel: channel label (drawn via _draw_channel_text)
            - masspoint: mass point label (drawn separately on canvas)
            - xTitle, yTitle, rTitle, rRange, legend, iPos
            - xRange: [xmin, xmax] (optional, defaults to mass_var range)

    Usage:
        canvas = FitCanvasWithRatio(roo_data, mass_var, mc_hist, fit_models, config)
        canvas.drawPadUp()
        canvas.drawPadDown()
        canvas.drawMasspoint()
        canvas.canv.SaveAs("output.png")
    """

    def __init__(self, roo_data, mass_var, mc_hist, fit_models, config):
        super().__init__()
        self.config = config
        self.roo_data = roo_data
        self.mass_var = mass_var
        self.mc_hist = mc_hist
        self.fit_models = fit_models

        # Select palette
        self.palette = self._select_palette(len(fit_models), config)

        # Axis ranges
        xmin = config.get("xRange", [mass_var.getMin()])[0]
        xmax = config.get("xRange", [0, mass_var.getMax()])[-1]
        self.xmin, self.xmax = xmin, xmax

        # y-axis range from MC histogram
        ymax = mc_hist.GetMaximum() * 1.6
        ymin = 0.
        if config.get("yRange") is not None:
            ymin, ymax = config["yRange"]

        rmin, rmax = config.get("rRange", [0.5, 1.5])

        # Configure CMS style
        lumiInfo, run = self._configure_cms_style(config)
        CMS.SetExtraText(config.get("extraText", "Simulation Preliminary"))

        # Create canvas
        self.canv = CMS.cmsDiCanvas("", xmin, xmax,
                                    ymin, ymax,
                                    rmin, rmax,
                                    config.get("xTitle", ""),
                                    config.get("yTitle", "Events"),
                                    config.get("rTitle", "Fit / MC"),
                                    square=True,
                                    iPos=config.get("iPos", 11),
                                    extraSpace=0)

        # Create legend
        self.leg = self._create_legend(config)

        # Pre-compute chi2/ndf and ratio histograms
        nbins = mc_hist.GetNbinsX()
        self.chi2_values = {}
        self.ratio_hists = {}

        for idx, (name, (model, npar, lstyle)) in enumerate(fit_models.items()):
            # chi2/ndf via RooPlot
            fr = mass_var.frame()
            roo_data.plotOn(fr, ROOT.RooFit.Name("d_tmp"))
            model.plotOn(fr, ROOT.RooFit.Name("m_tmp"))
            self.chi2_values[name] = fr.chiSquare("m_tmp", "d_tmp", npar)

            # Ratio histogram
            h_model = model.createHistogram(f"h_ratio_{name}_{id(model)}", mass_var,
                                            ROOT.RooFit.Binning(nbins))
            h_model.Scale(mc_hist.Integral() / h_model.Integral()
                          if h_model.Integral() > 0 else 1.0)
            ratio = mc_hist.Clone(f"ratio_{name}_{id(model)}")
            ratio.SetDirectory(0)
            for i in range(1, nbins + 1):
                dc = mc_hist.GetBinContent(i)
                mc = h_model.GetBinContent(i)
                ratio.SetBinContent(i, mc / dc if dc != 0 else 1.0)
                ratio.SetBinError(i, 0)
            ratio.SetLineColor(self.palette[idx])
            ratio.SetLineWidth(2)
            ratio.SetLineStyle(lstyle)
            ratio.SetMarkerSize(0)
            self.ratio_hists[name] = ratio
            h_model.Delete()

    def drawPadUp(self):
        self.canv.cd(1)

        # Build RooPlot frame
        frame = self.mass_var.frame()
        self.roo_data.plotOn(frame, ROOT.RooFit.Name("mc_data"),
                             ROOT.RooFit.MarkerSize(0.8),
                             ROOT.RooFit.MarkerColor(ROOT.kBlack))

        for idx, (name, (model, npar, lstyle)) in enumerate(self.fit_models.items()):
            model.plotOn(frame, ROOT.RooFit.Name(f"fit_{name}"),
                         ROOT.RooFit.LineColor(self.palette[idx]),
                         ROOT.RooFit.LineStyle(lstyle),
                         ROOT.RooFit.LineWidth(2))

        # Optional per-model component curves (e.g. signal/background parts
        # of a RooAddPdf). config["components"] entries:
        #   {"model": <fit_models key>, "pdf": <component pdf name>,
        #    "label": <legend label>, "color": ..., "style": ...}
        for comp in self.config.get("components", []):
            model = self.fit_models[comp["model"]][0]
            model.plotOn(frame, ROOT.RooFit.Name(f"comp_{comp['pdf']}"),
                         ROOT.RooFit.Components(comp["pdf"]),
                         ROOT.RooFit.LineColor(comp.get("color", ROOT.kGreen + 2)),
                         ROOT.RooFit.LineStyle(comp.get("style", ROOT.kDashed)),
                         ROOT.RooFit.LineWidth(comp.get("width", 2)))

        frame.SetTitle("")
        # Optional headroom above the RooPlot's own maximum (off by default).
        if self.config.get("frameYScale") is not None:
            frame.SetMaximum(frame.GetMaximum() * self.config["frameYScale"])
        frame.GetYaxis().SetTitle(self.config.get("yTitle", "Events"))
        frame.GetXaxis().SetLabelSize(0)
        frame.GetXaxis().SetTitleSize(0)
        frame.Draw()

        # Re-draw CMS lumi label (RooPlot frame.Draw() overwrites pad content)
        CMS.CMS_lumi(self.canv.cd(1), self.config.get("iPos", 11))

        # Legend entries
        CMS.addToLegend(self.leg, (frame.findObject("mc_data"),
                                   self.config.get("mcLabel", "Signal MC"), "PE"))
        chi2_label = self.config.get("chi2Label", "ndf")
        for idx, (name, (model, npar, lstyle)) in enumerate(self.fit_models.items()):
            chi2 = self.chi2_values[name]
            CMS.addToLegend(self.leg, (frame.findObject(f"fit_{name}"),
                            f"{name}  #chi^{{2}}/{chi2_label} = {chi2:.1f}", "L"))
        for comp in self.config.get("components", []):
            CMS.addToLegend(self.leg, (frame.findObject(f"comp_{comp['pdf']}"),
                            comp["label"], "L"))
        self.leg.Draw()

        # Draw channel text
        self._draw_channel_text(self.config)

        self.canv.cd(1).RedrawAxis()

    def drawPadDown(self):
        self.canv.cd(2)

        # Reference line at 1.0
        ref_line = ROOT.TLine()
        ref_line.SetLineStyle(ROOT.kDotted)
        ref_line.SetLineColor(ROOT.kBlack)
        ref_line.SetLineWidth(2)
        ref_line.DrawLine(self.xmin, 1.0, self.xmax, 1.0)

        # Draw ratio histograms
        for idx, (name, ratio) in enumerate(self.ratio_hists.items()):
            CMS.cmsObjectDraw(ratio, "hist", LineColor=ratio.GetLineColor(),
                              LineWidth=2, LineStyle=ratio.GetLineStyle())

        self.canv.cd(2).RedrawAxis()

    def drawMasspoint(self):
        """Draw masspoint label on upper pad."""
        masspoint = self.config.get("masspoint", "")
        if masspoint:
            self.canv.cd(1)
            posX = self.config.get("masspointPosX", 0.2)
            posY = self.config.get("masspointPosY", 0.82)
            font = self.config.get("masspointFont", 61)
            size = self.config.get("masspointSize", 0.04)
            CMS.drawText(masspoint, posX=posX, posY=posY, font=font, align=0, size=size)
