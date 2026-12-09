#!/bin/bash
# SignalRegionStudyV4 runbook — the full production chain, one driver
# command per step (deep dives: docs/ and docs/interpolation/).
#
# Unblind is the default everywhere.
# Layout: templates/{masspoint}/{method}/{mc-signal,interp-signal}/{era}/{channel}
#         (interp-signal group members nest under their seed: .../points/{member}).

# ---------------------------------------------------------------------------
# Step 0: Preprocess  (docs/SAMPLES.md)
# ---------------------------------------------------------------------------
# Shared backgrounds are mass-independent and produced once (24 jobs);
# per-masspoint DAGs add the shared signals, writing BOTH SR3Mu pairing
# variants because the interpolation chain needs both. Needs a grid proxy
# (voms-proxy-init --voms=cms) - the wrapper xrdcp's its output to pnfs.
#
# --skip-particlenet emits shared backgrounds + shared signals only (what the
# Baseline chain and the interpolation study consume). Use it whenever the
# per-mHc NoHistMode skims the ParticleNet nodes read are incomplete
# upstream. 79 DAGs / 1272 jobs.
./automize/preprocess.sh --skip-particlenet
# Full production including ParticleNet per-masspoint dirs:
#./automize/preprocess.sh
# Later signal-only additions (shared backgrounds already on pnfs):
#./automize/preprocess.sh --masspoint MHc130_MA90 --skip-backgrounds

# Anti-truncation gate. NOT optional - concurrent xrdcp to pnfs has silently
# truncated samples before; a truncated file otherwise surfaces much later as
# a confusing fit failure. Exits 1 on any problem.
for mhc in 70 85 100 115 130 145 160; do
    python3 python/verifyInterpSamples.py --all --mhc $mhc
done

# BEFORE overwriting samples/ with a new production, preserve the old tree
# (rename on the same dCache filesystem - instant, no data copied):
#cd /pnfs/knu.ac.kr/data/cms/store/user/choij/SignalRegionStudyV4
#mv samples samples_backup_$(date +%Y%m%d)

# ---------------------------------------------------------------------------
# Step 1: mA interpolation chain  (docs/interpolation/WORKFLOW.md)
# ---------------------------------------------------------------------------
# Fits + surfaces + closures over the FULL 78-point baseline grid. Every mA
# dependence is ONE (mHc, mA) surface across all seven studies, so the chain
# runs in three passes with hard barriers - a single-mHc run cannot pass
# `polynomials` (deliberate FileNotFoundError). Each pass fully finished
# before the next is submitted; gate with
#   grep -h "EXITING WITH STATUS" condor/jobs_interp_<ts>/MHc*/dag.dag.dagman.out
./automize/interpolation.sh --all --stop-after fit-frozen
./automize/interpolation.sh --all --start-from polynomials --stop-after yields
./automize/interpolation.sh --all --start-from yield-model
# Leave-one-out sweep (the uncertainty source; may overlap pass 3):
./automize/interpolation.sh --loo --all
# Derived nuisance sizes -> configs/interpolation_uncertainties.json
# (ceil3-rounded; review order in docs/interpolation/WORKFLOW.md Gate C):
python3 python/exportInterpUncertainties.py --loo --all --pooled --write-config
# Global surface + nuisance-rule plots:
python3 python/plotInterpSurfaces.py --all
python3 python/plotInterpNuisances.py
# Signed LOO residuals behind every nuisance cell (both arms):
python3 python/plotInterpResiduals.py --all
# Recovery: --start-from/--stop-after a named step; merge interrupted shards
# with mergeInterpResults.py --stage; rescue DAGs with plain condor_submit_dag.

# ---------------------------------------------------------------------------
# Step 2: interp-signal template scan  (docs/interpolation/WORKFLOW.md,
#         "Template production")
# ---------------------------------------------------------------------------
# Parametric-signal templates + datacards + asymptotic limits at every
# configs/grid.json point (2467 over 7 mHc). Grouping is FROZEN in grid.json:
# each group's seed builds the shared backgrounds with its own mean/sigma
# (4 heavy jobs, 6 GB); members inject only their signal. Per point:
# All x {SR1E2Mu, SR3Mu, Combined} merge -> datacard -> asymptotic; one full
# validation per group at the seed.
./automize/interpTemplates.sh --all
# Single mHc or single group (verification / reruns):
#./automize/interpTemplates.sh --mhc 160
#./automize/interpTemplates.sh --mhc 160 --group MHc160_MA90

# Collect the scan (source token keeps it apart from mc-signal) and plot.
# Both units are produced, as in V3: BR = B_sig, xsec = sigma(pp->ttbar) x
# B_sig in fb -> results/{json,plots}/{BR,xsec}/. The two differ by the
# constant sigma_ttbar(13 TeV), but each is collected from the Combine
# output so the JSONs can never drift apart.
for mode in BR xsec; do
    for ch in Combined SR1E2Mu SR3Mu; do
        python3 python/collectLimits.py --era All --channel $ch --method Baseline \
            --signal-source interp-signal --mode $mode
    done
    # Every plot is drawn per channel as well as for the combination: the
    # single-channel JSONs are collected above anyway, and the e-mu-mu /
    # mu-mu-mu curves are what shows which final state drives the
    # combination. --channel only picks the input JSON and the in-plot
    # label; Combined carries no filename token, the others do.
    for ch in Combined SR1E2Mu SR3Mu; do
        for mhc in 70 85 100 115 130 145 160; do
            python3 python/plotLimits.py --era All --channel $ch --method Baseline \
                --signal-source interp-signal --mode $mode --mhc $mhc
        done
        python3 python/plotLimits.py --era All --channel $ch --method Baseline \
            --signal-source interp-signal --mode $mode --compare-mhc
        # 2D map over the (m_H+, m_A) plane: one column per measured m_H+,
        # never interpolated between them (the model interpolates in m_A
        # alone). The colour scale is the mode's fixed DEFAULT_ZRANGE for
        # every channel, so the three maps are read against each other; the
        # single channels are weaker and a handful of their cells (<1%) sit
        # above the top of the scale.
        for q in exp0 obs; do
            python3 python/plotLimits2D.py --era All --channel $ch --method Baseline \
                --signal-source interp-signal --mode $mode --quantity $q
            # ...and the same map with m_H+ interpolated too (Delaunay over
            # the scan points), which trades the staircase for the straight
            # kinematic edge m_A = m_H+ - 5. Rendering choice, not a
            # prediction.
            python3 python/plotLimits2D.py --era All --channel $ch --method Baseline \
                --signal-source interp-signal --mode $mode --quantity $q \
                --interpolate-mhc
        done
    done
done

# ---------------------------------------------------------------------------
# Step 3: GoF + impacts per group seed  (docs/interpolation/WORKFLOW.md)
# ---------------------------------------------------------------------------
# Mirrors V3: saturated GoF, background-only (r frozen at 0), real data +
# frequentist toys (500 toys / 5 batches); impacts via combineTool
# (--robustFit 1, r-range from the seed's own asymptotic, prop_bin filtered
# post-hoc). Per seed: GoF at All x {Combined, SR1E2Mu, SR3Mu}, impacts at
# All/Combined (V3 convention). Runs on the Step 2 datacards only.
./automize/interpGofImpacts.sh --all
# Variants:
#./automize/interpGofImpacts.sh --mhc 160 --group MHc160_MA90
#./automize/interpGofImpacts.sh --all --gof-only
#./automize/interpGofImpacts.sh --all --impacts-only

# Per-seed outputs: combine_output/gof/{gof.json,gof_plot.png} and
# combine_output/impacts_obs/{impacts.pdf,impacts_filtered.pdf} under
# templates/{seed}/Baseline/interp-signal/All/{target}/.
#
# The per-mHc p-value summary is NOT drawn here: the Baseline panel also
# carries the ParticleNet seeds as open markers, so it needs the Step 5d GoF
# to exist and is drawn there. For a Baseline-only campaign, draw it now with
#   python3 python/plotGoFPValues.py --all --overlay ""

# ---------------------------------------------------------------------------
# Step 4: direct-MC chain and comparison  (docs/FUNCTIONALITY_SCOPE.md)
# ---------------------------------------------------------------------------
# Standard mc-signal chain at the MC points ({Run2,Run3,All} x
# {SR1E2Mu,SR3Mu,Combined} per mass point, FitDiagnostics/postfit/pulls on
# All/Combined). grid.json's mc_points mark where direct-MC vs interp-signal
# comparison is possible.
#./automize/makeBinnedTemplates.sh --mode all --method Baseline    --fitdiag --pull-fit both
#./automize/makeBinnedTemplates.sh --mode all --method ParticleNet --fitdiag --pull-fit both
# Single point (e.g. the verification anchor):
#./automize/makeBinnedTemplates.sh --masspoint MHc160_MA90 --method Baseline

# Collect + plot (mc-signal keeps the legacy filenames):
#for era in Run2 Run3 All; do
#    for ch in Combined SR1E2Mu SR3Mu; do
#        python3 python/collectLimits.py --era $era --channel $ch --method Baseline
#    done
#done
#python3 python/plotLimits.py --era All --method Baseline --mhc 160

# One-time reproduction validation against frozen V3 outputs
# (docs/REPRODUCTION.md; the samples stage runs on condor):
#python3 python/compareToV3.py --masspoint MHc130_MA90 \
#    --v3-dir ../SignalRegionStudyV3 --stage all

# ---------------------------------------------------------------------------
# Step 5: ParticleNet interpolation  (docs/interpolation/particlenet/METHOD.md)
# ---------------------------------------------------------------------------
# The ParticleNet arm of the mA interpolation: model frozen 2026-08-14
# (seeds mA=85/90/95, groups +-2.5 GeV, eps_B=20% WP, Baseline shapes
# reused, reach mA in [82.5, 97.5] at the five trained mHc). Everything
# below is method-aware plumbing over the Step 1-3 machinery.

# 5a. Per-mHc shared-scores samples, FULL systematics (template inputs):
#     120 jobs (5 mHc x 8 eras x {SR1E2Mu, SR3Mu, TTZ2E1Mu}) -> pnfs.
./automize/preprocess.sh --pnet-scores
# Anti-truncation gate (opens EVERY file; fails on CENTRAL_ONLY markers):
for mhc in 100 115 130 145 160; do
    python3 python/verifyInterpSamples.py --pnet --mhc $mhc
done

# 5b. Study chain: ONE 27-node DAG (thresholds -> shapes/yields ->
#     eps model -> export -> template closure -> summary). Tracked outputs:
#     fits/pnet/MHc{X}/{threshold_wp,eps_model}.json,
#     closure/pnet/MHc{X}/ + summary.txt,
#     configs/pnet_interpolation_uncertainties.json. Gate:
#   grep -h "EXITING WITH STATUS" condor/jobs_pnet_interp_<ts>/study/logs/*.out | sort | uniq -c
./automize/pnetInterpolation.sh --all

# 5c. Template scan over configs/pnet_grid.json (150 points / 15 groups;
#     322-node DAG per mHc, 304 for MHc100 whose reach is clipped at its
#     mA = 95 MC endpoint). One-group E2E first, then the campaign:
#./automize/interpTemplates.sh --mhc 115 --group MHc115_MA90 --method ParticleNet
./automize/interpTemplates.sh --all --method ParticleNet
# check parsed/total = 150 on every collect; then per-mHc limit plots
# (--ymax syncs the y-scale to the Baseline counterpart for method
# comparison). Both units again, and the per-mHc plots need the Baseline
# JSON of the same mode for the off-window regions:
for mode in BR xsec; do
    for ch in Combined SR1E2Mu SR3Mu; do
        python3 python/collectLimits.py --era All --channel $ch --method ParticleNet \
            --signal-source interp-signal --mode $mode
    done
    # Per channel as well as combined, as in Step 2. Both JSONs are read
    # with the SAME channel, so a single-channel panel stitches that
    # channel's ParticleNet window onto that channel's Baseline scan.
    for ch in Combined SR1E2Mu SR3Mu; do
        for mhc in 100 115 130 145 160; do
            python3 python/plotLimits.py --era All --channel $ch --method ParticleNet \
                --signal-source interp-signal --mode $mode --mhc $mhc
        done
        # 2D map with the ParticleNet arm stitched into its m_A window on
        # the five trained columns (m_H+ = 70, 85 stay Baseline), window
        # edges dashed in. Same fixed colour scale as the Baseline map
        # above, so the two can be laid side by side.
        for q in exp0 obs; do
            python3 python/plotLimits2D.py --era All --channel $ch --method ParticleNet \
                --signal-source interp-signal --mode $mode --quantity $q
            python3 python/plotLimits2D.py --era All --channel $ch --method ParticleNet \
                --signal-source interp-signal --mode $mode --quantity $q \
                --interpolate-mhc
        done
    done
done
# Supplementary: the Combined per-mHc panels with the frozen V3 direct-MC
# limits overlaid as markers (validation-only; reads V3 results/json alone).
# Same arm split as above: Baseline everywhere, ParticleNet on its trained mHc.
for mhc in 70 85 100 115 130 145 160; do
    python3 python/plotLimitsCompareV3.py --v3-dir ../SignalRegionStudyV3 \
        --method Baseline --mhc $mhc
done
for mhc in 100 115 130 145 160; do
    python3 python/plotLimitsCompareV3.py --v3-dir ../SignalRegionStudyV3 \
        --method ParticleNet --mhc $mhc
done

# 5d. GoF + impacts per group seed (66-node DAG per mHc; 15 seeds):
./automize/interpGofImpacts.sh --all --method ParticleNet
# Both arms' GoF now exist, so draw the per-mHc summaries deferred from
# Step 3. ONE panel per mHc carries both arms: Baseline filled, ParticleNet
# open markers (absent at mHc = 70, 85, which have no ParticleNet grid).
# `--method ParticleNet` or `--overlay ""` give single-arm panels ad hoc.
python3 python/plotGoFPValues.py --all

# 5e. ParticleNet score distributions at every interpolation seed
#     (V3 coverage: {Run2,Run3,All} x {SR1E2Mu,SR3Mu,Combined} per seed,
#     TTZ2E1Mu CR auto-emitted by the per-channel jobs; 27 nodes per mHc):
./automize/pnetScorePlots.sh --all
python3 python/collectPnetScorePlots.py   # LR_modified -> plots/scores/

# 5f. FitDiagnostics + prefit/postfit + pulls per GROUP SEED, both arms
#     (members share the seed's backgrounds bitwise, so seeds carry the
#     fit validation; All/Combined, V3 convention; 3 nodes per seed):
./automize/interpFitDiag.sh --all --method ParticleNet    # 15 seeds, 45 nodes
./automize/interpFitDiag.sh --all                         # Baseline: 572 seeds, 1716 nodes
# Stitched per-mHc summary panels -> plots/postfit_summary/.
# The summary stitches EVERY group seed of the study (Baseline: 64 at mHc70
# to 95 at mHc160; ParticleNet: those 3 on top), not just the seeds of the
# mc_points -- that earlier restriction left the panel mostly empty.
#
# Parallelized at the SEED level: building a seed's fine-mass hists out of
# its fitDiagnostics shapes (160 per seed/channel) is the whole cost and is
# per-seed independent, so the DAG fans that out and the summary node then
# stitches from cache in seconds. Serially it was hours per mHc.
#
# ORDER MATTERS: a ParticleNet panel stitches the Baseline seeds too and
# reads THEIR caches. Each arm warms only its own seeds, so Baseline must
# finish first -- otherwise the ParticleNet panel finds no Baseline cache.
./automize/postfitSummary.sh --all                      # 572 cache + 7 summary
./automize/postfitSummary.sh --all --method ParticleNet # then: 15 cache + 5 summary
# Variants:
#   --mhc 160            one study
#   --summary-only       caches already warm; skip straight to stitching
#   --dry-run
# Cache nodes ask 4 GB, summary nodes 32 GB (at the old 12-13-seed scope
# 4 GB already died with cgroup kills mid-SR3Mu, 2026-08-15).
# Single point on the login node (needs its caches warm):
#   python3 python/plotPostfitSummary.py --mhc 160 --methods Baseline \
#       --eras All --signal-source interp-signal --fit-type both
#
# Paper figures (Step 6) consume these caches, so run them after this.

# ---------------------------------------------------------------------------
# Step 6: paper figures  (docs/FUNCTIONALITY_SCOPE.md)
# ---------------------------------------------------------------------------
# Vector PDFs in the publication style, ported from V3 2026-08-18. Wording,
# colours and legend geometry are defined once in plotPaperLRModified.py and
# imported by the other two, so the figure sets cannot drift apart. All three
# default to --signal-source interp-signal. Output: plots/Paper/.
#
# Light enough for the login node: the LR panels read the cached score
# histograms plotParticleNetScore.py leaves under templates/.../scores/, and
# the template panels read shapes.root + fitDiagnostics directly.

# 6a. ParticleNet LR_modified, SR and TTZ CR, at the three showcase points
#     (MHc160_MA85, MHc130_MA90, MHc100_MA95) -> paper/{SR,TTZCR}/:
python3 python/plotPaperLRModified.py --region all --masspoint all --standalone-legend
# Paper layout since the CWR (Greg): 2x2 grid with the legend published once as
# its own panel (legend.pdf), and the mass point written in each panel's top
# right. Without --standalone-legend the legend is drawn inside each panel, in
# two columns, with the signal entry carrying the exact mass point.

# 6b. Pre-fit / B-only / S+B mass templates, one panel per Run-period
#     category ({Run2,Run3} x {SR1E2Mu,SR3Mu}) -> paper/templates/{mp}/:
python3 python/plotPaperTemplates.py --masspoint MHc130_MA90 --method ParticleNet
# --masspoint all sweeps every point with an All/Combined fitdiag, which
# under interp-signal is all 572 Baseline seeds -- name the points you want.

# 6c. B-only postfit mA summary for mHc160/ParticleNet, split into the three
#     paper mA regions (<85, 85-95, >95) -> paper/Postfit/:
python3 python/plotPaperPostfitSummary.py
# Reads the fine-mass caches from Step 5f, so run that first. Legend is drawn
# inside each panel (top-right, two columns) as in 6a, which pushes the mA
# range and fit stage into the left-hand text block; --standalone-legend
# restores the shared legend panel.

# 6d. Limits: the paper figure is the combined-mHc grid alone, BR and xsec
#     -> paper/Limits/{BR,xsec}/All/limit.All.combineMHc.pdf:
python3 python/plotPaperLimit.py --era All --combine-mhc --mode BR
python3 python/plotPaperLimit.py --era All --combine-mhc --mode xsec

# 6e. Preliminary (PAS) versions of 6a-6d, "CMS Preliminary", next to the
#     paper PDFs as <name>_preliminary.pdf:
python3 python/plotPaperLRModified.py --preliminary
python3 python/plotPaperTemplates.py --masspoint MHc130_MA90 --method ParticleNet --preliminary
python3 python/plotPaperPostfitSummary.py --preliminary
python3 python/plotPaperLimit.py --era All --combine-mhc --mode BR --preliminary
python3 python/plotPaperLimit.py --era All --combine-mhc --mode xsec --preliminary

# 6f. Thesis (private-work) per-mHc limit panels, BR and xsec, Baseline at
#     mHc70-160 and ParticleNet at mHc100-160 -> plots/PW/Limits/{BR,xsec}/All/:
for mode in BR xsec; do
    for mhc in 70 85 100 115 130 145 160; do
        python3 python/plotPaperLimit.py --era All --method Baseline --mhc "$mhc" --mode "$mode" --private-work
    done
    for mhc in 100 115 130 145 160; do
        python3 python/plotPaperLimit.py --era All --method ParticleNet --mhc "$mhc" --mode "$mode" --private-work
    done
done

# ---------------------------------------------------------------------------
# Step 7: observed significance + template-point artifact bundle
# ---------------------------------------------------------------------------
# 7a. Observed local significance at the template points, plus whatever the
#     obs/exp sweep singles out. Not a scan step: the fit is cheap but the
#     point list is a judgement call, so it is explicit. One node per
#     (point, channel), All x 3 channels.
#
# Run UNCAPPED (--uncapped 1 --rMin -5, frozen in scripts/runSignificance.sh):
# the capped default floors a downward fluctuation at Z = 0, which would
# report every deficit as the same "0". Uncapped, a deficit keeps its sign
# and the two agree wherever Z > 0.
SIG_POINTS="--point Baseline:MHc145_MA17p5 --point Baseline:MHc160_MA17p5 \
            --point Baseline:MHc115_MA18   --point Baseline:MHc85_MA23p4 \
            --point Baseline:MHc160_MA39   --point Baseline:MHc100_MA44 \
            --point ParticleNet:MHc130_MA82p5 --point ParticleNet:MHc160_MA97p5"
./automize/significance.sh --template-points $SIG_POINTS
# ...then collect into results/json/significance.All.interp-signal.json.
# The collector MERGES into an existing file, so a later run on a different
# point list adds to it instead of dropping what is already there.
python3 python/collectSignificance.py --template-points $SIG_POINTS
# The eight extra points are the extremes of the obs/exp sweep over the scan
# (max/min observed-over-expected per arm and channel, 2026-08-18). Full
# record incl. method, GoF cross-check and trials caveat: docs/SIGNIFICANCE.md.
# Re-derive the list before reusing it -- the extremes are a property of the
# data, not of the code.

# 7b. Uncertainty breakdown of sigma(r) at the same template points.
# Cumulative MultiDimFit scans freezing nuisance groups; each group's share is
# the quadrature difference between consecutive scans, and whatever still
# floats at the end (data stat + the autoMCStats prop_bin params, which cannot
# be put in a datacard group line) is the residual "stat".
# 7 points x 8 nodes: setup -> bestfit -> {total, 4 freezes} in parallel -> plot.
# Every scan hangs off the one --algo none best-fit snapshot: quadrature
# subtraction compares intervals across scans, so they must share a minimum.
# V3 chained the freezes off the total grid scan instead, which broke on the
# points whose total scan pinned r-hat at 0 (docs/BREAKDOWN.md).
./automize/breakdown.sh --template-points
# The datacard is never modified -- the group lines go into a throwaway
# grouped_datacard.txt, so the Step 2 campaign needs no regeneration.
# Groups: configs/nuisance_groups.json, array order = freeze order.
# CMS_interp_* sits in signal_theory: it is a signal-MODEL error, like the
# scale/PDF/PS ones. An unmatched nuisance is a hard error, not a catch-all.
# The scan range is derived PER POINT (~5 sigma, 200 points => 20 points per
# sigma). V3's fixed r=-5,5 / 100 points is 0.2-1.2 steps per sigma here and
# cannot resolve the crossing. That and the shared best-fit snapshot are the
# two departures from V3 -- which never actually ran this study at all.
python3 python/collectBreakdown.py --template-points
python3 python/plotBreakdown.py            # -> plots/breakdown/
# collectBreakdown recomputes the components with the same spline
# plot1DScan.py uses, so the JSON and the panel cannot disagree; a negative
# quadrature subtraction is recorded as null, never zero. docs/BREAKDOWN.md.

# 7b2. MC-vs-interpolation closure of the final binned template.
# The limits come from parametric templates everywhere, so at the mass points
# that HAVE signal MC the two can be compared directly -- on the FINAL
# production adaptive binning, not the 100 uniform bins the LOO closures use.
# The interpolated template is read out of the interp-signal shapes.root; the
# MC is filled onto those same edges with binned_template_core.getHist, the
# function makeBinnedTemplates itself uses -- so it is the production MC
# template, and no mc-signal campaign is needed.
# Uncertainties are drawn separately and that is the point: the red band is
# the full CMS_interp_* up/down envelope, the MC keeps its own stat bars.
# Scope: configs/masspoints.json baseline (78) + particlenet (17), i.e. the
# mc_points of the two grids, x {Run2,Run3} x {SR1E2Mu,SR3Mu}.
./automize/templateClosure.sh --method Baseline        # 312 nodes, ~1 min each
./automize/templateClosure.sh --method ParticleNet     #  68 nodes
python3 python/collectTemplateClosure.py               # -> plots/closure/
# These points are IN-SAMPLE (the surfaces were fitted using them), so this is
# a production-model closure; closure/interpolation/loo/ stays the
# out-of-sample statement. CLAUDE.md section 12.

# 7c. The bundle itself.
# The per-mass-point fit diagnostics of the campaign live in 572 gitignored
# template dirs. This promotes the curated TEMPLATE POINTS -- one bundle per
# arm corner -- into the tracked tree, the same way collectPnetScorePlots.py
# promotes the LR panels:
#
#   Baseline:    MHc70_MA15, MHc100_MA60, MHc130_MA90, MHc160_MA155
#   ParticleNet: MHc160_MA85, MHc130_MA90, MHc100_MA95
#
# Per point: GoF (All x 3 channels), impacts full/filtered/summary, nuisance
# pulls full/filtered, the prefit / postfit_b / postfit_s / prefit-vs-postfit
# mass plots, -- ParticleNet only -- the score panels including the TTZ2E1Mu
# CR, limits.json (that point's limit per channel, both units, read out of
# the Step 2 / 5c campaign JSONs -- so run those first) and
# significance.json (from 7a) and breakdown.json (from 7b). No number is re-read from Combine here,
# so the bundle can never disagree with the published values.
# ~16 MB, 526 files -> results/templates/{method}/{masspoint}/.
python3 python/collectTemplatePlots.py
# --point METHOD:MASSPOINT (repeatable) collects a different set;
# --eras adds Run2/Run3 (only the score plots exist there).
# Exits 1 listing anything missing, so a partial campaign cannot pass silently.

# 7d. Look-elsewhere effect: the global significance of the scan maxima.
# Unlike 7a this IS a scan step -- the trials correction counts how often the
# observed Z(mA) curve crosses a level, so it needs Z at every scan point.
# 7401 Baseline + 450 ParticleNet nodes, one DAG per (arm, mHc), ~33 s each.
./automize/significance.sh --grid          # 2467 points x 3 channels
./automize/significance.sh --pnet-grid     #  150 points x 3 channels
python3 python/collectSignificance.py --grid --pnet-grid
# Then the trials estimate itself (no jobs). Gross-Vitells, NOT V3's toy
# campaign: V4 samples mA at the resolution, so the number of scan points is
# not a trials count and the toy recipe would cost ~68,000 CPU-h. Scope is
# frozen at the mA scan ALONE, per (arm, channel, mHc) column.
python3 python/estimateLEE.py              # -> results/json/lee.All.interp-signal.json
python3 python/plotLEE.py --all            # -> plots/lee/
# --statistic bandpull runs the whole thing off the limit JSONs instead, with
# no Significance fits at all; it is the cross-check, ~0.3 sigma noisier.
# Method, results and caveats: docs/LEE.md.
