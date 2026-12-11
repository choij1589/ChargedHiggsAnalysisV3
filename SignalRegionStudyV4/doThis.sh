#!/bin/bash
# SignalRegionStudyV4 runbook -- the full production chain as runnable steps.
#
#   ./doThis.sh list                  # steps, in chain order
#   ./doThis.sh <step> [<step> ...]   # run steps in the order given
#   ./doThis.sh campaign              # every step from `stage` to `bundle`
#   ./doThis.sh --dry-run <step>      # print what would run, submit nothing
#
# Each step SUBMITS its condor work and WAITS for it: DAG steps block until
# every DAG of the driver's job dir has exited (and fail on a nonzero exit),
# and every collect/plot step runs as one condor job through
# scripts/run_python_wrapper.sh -- no ROOT work on the login node. A step
# can take hours; run long chains under nohup/tmux.
#
# Deep dives: CLAUDE.md (procedures), docs/, docs/interpolation/.
# Unblind is the default everywhere.
# Layout: templates/{masspoint}/{method}/{mc-signal,interp-signal}/{era}/{channel}
#         (interp-signal group members nest under their seed: .../points/{member}).
#
# Environment for the collect/plot jobs: CMSSW by default. The committed
# figure set (tag PaperV10) was drawn with the micromamba Nano env; to
# reproduce it byte-for-byte in layout, export
#   SRS_PLOT_ENV=/d0/scratch/choij/micromamba_envs/envs/Nano
# before running the plot steps (figures are not portable between ROOT builds).
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$MODULE_DIR"
set +u
source ./setup.sh > /dev/null
set -u
cd "$MODULE_DIR"

DRY_RUN=false
POLL_SECONDS=120

BASELINE_MHC=(70 85 100 115 130 145 160)
PNET_MHC=(100 115 130 145 160)

# Points of the observed-significance step: the template points' companions
# -- the extremes of the obs/exp sweep over the scan (2026-08-18,
# docs/SIGNIFICANCE.md). Re-derive the list before reusing it on new data:
# the extremes are a property of the data, not of the code.
SIG_POINTS=(--point Baseline:MHc145_MA17p5 --point Baseline:MHc160_MA17p5
            --point Baseline:MHc115_MA18   --point Baseline:MHc85_MA23p4
            --point Baseline:MHc160_MA39   --point Baseline:MHc100_MA44
            --point ParticleNet:MHc130_MA82p5 --point ParticleNet:MHc160_MA97p5)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
log() { echo "[doThis $(date '+%F %T')] $*"; }

# Wait until every DAG under a driver's job dir has exited; fail on nonzero.
wait_dags() {
    local job_dir=$1
    local dags
    mapfile -t dags < <(ls "$job_dir"/*/dag.dag)
    log "waiting for ${#dags[@]} DAG(s) in $job_dir"
    while :; do
        local n_exited=0 bad=() running
        # Working dirs of the DAGMan (scheduler-universe) jobs still queued:
        # a DAG listed here is running even if an older EXITING line from a
        # previous (rescue) run is in its dagman.out.
        running=$(condor_q -constraint 'JobUniverse == 7' -af Iwd 2>/dev/null || true)
        for dag in "${dags[@]}"; do
            local out="$dag.dagman.out" last dir
            dir=$(dirname "$dag")
            grep -qxF "$dir" <<< "$running" && continue
            last=$(grep -o "EXITING WITH STATUS [0-9]*" "$out" 2>/dev/null | tail -1 || true)
            [[ -n "$last" ]] || continue
            n_exited=$((n_exited + 1))
            [[ "$last" == "EXITING WITH STATUS 0" ]] || bad+=("$dag: $last")
        done
        if (( n_exited == ${#dags[@]} )); then
            if (( ${#bad[@]} )); then
                printf 'FAILED: %s\n' "${bad[@]}" >&2
                echo "Fix and resubmit the rescue DAGs (condor_submit_dag <dag>), then rerun the step." >&2
                exit 1
            fi
            log "all DAGs in $job_dir exited 0"
            return
        fi
        sleep "$POLL_SECONDS"
    done
}

# Run an automize/ driver, then wait for the DAGs it submitted.
run_driver() {
    log "driver: $*"
    if $DRY_RUN; then
        "$@" --dry-run
        return
    fi
    local out job_dir
    out=$("$@" 2>&1 | tee /dev/stderr)
    job_dir=$(sed -n 's/^Generated DAGMan workflows in: //p' <<< "$out" | tail -1)
    [[ -n "$job_dir" && -d "$job_dir" ]] || { echo "ERROR: no job dir reported by $1" >&2; exit 1; }
    wait_dags "$job_dir"
}

# Run python/shell commands (one per argument) as ONE condor job and wait.
on_condor() {
    local label=$1; shift
    local memory_mb=${MEMORY_MB:-16384}
    if $DRY_RUN; then
        log "[dry-run] condor job '$label':"; printf '    %s\n' "$@"
        return
    fi
    local job_dir="$MODULE_DIR/condor/jobs_doThis_${label}_$(date +%Y%m%d_%H%M%S)_$$"
    mkdir -p "$job_dir"
    printf '%s\n' "$@" > "$job_dir/commands.txt"
    local env_line=""
    [[ -n "${SRS_PLOT_ENV:-}" ]] && env_line="environment = \"SRS_PLOT_ENV=$SRS_PLOT_ENV\""
    cat > "$job_dir/job.sub" <<EOF
universe = vanilla
executable = $MODULE_DIR/scripts/run_python_wrapper.sh
arguments = $job_dir/commands.txt
output = $job_dir/job.out
error = $job_dir/job.err
log = $job_dir/job.log
request_memory = $memory_mb
getenv = False
should_transfer_files = NO
$env_line
queue
EOF
    log "condor job '$label' ($# command(s)) -> $job_dir"
    (cd "$job_dir" && condor_submit job.sub > /dev/null)
    condor_wait "$job_dir/job.log" > /dev/null
    local rc
    rc=$(grep -o "return value [0-9]*" "$job_dir/job.log" | tail -1 | awk '{print $3}')
    if [[ "$rc" != "0" ]]; then
        echo "ERROR: condor job '$label' failed (exit ${rc:-?}); see $job_dir/job.{out,err}" >&2
        exit 1
    fi
    log "condor job '$label' finished OK"
}

# ---------------------------------------------------------------------------
# Step: preprocess  (docs/SAMPLES.md) -- writes pnfs samples/
# ---------------------------------------------------------------------------
# Shared backgrounds are mass-independent and produced once (24 jobs); the
# per-masspoint DAGs add the shared signals in BOTH SR3Mu pairing variants
# (the interpolation chain needs both); --pnet-scores writes the per-mHc
# ParticleNet shared-scores dirs with full systematics (120 jobs).
# BEFORE overwriting samples/ with a new production, preserve the old tree
# (rename on the same dCache filesystem -- instant, no data copied):
#   mv $PNFS_USER_BASE/SignalRegionStudyV4/samples{,_backup_$(date +%Y%m%d)}
step_preprocess() {
    voms-proxy-info --exists --valid 2:00 \
        || { echo "ERROR: needs a grid proxy: voms-proxy-init --voms=cms" >&2; exit 1; }
    run_driver ./automize/preprocess.sh --skip-particlenet
    run_driver ./automize/preprocess.sh --pnet-scores
}

# ---------------------------------------------------------------------------
# Step: verify  -- anti-truncation gate on the pnfs samples. NOT optional:
# concurrent xrdcp to pnfs has silently truncated samples before. Opens every
# file; fails on CENTRAL_ONLY markers.
# ---------------------------------------------------------------------------
step_verify() {
    local cmds=() mhc
    for mhc in "${BASELINE_MHC[@]}"; do cmds+=("python3 python/verifyInterpSamples.py --all --mhc $mhc"); done
    for mhc in "${PNET_MHC[@]}";     do cmds+=("python3 python/verifyInterpSamples.py --pnet --mhc $mhc"); done
    on_condor verify "${cmds[@]}"
}

# ---------------------------------------------------------------------------
# Step: stage  -- the /d0 cache of the shared samples (scripts/env.sh
# SRS_SAMPLES_CACHE). pnfs is the source of truth and /d0 may be purged, so
# every campaign starts by verifying it; rebuild with
#   ./scripts/stage_local_samples.sh            (copies ~360 GB, idempotent)
# ---------------------------------------------------------------------------
step_stage() {
    log "verifying the local samples cache"
    $DRY_RUN || ./scripts/stage_local_samples.sh --verify
}

# ---------------------------------------------------------------------------
# Step: interpolation  (docs/interpolation/WORKFLOW.md) -- REBUILDS the
# frozen model (fits/, closure/interpolation/, closure/pnet/, configs/
# *interpolation_uncertainties.json). Not part of `campaign`: run it only
# when the signal samples or the model change, and review the diffs of the
# tracked outputs before anything downstream.
# ---------------------------------------------------------------------------
# Every mA dependence is ONE (mHc, mA) surface across all seven studies, so
# the Baseline chain runs in three passes with hard barriers.
step_interpolation() {
    run_driver ./automize/interpolation.sh --all --stop-after fit-frozen
    run_driver ./automize/interpolation.sh --all --start-from polynomials --stop-after yields
    run_driver ./automize/interpolation.sh --all --start-from yield-model
    run_driver ./automize/interpolation.sh --loo --all
    on_condor interp_export \
        "python3 python/exportInterpUncertainties.py --loo --all --pooled --write-config" \
        "python3 python/plotInterpSurfaces.py --all" \
        "python3 python/plotInterpNuisances.py" \
        "python3 python/plotInterpResiduals.py --all"
    # ParticleNet arm: ONE 27-node study DAG (thresholds -> shapes/yields ->
    # eps model -> export -> template closure -> summary).
    run_driver ./automize/pnetInterpolation.sh --all
}

# ---------------------------------------------------------------------------
# Step: templates  -- interp-signal templates + datacards + asymptotic limits
# at every scan point: 2467 Baseline (configs/grid.json, 572 groups) and 150
# ParticleNet (configs/pnet_grid.json, 15 groups). Per point All x
# {SR1E2Mu, SR3Mu, Combined}; one full validation per group at the seed.
# ---------------------------------------------------------------------------
step_templates() {
    run_driver ./automize/interpTemplates.sh --all
    run_driver ./automize/interpTemplates.sh --all --method ParticleNet
}

# ---------------------------------------------------------------------------
# Step: limits  -- collect both units per channel, then every limit plot.
# Check parsed/total in the job log: 2467 (Baseline) and 150 (ParticleNet)
# -- collectLimits.py skips-and-logs missing points.
# ---------------------------------------------------------------------------
step_limits() {
    local cmds=() mode ch mhc q method
    for mode in BR xsec; do
        for method in Baseline ParticleNet; do
            for ch in Combined SR1E2Mu SR3Mu; do
                cmds+=("python3 python/collectLimits.py --era All --channel $ch --method $method --signal-source interp-signal --mode $mode")
            done
        done
    done
    on_condor collect_limits "${cmds[@]}"

    cmds=()
    for mode in BR xsec; do
        for ch in Combined SR1E2Mu SR3Mu; do
            for mhc in "${BASELINE_MHC[@]}"; do
                cmds+=("python3 python/plotLimits.py --era All --channel $ch --method Baseline --signal-source interp-signal --mode $mode --mhc $mhc")
            done
            # A ParticleNet panel stitches its window onto the SAME channel's
            # Baseline scan for the off-window regions.
            for mhc in "${PNET_MHC[@]}"; do
                cmds+=("python3 python/plotLimits.py --era All --channel $ch --method ParticleNet --signal-source interp-signal --mode $mode --mhc $mhc")
            done
            cmds+=("python3 python/plotLimits.py --era All --channel $ch --method Baseline --signal-source interp-signal --mode $mode --compare-mhc")
            # 2D maps: column style (default) and the Delaunay --interpolate-mhc
            # rendering; fixed colour scale per mode for every channel.
            for method in Baseline ParticleNet; do
                for q in exp0 obs; do
                    cmds+=("python3 python/plotLimits2D.py --era All --channel $ch --method $method --signal-source interp-signal --mode $mode --quantity $q")
                    cmds+=("python3 python/plotLimits2D.py --era All --channel $ch --method $method --signal-source interp-signal --mode $mode --quantity $q --interpolate-mhc")
                done
            done
        done
        # Thesis (private-work) per-mHc panels -> plots/PW/Limits/{BR,xsec}/All/
        for mhc in "${BASELINE_MHC[@]}"; do
            cmds+=("python3 python/plotPaperLimit.py --era All --method Baseline --mhc $mhc --mode $mode --private-work")
        done
        for mhc in "${PNET_MHC[@]}"; do
            cmds+=("python3 python/plotPaperLimit.py --era All --method ParticleNet --mhc $mhc --mode $mode --private-work")
        done
    done
    # Thesis single-channel set (BR only): combined-mHc grid per channel (its own
    # ceiling, 18 as in the committed thesis figure: the single-channel
    # ParticleNet MHc100 +2sigma band reaches 14.2 eμμ / 17.0 μμμ) ->
    # plots/PW/Limits/BR/All/, and per-mHc panels -> plots/PW/Limits/BR/{channel}/
    # (Baseline where there is no ParticleNet arm, ParticleNet elsewhere).
    for ch in SR1E2Mu SR3Mu; do
        cmds+=("python3 python/plotPaperLimit.py --era All --channel $ch --combine-mhc --mode BR --private-work --ymax 18")
        for mhc in 70 85; do
            cmds+=("python3 python/plotPaperLimit.py --era All --channel $ch --method Baseline --mhc $mhc --mode BR --private-work")
        done
        for mhc in "${PNET_MHC[@]}"; do
            cmds+=("python3 python/plotPaperLimit.py --era All --channel $ch --method ParticleNet --mhc $mhc --mode BR --private-work")
        done
    done
    # ParticleNet / Baseline limit ratio across the window -> plots/BR/All/
    cmds+=("python3 python/plotLimitRatios.py")
    # Supplementary: Combined per-mHc panels with the frozen V3 direct-MC
    # limits overlaid (validation-only; reads V3 results/json alone).
    for mhc in "${BASELINE_MHC[@]}"; do
        cmds+=("python3 python/plotLimitsCompareV3.py --v3-dir ../SignalRegionStudyV3 --method Baseline --mhc $mhc")
    done
    for mhc in "${PNET_MHC[@]}"; do
        cmds+=("python3 python/plotLimitsCompareV3.py --v3-dir ../SignalRegionStudyV3 --method ParticleNet --mhc $mhc")
    done
    on_condor limit_plots "${cmds[@]}"
}

# ---------------------------------------------------------------------------
# Step: gof  -- saturated b-only GoF (500 toys / 5 batches) at All x 3
# channels and combineTool impacts at All/Combined, per group seed, both
# arms; then ONE p-value panel per mHc carrying both arms.
# ---------------------------------------------------------------------------
step_gof() {
    run_driver ./automize/interpGofImpacts.sh --all
    run_driver ./automize/interpGofImpacts.sh --all --method ParticleNet
    on_condor gof_pvalues "python3 python/plotGoFPValues.py --all"
}

# ---------------------------------------------------------------------------
# Step: scores  -- ParticleNet score panels at every seed ({Run2,Run3,All} x
# {SR1E2Mu,SR3Mu,Combined} + TTZ2E1Mu CR), promoted to plots/scores/.
# ---------------------------------------------------------------------------
step_scores() {
    run_driver ./automize/pnetScorePlots.sh --all
    on_condor collect_scores "python3 python/collectPnetScorePlots.py"
}

# ---------------------------------------------------------------------------
# Step: fitdiag  -- FitDiagnostics + prefit/postfit + pulls per group seed,
# both arms (All/Combined).
# ---------------------------------------------------------------------------
step_fitdiag() {
    run_driver ./automize/interpFitDiag.sh --all --method ParticleNet   # 15 seeds
    run_driver ./automize/interpFitDiag.sh --all                        # 572 seeds
}

# ---------------------------------------------------------------------------
# Step: postfit  -- stitched per-mHc summaries -> plots/postfit_summary/,
# then the thesis versions. ORDER MATTERS: a ParticleNet panel stitches the
# Baseline seeds and reads THEIR caches, so Baseline runs first.
# ---------------------------------------------------------------------------
step_postfit() {
    run_driver ./automize/postfitSummary.sh --all
    run_driver ./automize/postfitSummary.sh --all --method ParticleNet
    local pw=(--private-work --output-dir plots/PW/postfit_summary --eras All
              --channels SR1E2Mu SR3Mu --signal-source interp-signal --fit-type b --plot-only)
    local cmds=(
        "python3 python/plotPostfitSummary.py ${pw[*]} --mhc 70 85 --methods Baseline"
        "python3 python/plotPostfitSummary.py ${pw[*]} --mhc ${PNET_MHC[*]} --methods ParticleNet"
    )
    # Thesis pre-fit template panels -> plots/PW/templates_prefit/{[PNet_]mp}/.
    # Only the {Run2,Run3} x {SR1E2Mu,SR3Mu} panels are tracked; the plotter
    # also writes All_* / *_Combined variants, which are not.
    local mp
    for mp in MHc70_MA15 MHc100_MA60 MHc130_MA90 MHc160_MA155; do
        cmds+=("python3 python/plotPostfitMass.py --era All --masspoint $mp --method Baseline --signal-source interp-signal --private-work")
    done
    cmds+=("python3 python/plotPostfitMass.py --era All --masspoint MHc130_MA90 --method ParticleNet --signal-source interp-signal --private-work")
    on_condor postfit_pw "${cmds[@]}"
}

# ---------------------------------------------------------------------------
# Step: paper  -- publication PDFs -> plots/Paper/ (paper + _preliminary),
# plus the thesis LR panels -> plots/PW/LR_modified/. Needs: limits, scores
# (score caches of the three showcase seeds), fitdiag (MHc130_MA90
# ParticleNet), postfit (mHc160 caches).
# ---------------------------------------------------------------------------
step_paper() {
    local cmds=(
        # LR_modified, SR only, at MHc160_MA85 / MHc130_MA90 / MHc100_MA95;
        # 2x2 paper layout with the legend published once (legend.pdf).
        "python3 python/plotPaperLRModified.py --masspoint all --standalone-legend"
        "python3 python/plotPaperLRModified.py --preliminary"
        # Pre-fit / B-only / S+B mass templates per {Run2,Run3} x channel.
        "python3 python/plotPaperTemplates.py --masspoint MHc130_MA90 --method ParticleNet"
        "python3 python/plotPaperTemplates.py --masspoint MHc130_MA90 --method ParticleNet --preliminary"
        # ONE stitched b-only spectrum over the whole mA reach (mHc160).
        "python3 python/plotPaperPostfitSummary.py"
        "python3 python/plotPaperPostfitSummary.py --preliminary"
        # Limits: the combined-mHc grid, both units.
        "python3 python/plotPaperLimit.py --era All --combine-mhc --mode BR"
        "python3 python/plotPaperLimit.py --era All --combine-mhc --mode xsec"
        "python3 python/plotPaperLimit.py --era All --combine-mhc --mode BR --preliminary"
        "python3 python/plotPaperLimit.py --era All --combine-mhc --mode xsec --preliminary"
        # Thesis LR panels, SR + TTZ CR: the three paper points and all 15 nets.
        "python3 python/plotPaperLRModified.py --private-work"
        "python3 python/plotPaperLRModified.py --private-work --masspoint pnet-seeds"
    )
    on_condor paper "${cmds[@]}"
}

# ---------------------------------------------------------------------------
# Step: significance  -- observed local Z (uncapped) at the curated points,
# merged into results/json/significance.All.interp-signal.json.
# ---------------------------------------------------------------------------
step_significance() {
    run_driver ./automize/significance.sh --template-points "${SIG_POINTS[@]}"
    on_condor collect_significance \
        "python3 python/collectSignificance.py --template-points ${SIG_POINTS[*]}"
}

# ---------------------------------------------------------------------------
# Step: breakdown  -- grouped sigma(r) breakdown at the template points
# (7 x 8 nodes; shared best-fit snapshot, per-point scan range).
# ---------------------------------------------------------------------------
step_breakdown() {
    run_driver ./automize/breakdown.sh --template-points
    on_condor breakdown \
        "python3 python/collectBreakdown.py --template-points" \
        "python3 python/plotBreakdown.py"
}

# ---------------------------------------------------------------------------
# Step: lee  -- Z at every scan point (7401 + 450 nodes), Gross-Vitells
# trials estimate, plots. Merges into the same significance JSON.
# ---------------------------------------------------------------------------
step_lee() {
    run_driver ./automize/significance.sh --grid
    run_driver ./automize/significance.sh --pnet-grid
    on_condor lee \
        "python3 python/collectSignificance.py --grid --pnet-grid" \
        "python3 python/estimateLEE.py" \
        "python3 python/estimateLEE.py --channels Combined" \
        "python3 python/plotLEE.py --all" \
        "python3 python/plotLEE.py --all --private-work" \
        "python3 python/plotLEE.py --all --private-work-an"
    # --private-work -> plots/PW/significance/; --private-work-an -> plots/PW/lee/
}

# ---------------------------------------------------------------------------
# Step: closure  -- MC vs interpolated template on the production binning at
# the 78 Baseline / 17 ParticleNet MC points. Signal-only: independent of
# every background systematic, so a background-side change never needs it.
# ---------------------------------------------------------------------------
step_closure() {
    run_driver ./automize/templateClosure.sh --method Baseline
    run_driver ./automize/templateClosure.sh --method ParticleNet
    on_condor collect_closure "python3 python/collectTemplateClosure.py"
}

# ---------------------------------------------------------------------------
# Step: bundle  -- promote the template points' diagnostics into
# results/templates/ (needs limits, gof, fitdiag, scores, significance,
# breakdown). Exits 1 listing every missing source.
# ---------------------------------------------------------------------------
step_bundle() {
    on_condor bundle "python3 python/collectTemplatePlots.py"
}

# ---------------------------------------------------------------------------
# Not production -- kept for reference:
#   direct-MC chain:  ./automize/makeBinnedTemplates.sh --mode all --method Baseline --fitdiag --pull-fit both
#   V3 reproduction:  submit scripts/compare_wrapper.sh --masspoint MHc130_MA90 \
#                       --v3-dir ../SignalRegionStudyV3 --stage all   (docs/REPRODUCTION.md)
# ---------------------------------------------------------------------------

ALL_STEPS=(preprocess verify stage interpolation templates limits gof scores
           fitdiag postfit paper significance breakdown lee closure bundle)
CAMPAIGN_STEPS=(stage templates limits gof scores fitdiag postfit paper
                significance breakdown lee bundle)

usage() {
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "Steps (chain order): ${ALL_STEPS[*]}"
    echo "campaign = ${CAMPAIGN_STEPS[*]}"
}

steps=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true ;;
        -h|--help|list) usage; exit 0 ;;
        campaign) steps+=("${CAMPAIGN_STEPS[@]}") ;;
        *)
            if [[ " ${ALL_STEPS[*]} " == *" $1 "* ]]; then steps+=("$1")
            else echo "ERROR: unknown step '$1' (./doThis.sh list)" >&2; exit 1; fi ;;
    esac
    shift
done
(( ${#steps[@]} )) || { usage; exit 1; }

for s in "${steps[@]}"; do
    log "=== step: $s"
    "step_$s"
done
log "done: ${steps[*]}"
