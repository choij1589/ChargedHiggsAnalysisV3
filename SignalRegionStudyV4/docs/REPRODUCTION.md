# REPRODUCTION.md — Exact-Reproduction Test Against V3

V4's acceptance criterion is that its chain reproduces the frozen V3 results
exactly for one mass point, `MHc130_MA90` (present in both the `baseline` and
`particlenet` sets), for both methods. V3 is never re-run: the references are
V3's checked-in `results/json`, its `templates/` tree, and its preprocessed
samples on pnfs.

`python/compareToV3.py` is the comparator and the only V4 file allowed to
read V3 artifacts. `--v3-dir` is required and has no default; it must point
at the V3 module directory. The comparator is not part of any production
workflow and can be retired once the port is blessed.

## Procedure

```bash
source setup.sh

# Step 1: preprocess the test point (24 condor jobs:
#         8 eras x {SR1E2Mu, SR3Mu, TTZ2E1Mu})
./automize/preprocess.sh --mode all --masspoint MHc130_MA90

# Step 2: compare samples (condor job; heavy I/O stays off the login node)
#         submit scripts/compare_wrapper.sh with:
#         --masspoint MHc130_MA90 --v3-dir <V3 dir> --stage samples

# Step 3: templates -> datacards -> validation -> limits -> fitdiag, both methods
# (V4 defaults: extended binning, unblind)
./automize/makeBinnedTemplates.sh --mode all --method Baseline    \
    --fitdiag --pull-fit both --masspoint MHc130_MA90
./automize/makeBinnedTemplates.sh --mode all --method ParticleNet \
    --fitdiag --pull-fit both --masspoint MHc130_MA90

# Step 4: compare templates and limits (light; login node is fine)
python3 python/compareToV3.py --masspoint MHc130_MA90 --v3-dir <V3 dir> --stage templates
python3 python/compareToV3.py --masspoint MHc130_MA90 --v3-dir <V3 dir> --stage limits

# Step 5: side-effect-free single-point collect (does not touch grid JSONs)
python3 python/collectLimits.py --era All --method Baseline \
    --masspoint MHc130_MA90 --output results/repro/limits.single.All.Baseline.json
```

Reports land in `results/repro/<masspoint>.<stage>.json`; exit code is
nonzero on any failure.

## What Is Compared, And How Tightly

| Artifact | Comparison | Tolerance |
|---|---|---|
| `samples/{era}/{ch}/{mp}/*.root` | every tree: entry count + branch set (metadata); `Central` tree: per-branch sum and sum-of-squares | counts exact; sums rtol 1e-9 |
| `datacard.txt` (18 dirs: {Run2,Run3,All} x {SR1E2Mu,SR3Mu,Combined} x 2 methods) | bitwise | zero diff |
| `binning.json`, `categories.json`, `process_list.json`, `lowstat.json`, `background_validation.json`, `threshold*.json`, `background_weights*.json` | parsed-JSON deep equality | exact |
| `shapes.root`, `shapes_original.root` | bin edges exact; per-bin content and error | rtol 1e-12 |
| AsymptoticLimits (6 entries, BR-converted) vs the ROOT outputs inside V3's frozen template dirs | value compare | rtol 1e-6; warn above 1e-10 |
| V3's own template ROOT vs V3 `results/json/BR/...` | reference self-consistency | WARN only (see below) |
| `validation/summary.json` | existence, nonzero size | — |

`workspace.root` is deliberately not checked: V4 produces it only in the
GoF/impacts workflows on the interp-signal seeds, whose datacards have no
V3 counterpart.

The samples metadata check opens every tree of every file — this is the
guard against silently lost or truncated pnfs transfers.

## Verdict For MHc130_MA90 (2026-08-06)

- samples: 512 PASS / 0 FAIL (with the `pT` exception below)
- templates: 212 PASS / 0 FAIL — all 18 datacards bitwise-identical;
  Baseline metadata exact to the last digit; ParticleNet Run3 fit metadata
  within 4e-13 relative (cross-worker noise, below)
- limits: 18 PASS / 0 FAIL — every limit value exactly identical
  (max relative deviation 0.0) to V3's frozen template outputs
- 10 WARN: V3-internal `results/json` staleness (below)

## Known, Accepted Differences

### The `pT` branch

V3's frozen pnfs samples were produced (2026-07-06) before the `pT` branch
was added to V3's own `preprocess.py` for the PTOptimized study. V4 ports
the current code, so every V4 tree carries an extra `pT` branch that the V3
reference lacks. The branch is unused by the Baseline and ParticleNet
template paths, entry counts and all common-branch contents match exactly,
and the comparator whitelists it via `--allow-extra-branches pT` (the
default). Any other branch-set difference still fails the check.

### Cross-worker fit noise (ParticleNet Run3 categories)

V4's Baseline templates reproduced V3 bitwise even on different worker
hosts, but the ParticleNet Run3 categories (low-stat, score-cut fits near
the numerical noise floor) show Minuit/numpy noise of at most 4e-13
relative in fit-derived metadata (bin edges, threshold sensitivities).
Datacards are bitwise-identical and limit values exactly match regardless.
The comparator therefore uses rtol 1e-9 for numeric JSON leaves and bin
edges (`--json-rtol`, `--edge-rtol`) — still far below any real change,
since binning revisions move edges at the percent level.

### V3 `results/json` staleness (WARN, not a V4 failure)

V3's checked-in `results/json` (frozen 2026-07-31) predates V3's final
MHc130_MA90 template rebuild (2026-08-03/04, which included the
merge-race fix from commit `da959af4fb`). For every merged target
(Run2/Run3/All Combined, All SR1E2Mu/SR3Mu) the JSON `obs` values disagree
with V3's own template ROOT outputs by up to ~0.4%; the unmerged targets
agree. V4 exactly reproduces the template ROOT outputs — the current V3
chain — so the comparator's primary limit check uses those, and reports
the JSON disagreement as WARN (`V3 json stale`). Re-collecting V3's
limits from its rebuilt templates would resolve the inconsistency; that
is a V3-side decision.

## Extended Verification (2026-08-07)

Five more points, all on the shared-sample layout, vs V3 frozen outputs:

| Point | Method | Samples | Templates | Limits |
|---|---|---|---|---|
| MHc70_MA15 (lowM) | Baseline | 352/0 | 81/0 (datacards bitwise) | 9/0 |
| MHc100_MA60 | Baseline | 352/0 | 81/0 | 9/0 |
| MHc160_MA155 | Baseline | 352/0 | 81/0 | 9/0 |
| MHc100_MA95 | ParticleNet | 512/0 | 131/0 | 9/0 |
| MHc160_MA85 | ParticleNet | see below | see below | see below |

### MHc160_MA85: stale V3 reference (upstream skim regeneration)

The MHc160 NoHistMode input skims in SKNanoOutput were regenerated after
V3's samples were frozen (2026-07-06): ParticleNet scores differ at ~1e-8
relative (re-inference wobble) and 2022 `others` gained 3 events. Proof
that V4 is faithful: V4's sample content equals **today's** input skim
exactly, while V3's frozen sample carries the old values.

Downstream impact: datacards STILL bitwise identical; a few Run3 shape
bins shift at the ~1% level (the 3 events), threshold sensitivities at
~1e-5, and only the observed limits move (<= 1e-5 relative; all expected
quantiles within tolerance). Not a chain defect — the V3 reference is
stale for this mass point. Any future full-grid production supersedes the
V3 numbers here by construction.

### DCB tail-parameter noise

Cross-worker Minuit noise is <= 4e-13 on x0/sigma_eff but up to ~1.5e-9 on
the DCB tail parameters (alphaL/nL), which do not feed the binning. The
comparator's `--json-rtol` default is 1e-8 (the measured envelope, still
six orders below any real change).

## Drift Triage

Order matters: samples must PASS before template mismatches are meaningful.
The adaptive binning is discretely sensitive — a 1-ulp drift in the DCB fit
can flip a bin edge and produce a structurally different datacard, so
`binning.json` is the first artifact to inspect on any template mismatch.

1. Confirm environment: the comparator prints the ROOT version; everything
   must run under `Common/CMSSW_14_1_0_pre4` (ROOT 6.30). Newer ROOT
   versions are known to segfault template making.
2. Check the executing worker host in `condor/jobs_dag_*/*/logs/*.out`;
   resubmit the failing node once before debugging code.
3. Bisect the offending V4 file against its V3 original (Stage-A files are
   byte-identical modulo the module-name rename; Stage-B diffs are
   deletions-only).

## Conversion Fix: sigma_sig Charge-Conjugation Factor (2026-08-20)

A conversion-level correction in `python/collectLimits._convert`. No
Combine job was rerun; the limits themselves are untouched.

`r = 1` is a visible cross section of 5 fb, defined as
`sigma_sig x 0.5456`, where 0.5456 removes the both-W-hadronic decays and
`sigma_sig = 2 x sigma(pp -> ttbar) x B_sig` is **already** inclusive of
charge conjugation (t -> H+b or tbar -> H-bbar). `B_sig` therefore
carries both factors and `sigma_sig` only the W one. The `xsec` branch
divided by `BR_TTBAR_TO_LEPTON = 2 x 0.5456`, i.e. removed the
charge-conjugation 2 a second time, so every `sigma_sig` published to
date was `sigma_ttbar x B_sig = sigma_sig / 2`. Caught in the
AN-verification pass: `results/json/xsec` / `results/json/BR` came out at
exactly 833.9e3 = sigma_ttbar where the AN equation requires
2 x sigma_ttbar. The `BR` branch was correct and is untouched.

Fixed: the xsec branch now divides by `BR_WW_NONHADRONIC = 0.5456`
alone. `plotLimits2D.DEFAULT_ZRANGE["xsec"]` moved with it, 0.41695-8.339
-> 0.8339-16.678, since it is defined as the image of the fixed BR range
under this conversion and the two maps must stay pixel-for-pixel
comparable. The `--mode` help strings of `collectLimits`/`plotLimits`/
`plotLimits2D` now say `sigma_sig = 2 sigma(ttbar) B_sig in fb`.

Regenerated: the six `results/json/xsec/All/*.interp-signal.json`
(All x {Combined, SR1E2Mu, SR3Mu} x {Baseline, ParticleNet}; 2467/2467
Baseline and 150/150 ParticleNet points parsed on every collect) and all
126 files under `plots/xsec/`, with the `doThis.sh` Step 2 / Step
5 invocations. Gates: **A** the 150 files under `results/json/BR/` and
`plots/BR/` are checksum-identical; **B** every one of the 47 106
regenerated xsec values is bit-exactly twice its pre-fix value, with
identical key sets; **C** xsec/BR = 2 x 833.9e3 = 1.6678e6 fb to 1.3 ulp
(max relative deviation 2.8e-16, the two branches rounding in different
division orders).

Recomputed sigma_sig over the All/Combined interp-signal scan, split as
in the AN:

| region | n | exp0 [fb] | obs [fb] |
|---|---|---|---|
| mA < 82.5 (Baseline) | 2167 | 1.065 - 3.974 | 0.851 - 6.067 |
| 82.5 <= mA <= 97.5 (ParticleNet) | 150 | 1.808 - 8.520 | 1.357 - 11.387 |
| mA > 97.5 (Baseline) | 150 | 2.237 - 4.045 | 1.262 - 5.820 |

The AN's Result.tex still quotes the pre-fix (halved) ranges; that edit
and the figure rebuild happen in the AN session, not here.

## Run2 WZ normalization 12% (2026-12-10)

The Run2 WZ cross-section uncertainty went from 7.5% to 12%
(`CMS_B2G25013_Norm_WZ_13TeV` 1.075 -> 1.12 in `configs/systematics.{2016preVFP,
2016postVFP,2017,2018}.json`, `Common/Data/KFactors.json` Run2
`WZTo3LNu_amcatnlo.xsecErr`). The value is datacard-only: the preprocessed
samples carry `kFactor` alone, so nothing upstream of the templates moved.
The ConvSF subtraction uses `xsecErr`, so ConvSF was re-measured (only Run2
`prompt`/`total` moved; a gate with the old KFactors reproduced the committed
ConvSF byte-for-byte) and the Run2 SR3Mu conversion lnN updated by
`round(1 + total, 3)`: 2016preVFP 1.247, 2017 1.197, 2018 1.183.

Previous state: git tag `PaperV9`, local snapshots in `BackUps/PaperV9/`.

Rerun scope, in two tags:

- **PaperV9 -> 12% paper figures (2026-12-10, commit 58a8e1233a).**
  interp-signal templates + asymptotic limits at all 2467 Baseline and 150
  ParticleNet points (12 DAGs, exit 0), `collectLimits.py` both arms x
  BR/xsec x 3 channels (2467/2467, 150/150), then every `plots/Paper/`
  figure (paper + `_preliminary`).
- **PaperV10 -- everything else (2026-12-11).** No tracked output that depends
  on the WZ normalization or the ConvSF is left at 7.5%. Rerun on the same
  templates: GoF + impacts at every group seed of both arms and
  `plotGoFPValues.py --all`; FitDiagnostics/postfit at every seed and the
  postfit summary at every mHc (Baseline, then ParticleNet); ParticleNet score
  panels at every seed; significance at the template points and over the full
  grid (7851/7851), `estimateLEE.py` (all channels and `--channels Combined`),
  the uncertainty breakdown; every per-mHc `plots/{BR,xsec}` panel,
  `compareMHc`, 2D maps, the V3 overlays and `limit_ratio`; the whole PW set
  (limit panels incl. the single-channel ones, LR, postfit summary, prefit
  templates, significance, LEE); the `results/templates/` bundle. Outside V4:
  TriLepton per-era Run2 + N-1 plots, PW, Run2 sample breakdowns and the 2018
  `compareHEMVeto` panels; SignalOpimize 2018 medium-b-jet and pT plots. Every
  collect/plot step now runs through `./doThis.sh` (step list:
  `./doThis.sh list`).

  Unchanged **by construction**: signal-only outputs (`fits/`, `closure/`,
  `plots/closure/`, `plots/PW/signal_model/`), Run3-only outputs (the WZ
  change and the ConvSF move are Run2 only), the frozen V3-reproduction record
  (`results/repro/` and the single-point mc-signal JSONs
  `results/json/BR/{All,Run2,Run3}/limits.*.{Baseline,ParticleNet}.json`
  from the 2026-08-06 M4 check, which already predate `CMS_eff_e_reco`), and
  V1-V3. **One known exception:** the AN-only SignalOpimize
  `plots/2018/loose_bjets/` plots stay at 7.5% -- the current PromptAnalyzer
  samples no longer carry `nB_loose`, so they cannot be regenerated.

  Secondary results barely move (docs/SIGNIFICANCE.md, LEE.md, BREAKDOWN.md
  carry the 12% numbers): local Z median |dZ| 0.0005 over 7851 fits; the LEE
  headline is unchanged (+3.75 local -> 2.09 global); the one visible change
  is ParticleNet Combined mHc 115, 1.75 -> 1.90 global, from its `N_0` ladder
  dropping 2 -> 1. Breakdown: only Baseline MHc130_MA90 moves (prompt norm
  0.169 -> 0.175). Saturated GoF p-values move by at most 0.024 (ParticleNet
  MHc130_MA85 Combined 0.428 -> 0.404); the ParticleNet seed count below
  p = 0.05 stays 3/45.

  Two hand-made artifacts redone the same way they were first made: the
  ANv15 `results/templates/*/impacts/impacts_All_Combined_page{1,2}.pdf`
  (4 points; nothing in the chain writes them) are pages 1 and 2 of the
  new `impacts_All_Combined.pdf`, split with ghostscript; and the
  single-channel PW `limit.All.{SR1E2Mu,SR3Mu}.combineMHc.pdf` keep the
  committed `--ymax 18` ceiling (measured from the PaperV9 PDF; now
  recorded in `doThis.sh limits`).

Effect, new/PaperV9 over the full grid (Combined): exp0 median 1.000, range
0.990-1.016 (Baseline) / 1.000-1.013 (ParticleNet); obs 0.992-1.013. Largest
single-channel shift +1.9% (Baseline SR1E2Mu exp0). Ratios below 1 are the
`--rRelAcc 0.01` quantization, not physics.

Figures were redrawn with the micromamba `Nano` env (ROOT 6.40.02, cmsstyle
0.5.0); PaperV9 was ROOT 6.34.04 (retired miniconda). Ink extents agree to
1-2 px at 60 dpi. The PaperV9 TriLepton `TTZ2E1Mu/ZCand_mass_preliminary.pdf`
was stale (80-100 GeV zoom from older code); the new one has the paper
panel's 60-120 GeV range. TriLepton paper panels are drawn with
`--no-legends` (standalone legend panels), the preliminary ones with in-plot
legends.
