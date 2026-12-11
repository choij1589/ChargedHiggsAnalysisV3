# Change log: paper draft V9 → V10

Tags: `PaperV9` (48ecc34266, before) → `PaperV10` (7acc34ede1, after). Both
are local annotated tags. Dates: 2026-12-09 to 2026-12-11.

**In one line:** the Run2 WZ normalization uncertainty went from 7.5% to
12%, and the conversion scale factor was re-measured with it. Every tracked
output that depends on either one was regenerated. The final limits move by
at most +1.3% on the published figure; the median change is 0.0%.

## 1. What changed (inputs)

Everything is in one commit, 38d0ca5e4d. Nothing else in the analysis
changed: templates, binning, datacard layout, signal model and data are
the same.

| Input | Before | After | Scope |
|---|---|---|---|
| `Common/Data/KFactors.json` `Run2/WZTo3LNu_amcatnlo.xsecErr` | 1.075 | **1.12** | TriLepton uncertainty bands, ConvSF prompt subtraction |
| V4 `configs/systematics.{2016preVFP,2016postVFP,2017,2018}.json` `CMS_B2G25013_Norm_WZ_13TeV` (lnN, SR1E2Mu + SR3Mu) | 1.075 | **1.12** | every Run2 datacard column |
| `Common/Data/ConvSF.json`, Run2 `prompt` / `total` (both channels, 4 eras) | see below | re-measured | `central` **unchanged** |
| V4 `CMS_B2G25013_Norm_conversion_SR3Mu` = `round(1 + total, 3)` | 1.246 / 1.280 / 1.196 / 1.182 | 1.247 / 1.280 / 1.197 / 1.183 | 2016preVFP / 2016postVFP / 2017 / 2018 |
| `TriLepton/results/ZG{1E2Mu,3Mu}/{Run2 eras}/ConvSF.json` | | re-measured | source of the above |

The WZ subtraction enters ConvSF only through the prompt-background
uncertainty. Only `prompt` and `total` move, and only slightly:

| ConvSF (`total` uncertainty) | 2016preVFP | 2016postVFP | 2017 | 2018 |
|---|---|---|---|---|
| 1E2Mu | 0.10408 → 0.10414 | 0.10444 → 0.10449 | 0.08487 → 0.08494 | 0.07461 → 0.07468 |
| 3Mu | 0.24567 → 0.24657 | 0.27973 → 0.28031 | 0.19599 → 0.19669 | 0.18175 → 0.18258 |

Run3 is untouched. Its WZ normalization is a shape nuisance
(`_13p6TeV`), and Run3 ConvSF is unchanged.

## 2. What was regenerated

### SignalRegionStudyV4

All of it was rerun on the 12% templates, through `./doThis.sh` steps on
condor. Figures were drawn in the micromamba `Nano` env (ROOT 6.40.02).

| Output | Files | Commit |
|---|---|---|
| Interp-signal templates and datacards, all 2467 Baseline + 150 ParticleNet points | gitignored | — |
| Limit JSONs `results/json/{BR,xsec}/All/limits.All[.ch].Asymptotic.{Baseline,ParticleNet}.interp-signal.json` (2 arms × 3 channels × 2 units; 2467/2467 and 150/150 collected) | 12 | 58a8e1233a |
| Paper figures `plots/Paper/` (combined-mHc limit grid BR/xsec, LR_modified SR + legend, prefit templates MHc130_MA90, b-only postfit; paper + `_preliminary`) | 37 | 58a8e1233a |
| Postfit summaries `plots/postfit_summary/` (every mHc, both arms) | 36 + 180 | 58a8e1233a, a942994689 |
| Per-mHc Brazilian panels, `compareMHc`, 2D maps, V3 overlays, `limit_ratio` (`plots/BR/`, `plots/xsec/`) | 152 + 126 | a942994689 |
| Private-work (thesis) set `plots/PW/`: limit panels incl. single-channel, LR SR + TTZ CR (15 seeds), postfit summaries, prefit templates, significance, LEE | 138 | a942994689 |
| ParticleNet score panels `plots/scores/` | 225 | a942994689 |
| GoF p-value panels `plots/gof/` | 14 | a942994689 |
| Significance (template points + full grid, 7851 fits), `results/json/significance.All.interp-signal.json` | 1 | a942994689 |
| Look-elsewhere `results/json/lee.All.interp-signal{,.Combined}.json`, `plots/lee/` | 2 + 48 | a942994689 |
| Uncertainty breakdown `results/json/breakdown.All.interp-signal.json`, `plots/breakdown/` | 1 + 2 | a942994689 |
| Template-point bundle `results/templates/` (GoF, impacts, pulls, mass, scores, limits, significance at the 7 curated points) | 555 | a942994689 |
| Docs: SIGNIFICANCE, LEE, BREAKDOWN, REPRODUCTION, particlenet/METHOD (numbers); FUNCTIONALITY_SCOPE, SAMPLES, interpolation/WORKFLOW (cleanup) | 8 | a942994689 |

Two hand-made artifacts were redone the way they were first made:

- `results/templates/*/impacts/impacts_All_Combined_page{1,2}.pdf` (ANv15,
  4 points) are pages 1 and 2 of the new full impacts PDF.
- The single-channel PW `limit.All.{SR1E2Mu,SR3Mu}.combineMHc.pdf` keep the
  committed `--ymax 18` ceiling.

### TriLepton

| Output | Files | Commit |
|---|---|---|
| Paper mass figures `plots/Paper/` (paper + preliminary) | 14 | 796f09884b |
| Per-era Run2 data/MC + N-1 plots `plots/{2016preVFP,2016postVFP,2017,2018,Run2}/` (all regions, Central / NoConvSF / HEM variants) | 3327 | 7acc34ede1 |
| Private-work set `plots/PW/` | 210 | 7acc34ede1 |
| Sample and cutflow breakdowns `results/{Run2 eras,Run2}/` | 100 | 7acc34ede1 |
| 2018 `compareHEMVeto` panels | incl. above | 7acc34ede1 |

### SignalOpimize

| Output | Files | Commit |
|---|---|---|
| 2018 `medium_bjets/` and `pt_distributions/` (plots + audit JSONs) | 10 | 4c96fc6db1 |

### Not regenerated, and why

- **Unchanged by construction:**
  - **Signal-only outputs.** These are `fits/`, `closure/`, `plots/closure/`
    and `plots/PW/signal_model/`.
  - **Run3-only outputs**, including TriLepton's Run3 eras.
  - **Central-value-only consumers.** The ConvSF central value and the WZ
    k-factor did not change. This covers SignalOpimize `pt_cut_scan*` and
    `pt_same_ma`, and the TriLepton 2018 `ElectronScEtaPhi` maps.
  - **The frozen V3-reproduction record.** These are `results/repro/` and
    the 2026-08-06 single-point mc-signal JSONs.
  - **TriLepton `logs/`.** They are append-only missing-file logs.
  - **SignalRegionStudyV1–V3.**
- **The one exception:** the AN-only SignalOpimize `plots/2018/loose_bjets/`
  stay at 7.5%. The current samples no longer carry `nB_loose`.

## 3. Impact on the final limits

Ratio new / PaperV9, per mass point, BR. xsec is the same limit times a
constant, so its ratios are identical.

### Published figure (`plots/Paper/Limits/*/limit.All.combineMHc.pdf`)

This is Combined, with ParticleNet inside its mA window and Baseline
outside: 2467 points.

| Quantity | Median | Min | Max | Points with \|Δ\| > 1% |
|---|---|---|---|---|
| Expected (median) | 1.0000 | 0.9902 | 1.0127 (ParticleNet MHc160_MA92p5) | 1 |
| Observed | 1.0000 | 0.9941 | 1.0125 (Baseline MHc160_MA119) | 1 |
| Expected +2σ | 1.0000 | 0.9847 | 1.0113 | 10 |
| Expected −2σ | 1.0000 | 0.9915 | 1.0093 | 0 |

**No change on the paper figure is visible.**

### Per arm and channel (full grids)

| Arm | Channel | exp0 max | exp0 points changed | exp0 \|Δ\| > 1% | obs range |
|---|---|---|---|---|---|
| Baseline | Combined | +1.63% | 116 / 2467 | 12 | −0.76% … +1.25% |
| Baseline | SR1E2Mu | +1.94% | 71 / 2467 | 19 | −0.77% … +0.91% |
| Baseline | SR3Mu | +1.55% | 83 / 2467 | 2 | −0.47% … +0.76% |
| ParticleNet | Combined | +1.27% | 17 / 150 | 1 | −0.59% … +0.45% |
| ParticleNet | SR1E2Mu | +0.99% | 8 / 150 | 0 | −0.44% … +0.42% |
| ParticleNet | SR3Mu | +0.99% | 10 / 150 | 0 | −0.44% … +0.45% |

**Where it moves: the Z peak.** WZ is the dominant prompt background under
the Z, so the larger uncertainty weakens the limit only there.

- **Baseline Combined:** the mean exp0 shift is +0.24% for mA 80–100,
  against +0.01% below mA 80 and +0.04% above mA 100.
- **Baseline points above +1%:** all 12 sit at mA = 90–93. In the paper
  figure they fall inside the ParticleNet window, so none of them is drawn
  there.

**Why most expected limits are bit-identical:** 95% of the Baseline points
(2351 / 2467) give exactly the same expected limit. AsymptoticLimits runs
at `--rRelAcc 0.01`, so a sub-percent change only shows when it crosses a
step of the r search. For the same reason, the few ratios below 1 are
quantization, not a strengthening. The observed limit changes at every
point by a few per-mille in either direction, which is fit-level noise.

### Showcase points (Combined, BR, units of 10⁻⁶)

| Arm | Point | exp0 V9 → V10 | obs V9 → V10 |
|---|---|---|---|
| Baseline | MHc70_MA15 | 0.901 → 0.901 | 0.769 → 0.769 |
| Baseline | MHc100_MA60 | 1.406 → 1.406 | 1.078 → 1.078 |
| Baseline | MHc130_MA90 | 4.894 → 4.937 (+0.9%) | 3.385 → 3.376 |
| Baseline | MHc160_MA155 | 2.425 → 2.425 | 1.624 → 1.625 |
| ParticleNet | MHc100_MA95 | 2.769 → 2.769 | 2.075 → 2.075 |
| ParticleNet | MHc130_MA90 | 3.198 → 3.198 | 2.620 → 2.618 |
| ParticleNet | MHc160_MA85 | 1.599 → 1.599 | 1.932 → 1.931 |

## 4. Impact on secondary results

| Result | Change |
|---|---|
| Local significance (7851 fits) | median \|ΔZ\| 0.0005, p99 0.017 |
| LEE headline (Baseline SR1E2Mu MHc145_MA17p7) | +3.75 local → **+2.09 global**; unchanged (p_global 0.018 → 0.019) |
| Largest Baseline Combined excess | +2.93 → +2.92 local; 0.54σ → 0.57σ global |
| ParticleNet Combined MHc130_MA82p5 | +2.79 local → 1.82σ global; unchanged |
| ParticleNet Combined mHc 115 | 1.75σ → **1.90σ** global. N_0 ladder drops from 2 to 1, local Z unchanged at +2.75 |
| Saturated GoF p-values | ≤ 0.024 shift, e.g. ParticleNet MHc130_MA85 Combined 0.428 → 0.404; ParticleNet seeds below p = 0.05 stay 3/45 |
| Uncertainty breakdown, Baseline MHc130_MA90 | prompt norm 0.169 → 0.175, syst 0.281 → 0.285, r-hat −0.469 → −0.484; other points move by ≤ 0.001 |
| TriLepton data/MC | central predictions unchanged; Run2 uncertainty bands slightly wider where WZ contributes |

The physics conclusions of draft V9 stand: no significant excess, and
limits unchanged to within ~1%.

## 5. Reproducing

- **V4:** `./doThis.sh list`; `./doThis.sh campaign` runs every step from
  `stage` to `bundle`. Collect/plot steps run as one condor job each through
  `scripts/run_python_wrapper.sh`; set
  `SRS_PLOT_ENV=/d0/scratch/choij/micromamba_envs/envs/Nano` for figures.
- **Comparing to the old state:** check out tag `PaperV9`, or the gitignored
  snapshots under `{SignalRegionStudyV4,TriLepton}/BackUps/PaperV9/` and
  `Common/Data/BackUps/PaperV9/`.
- **Full record:** `docs/REPRODUCTION.md`, "Run2 WZ normalization 12%".
