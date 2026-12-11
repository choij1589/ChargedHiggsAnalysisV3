# SAMPLES.md — Preprocessed Sample Layout and Production

Deep dive on the preprocessing step: what the preprocessed files contain,
how the shared layout works, and how production jobs are organized.
Summary-level usage lives in `CLAUDE.md` (Procedure 1).

## File Content

Each preprocessed `.root` file holds one TTree per systematic variation —
`Central` plus `{syst}_Up`/`{syst}_Down` trees named after
`configs/systematics.{era}.json` (signal additionally carries theory
variations: PDF members, scale variations). Every tree has double branches:

| Branch | Meaning |
|---|---|
| `mass` | The dimuon mass of the *selected* pairing (see pairing rule) |
| `pT` | The pT of the same selected pairing (must follow `mass`) |
| `mass1`, `mass2` | Both pairings, always stored |
| `weight` | Event weight × normalization (see Weights) |
| `score_{mp}_{signal,nonprompt,diboson,ttZ}` | ParticleNet scores — per-masspoint dirs only |

No selection cuts are applied at preprocess time (output entries = input
skim entries); mass windows and score cuts happen at template time.

## The SR3Mu Pairing Rule

SR3Mu events have two opposite-sign dimuon pairings. The stored `mass`/`pT`
pick one:

- `highM` (higher-mass pairing) **iff `mHc >= 100 && mA >= 60`**
- `lowM` (lower-mass pairing) otherwise

This is a 2D rule, not an mA threshold: MHc160_MA15 is `lowM`,
MHc70_MA60 is `lowM`, MHc100_MA60 is `highM`. SR1E2Mu (and TTZ2E1Mu)
always store `mass1`. Defined in `srspaths.pairing_variant()` (paths),
`preprocess.pairing_for()` (production), `env.sh:srs_pairing_variant()`
(condor wrappers) — keep the three in sync.

## Layout

```
samples/{era}/SR1E2Mu/            shared: bkg + nonprompt + data + ALL signals
samples/{era}/SR3Mu_lowM/         shared, low-pairing variant  + ALL signals
samples/{era}/SR3Mu_highM/        shared, high-pairing variant + ALL signals
samples/{era}/{channel}/{mp}/     ParticleNet per-masspoint (incl. TTZ2E1Mu; mc-signal chain)
samples/{era}/{channel}/MHc{X}/   ParticleNet per-mHc shared-scores dirs (interp arm):
                                  every trained mA of the mHc, ONE shared background
                                  set, every net's score branches (incl. TTZ2E1Mu)
```

- Backgrounds, nonprompt and data are **mass-independent** given the
  pairing, so they are produced once per (era, variant) — not per mass
  point (a ~78x duplication in the per-masspoint scheme).
- Signals live inside the shared dirs as `{masspoint}.root`. SR3Mu signals
  are stored in **both** variants: the template chain reads the point's own
  variant, the other exists for the interpolation study.
- ParticleNet needs per-masspoint dirs regardless: the score branches are
  per-masspoint and the inputs come from `_MHc{X}..._NoHistMode` skims.
  (Standard and NoHistMode skims carry identical events — verified
  empirically by the reproduction test for MHc130_MA90. **Known
  exceptions, found 2026-08-07** by a full standard-vs-NoHistMode
  `Events(_Central)` entry comparison — 41 deficient NoHistMode files
  out of ~4000 checked:
  - **Signals (5 files, MHc145 only)** — Run1E2Mu: MA85/2016postVFP
    (−69%), MA90/2016preVFP (−30%), MA90/2017 (−75%), MA95/2016preVFP
    (−55%); Run3Mu: MA85/2016preVFP (−46%). MA92 and all Run3 eras clean.
  - **Backgrounds (36 files)** — worst in the MHc115 productions:
    `Run3Mu_MHc115` 2017 (10 samples, e.g. WWZ −90%, VBFHToZZTo4L −77%,
    TTTT −56%, WZZ/ZZZ −32/−36%) and 2018 (tWZ_tlepWhad −39%);
    `Run1E2Mu_MHc115` 2018 (tWZ up to −28%, tHW −27%) and 2017 (tWZ/TTTT
    /tZq −1…−4%). `Run2E1Mu_MHc{100,115,130,145,160}`: the identical
    `WZTo3LNu_powheg` deficit in 2022EE/2023/2023BPix (−5/−1/−3%) in all
    five productions (common bad source), plus `Run2E1Mu_MHc145` 2017
    TTHToNonbb (−5%).

  Every ParticleNet per-masspoint dir built from an affected (channel,
  era) under-counts events until those NoHistMode skims are re-produced
  upstream; V3's ParticleNet results used the same inputs. The
  shared-signal/shared-background dirs read standard skims and are
  unaffected. Additionally, one **standard** skim is corrupt (unreadable,
  truncated at 9 MB): `Run1E2Mu_RunSyst_RunTheoryUnc/2023/`
  `TTToHcToWAToMuMu-MHc145_MA100.root` — blocks SR1E2Mu/2023 for
  MHc145_MA100 entirely.)
- An **interpolated mass point** therefore needs only a signal file dropped
  into the existing shared dirs — no background preprocessing at all.

## Weights

Applied per entry, in this exact operation order (floating-point
multiplication is not associative; the order is part of the reproduction
contract): `((weight * scale) [/ 3.0 signal] [* convSF conversion]) * kfactor`.

- Signal: `/ 3.0` normalizes the cross-section to the 5 fb reference.
- Conversion: `convSF` from `Common/Data/ConvSF.json` (era/channel).
- K-factors: `Common/Data/KFactors.json`, exact sample-name matches only.
- Data and nonprompt: weight passes through unchanged.

## Production Modes (`python/preprocess.py`)

| Mode | Inputs | Output |
|---|---|---|
| `--shared-backgrounds [--pairing lowM\|highM]` | standard skims | shared dir: backgrounds, nonprompt, data |
| `--shared-signal --masspoint MP` | standard skims | `{MP}.root` into the shared dir(s); SR3Mu writes both variants |
| `--masspoint MP` (default; ParticleNet-trained only) | `_MHc{X}_NoHistMode` skims | full per-masspoint dir with scores |
| `--shared-scores --mhc MHcX` | `_MHc{X}_NoHistMode` skims | per-mHc shared-scores dir, full systematics (`--central-only` is study-only and marks its output `CENTRAL_ONLY`) |

Implementation: RDataFrame `Define` + `Snapshot` (vectorized). Zero-entry
input trees get an explicit schema-only TTree (RDF Snapshot would write a
branchless tree that downstream readers cannot Filter on).

## Batch Production (`automize/preprocess.sh`)

```bash
./automize/preprocess.sh                      # backgrounds + all mass points
./automize/preprocess.sh --backgrounds-only   # 24 shared-background nodes only
./automize/preprocess.sh --masspoint MP --skip-backgrounds   # one point's signals
./automize/preprocess.sh --skip-particlenet   # shared backgrounds + shared signals only
./automize/preprocess.sh --pnet-scores        # ONLY the per-mHc shared-scores DAG (120 jobs)
```

`./doThis.sh preprocess` runs the production pair (`--skip-particlenet`,
then `--pnet-scores`).

- Shared-background DAG: 8 eras × {SR1E2Mu, SR3Mu:lowM, SR3Mu:highM} =
  24 nodes, run once for the whole analysis.
- Per-masspoint DAG: 16 shared-signal nodes; ParticleNet-trained points add
  24 per-masspoint nodes (SR1E2Mu, SR3Mu, TTZ2E1Mu × 8 eras).
- The wrapper (`scripts/preprocess_wrapper.sh`) mirrors whatever the job
  produced onto pnfs via xrdcp — mode-agnostic.
- A grid proxy must be valid at submission (`voms-proxy-init --voms=cms`).

## Integrity

Per the pnfs silent-loss history: after any (re)production, open every
file before any fit runs. The production gate is
`python/verifyInterpSamples.py` (`--all --mhc N` for the shared signals,
`--pnet --mhc N` for the shared-scores dirs, which also fails on
`CENTRAL_ONLY` markers); `./doThis.sh verify` runs all twelve on condor.
`compareToV3.py --stage samples` (per-tree entry counts and branch sets)
is the V3 reproduction comparator, not a production gate.

## Local Cache (`/d0`)

Template jobs read `samples/` in place, and over the pnfs NFS door every
systematic tree opens its own handle on the same file; under campaign
load those small random reads stall (measured 2026-12-09: ~20 kB/s).
`scripts/stage_local_samples.sh` therefore keeps a local copy at
`$SRS_SAMPLES_CACHE` (`scripts/env.sh`, `/d0/scratch/choij/SRSV4_samples_cache`)
and points `samples` at it:

- copied (adler32-checked): the shared backgrounds/nonprompt/data of every
  era and shared dir (~12 GB) and the per-mHc ParticleNet shared-scores
  dirs (~350 GB) — what every seed job reads;
- symlinked back to pnfs: everything else (signals, per-masspoint dirs).

pnfs stays the source of truth and `/d0` may be purged at any time: run
`./scripts/stage_local_samples.sh --verify` (`./doThis.sh stage`) before
every campaign and rerun the script without `--verify` to rebuild. A
purged file surfaces as `FileNotFoundError` in the job, never silently.
Verification compares every copy's size and adler32 against dCache, so
after a new preprocessing production `--verify` fails on the stale copies
and a plain rerun recopies exactly those.
