# RUNBOOK — running this on a rented GPU

Written for someone who has **not** worked on this project and is running it on
a machine that is not the one it was developed on. Follow it top to bottom.

Everything before Step 4 is free and takes about fifteen minutes. **Do all of it
before you start paying for a GPU.**

---

## 0. What you are running

For each tooth position in a CBCT scan, the model predicts three things:

| Head | Kind | Question |
|---|---|---|
| `needs_implant` | binary | Is this site missing a tooth that should be replaced? |
| `available_height_mm` | **millimetres** | How much bone is there, crest to nerve? |
| `ridge_width_mm` | **millimetres** | How wide is the ridge? |

**Feasibility is not predicted — it is computed afterwards**, from the two
millimetre outputs and the thresholds in the config. That is deliberate: the
12 mm rule decides the verdict -- a 2 mm change to it moves about one site in
six that needs an implant -- and applying it at inference means
revising it is a re-score rather than five folds of retraining. `train.py`
prints the whole threshold sweep.

It is a 3D Vision Transformer written from scratch, plus seven explainability
methods also written from scratch. Explanations are scored against the inferior
alveolar canal: if the model says *"not feasible, nerve too close"*, we check
whether the explanation actually points at the nerve.

**Scope is the lower jaw only.** Of the sites that need an implant, 92.7% are
measurable in the mandible (837 of 903) and 1.5% in the maxilla (41 of 2,688) --
after an upper tooth is lost the ridge resorbs and ToothFairy3's `UpperJaw` mask
does not cover the remnant. Excluded on purpose; a finding, not an oversight.
See `README.md`.

---

## 1. Machine you need

| | Minimum | Why |
|---|---|---|
| GPU | 16 GB VRAM | 96³ patches at batch 64. 24 GB lets you raise the batch size |
| Disk | **80 GB free** | 28 GB dataset + 26.4 GB cache + checkpoints and headroom |
| RAM | 32 GB | cache building holds whole volumes in memory |
| Python | **3.12** | the one version gated in CI. Older is refused; newer is not tested |

**The cache is 26.4 GB over 522 volumes and builds in about 19 minutes** —
measured on the rented box during the fold-0 run, over the whole cohort. It is
float16 at native 0.3 mm; this pipeline deliberately does *no* downsampling, and
scans average ~50.6 MB.

This line used to read "~100 MB per scan × 532 ≈ 52 GB", and that was wrong in a
way worth keeping on the page. It was extrapolated from the 14 scans cached on
the development machine — which are the first 14 in alphabetical order, all of
them from the `ToothFairy3F` cohort, and F scans are among the largest at
512x512x262. The cohort is 63 F, 411 P and 48 S across the 522 usable scans, so
a head-of-list sample drawn entirely from the smallest and largest-file
sub-cohort overestimated the mean by a factor of two.

`src/xai/runner.py` already carries the same lesson for a different reason:
*"Head-truncation (`ids[:n]`) is not a sample."* It applies to disk estimates as
much as to case selection. Whatever figure you are working from, run `du -sh`
against a few hundred real files before you rent to it.

---

## 2. Setup

```bash
git clone https://github.com/AGB2210/Adaptive-Multi-XAI-3D-ViT-for-Dental-Implant-Diagnosis-Support.git capstone-code
cd capstone-code
git checkout "$(git tag -l 'v*' --sort=-v:refname | head -1)"
python --version                      # 3.12
python -m venv .venv && source .venv/bin/activate
```

**Python 3.12, not whatever the image ships.** It is the only version the code
is tested on. Every pipeline script refuses an older one on its first import; a
newer one runs but nothing gates it. If `python --version` prints something
else, build the environment from 3.12
instead of the last line above -- `conda create -n capstone python=3.12` and
`conda activate capstone`, or `uv venv --python 3.12`.

**Take the latest tag, not `main`.** That second line picks it for you --
`git tag -l --sort=-v:refname` orders tags by version rather than by date, so
`head -1` is the highest, not the most recently pushed. Confirm what you got:

```bash
cat VERSION
```

Every expected number below is checked against the code you just cloned, so a
newer tag will still agree with it -- and where a number has moved, the command
that produces it is given beside it so you can see the current value rather than
trust this page. **Do not go backwards.** The older tags answer a different
question: v1.0.0's labels are wrong, and v2.0.0 classifies feasibility instead
of measuring it, so nothing here would match.

`main` is fine too if you want work that is not yet released; expect the counts
below to have moved and read them as approximate.

On Windows the activate line is `.venv\Scripts\activate` instead.

Install torch **first**, matched to the box's CUDA version — check it with
`nvidia-smi`, then take the matching command from https://pytorch.org.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```bash
pip install -r requirements.txt
```

**What has to match the machine the files go back to, and what does not.**
The checkpoints are opened there by the inference app, on a different build of
everything. Three things carry across, and they are the only three:

| | On the machine that wrote this | What you need |
|---|---|---|
| Python | 3.12.10 | **3.12**, any patch release |
| PyTorch | 2.12.1, CUDA 12.6 | **2.2 or newer, any CUDA build.** A checkpoint is a dictionary of tensors and plain numbers, which every such version reads and writes alike |
| NumPy | 2.3.5 | **2.0 or newer** -- `requirements.txt` already insists |

You do not need to match the rest, and you do not need to report any of it:
section 6's pack command writes your Python, PyTorch, CUDA, GPU and package
versions into the archive, and the receiving machine loads every checkpoint
with its own build before anyone relies on one.

Point the code at the dataset. **No path is committed anywhere in this repo**;
this env var is the only way it finds data.

```bash
export TOOTHFAIRY3_ROOT=/path/to/ToothFairy3
```

On Windows PowerShell that is `$env:TOOTHFAIRY3_ROOT = "C:\path\to\ToothFairy3"`.

The directory must contain `imagesTr/` and `labelsTr/`. Confirm it resolves:

```bash
python -c "import os,glob; r=os.environ['TOOTHFAIRY3_ROOT']; print(len(glob.glob(r+'/imagesTr/*.nii.gz')), 'volumes')"
```

Expect **532**.

---

## 3. Prove it works before you pay

```bash
python -m pytest -q
```

**Everything must pass and nothing may fail.** Don't check the count against a
number written here -- it only goes up as tests are added, and a runbook that
tells you to halt on `385 passed` because it was written at 380 wastes your
time. `0 failed` is the gate.

**Two skips are expected, and following this runbook will not clear them.** The
summary line ends `2 skipped`, and that is correct. One checks that the **1 mm
whole-volume cache** is correctly detected as stale against the 256 config, and
it skips when that cache is absent. Nothing on this run list builds it -- step
4b builds the *site* cache, `artifacts_sites/cache/`, which is a different
directory for a different task. The 1 mm cache belongs to the superseded
whole-volume pipeline, so on a machine set up for the site task this test skips
permanently and correctly. The other is `tests/test_browser.py`, which drives a
real browser through Playwright and skips where Playwright is not installed;
`requirements.txt` does not install it (README, "Browser tests"). CI reports
the same two skips for the same reasons. Any *other* skip is worth asking about.

```bash
python scripts/check_imports.py
```

Must exit 0 -- it imports every module in `src/` and `scripts/` and fails on the
first one that cannot be loaded, which is how a missing dependency shows up
before it costs you GPU hours. The module count it prints is informational.

```bash
python scripts/train.py --config configs/sites_smoke.yaml --synthetic
```

That trains on planted-signal data in about 30 seconds and needs no dataset at
all. It must finish and report a val macro AUROC **above 0.5**. If it does not,
the install is broken — stop and fix it, because nothing downstream will work
either.

Then the real smoke gate, which does use the dataset:

```bash
python scripts/build_implant_labels.py --config configs/sites_smoke.yaml --limit 14
```

```bash
python scripts/build_site_cache.py --config configs/sites_smoke.yaml --limit 14
```

```bash
python scripts/train.py --config configs/sites_smoke.yaml --num-workers 0
```

```bash
python scripts/run_xai.py --config configs/sites_smoke.yaml --checkpoint artifacts_sites/runs/vit3d/best.pt
```

```bash
python scripts/pack_handback.py --check-only
```

That last one loads the smoke checkpoint the way the app will, and it must
report `0 problem(s)` with `runs/vit3d/best.pt` under `ok`. If the app would
refuse a checkpoint this machine writes, this is where you find out, for free.
The long `MISSING` list is expected: the smoke gate trains no fold.

> **Read the exit codes, not the tables.** This is 14 scans for 1 epoch. Its
> AUROC, its deletion curves and its enrichment numbers are all noise, and
> quoting any of them would be a mistake. It exists only to prove the pipeline
> runs end to end. Thirteen real bugs were found this way — none of which the
> unit tests caught, because they all lived in the seams between scripts.

Delete `artifacts_sites/runs/` before the real run, so smoke checkpoints cannot
later be mistaken for results.

---

## 4. The real run

### What this run is for

The August run trained all five folds and ran every analysis, and for six weeks
what had come back was a report. **On 11 October most of it arrived** (`REPORT.md`
C8q): the August fold-0 checkpoint, every result file of the 30-31 August
measurement run as rows, and a new fold 0 trained at v3.11.0 on the rebuilt
labels. The August machine itself is gone, and with it the August checkpoints
for folds 1-4.

So what a run is for has narrowed. **It exists to bring back the three things
that are still not held as files:**

> **All three came back (19 November).** October folds 1-4 were trained at
> v4.0.0 and pooled with October's fold 0; the explainability rows were remade
> at v4.0.0 on both fold-0 models; the fold-0 localiser was trained and
> evaluated. The table below is kept as the request it was. The one job left
> after that, the matched ceiling control, came back on 20 November and is now
> step 4g.

| | What | Why it is wanted |
|---|---|---|
| 1 | Site checkpoints for folds 1-4 at the current code, with their companion files, and the pooled results over all five | Fold 0 is in hand twice and both load in the app. The other four August models no longer exist; their predictions do (`cv_predictions.csv`), so the pooled tables stand, but no fold other than 0 can be loaded, explained or re-scored on a new question |
| 2 | The explainability rows at the current code, on fold 0 | The August rows have one Grad-CAM, no adaptive-layer ablations and no runtimes, and their faithfulness table is a single setting (mean baseline, absolute change). 4d and 4e write all of it, with the settings in the rows |
| 3 | A trained site localiser, with its evaluation | The app's path for a scan with no mask. Never trained to completion: one epoch of fold 0 was run, to time it (4f) |

Section 6 packs all three with one command, after checking that the app will
accept every checkpoint. **Read section 6 before you start**, not when you
finish: it is what decides whether the run was worth its cost.

**Every command in this section has been run end to end, in this order, with
each command's own exit code recorded** -- at v3.11.0, on the fourteen scans the
laptop then held, one epoch per fold: 31 commands for starting point B, all exit
0, 27 minutes. Picking up a half-finished folder was rehearsed too, which is what
starting point A below is: a folder written by the v3.4.0 code itself, 33
commands, every exit code the expected one. Each archive
was verified on the receiving side; one was loaded into the app, which analysed
a real scan with its mask and without and explained a site at the configured
settings. So the sequence is known to run and the files are known to fit; what
a laptop cannot tell you is how long each step takes at full size, and where
this page gives a duration it says where the figure came from.

**It was rehearsed again at v3.13.0**, after five of these scripts changed
(`REPORT.md` C8r): fifteen patients, one epoch, from the labels and cache
already on the laptop, so 4a and 4b were not part of it. 31 commands in 22
minutes: the five folds, a resumed fold scored with `--test`, pooling, all of
4d and 4e, one localiser fold with its cache and evaluation, the summary, the
pack, `--verify`, the summary of what was unpacked, and `--from-predictions`.
**29 exit 0 and 2 exit 1, as they should**: `--calibration-only` on folds 2 and
3, where a one-epoch model's validation split has no calibration minimum. The
script says so in one line and writes no `calibration.json`, and the pack
command lists those two files as `MISSING`. A fold trained properly calibrates;
if one of yours does not, that line is the reason, and the app will show that
fold as uncalibrated. The archive -- 65 files, 330 MB, 0 problems -- verified
with every checksum matching.

### Which of two starting points you are at

**A. You are resuming the October machine.** It was paused after fold 0 with
the labels (4a), the cache (4b) and `runs/cv_fold0/` on its disk, all written at
v3.11.0. Do not rebuild either and do not retrain fold 0. Update the code and
look at what is there:

```bash
git fetch --tags && git checkout "$(git tag -l 'v*' --sort=-v:refname | head -1)" && cat VERSION
```

```bash
pip install -r requirements.txt
```

```bash
python scripts/pack_handback.py --check-only
```

The last line lists what is there, whether the app accepts each checkpoint, and
what is missing. Then run what is missing: folds 1 to 4 and the `pool_cv.py`
line of 4c, then 4d, 4e, 4f and section 6.

Three facts make that sound, each checked on the files that came back:

- **The labels are the rebuilt ones.** The fold-0 checkpoint's own scaler is the
  mean and spread of the 4,087 training rows of the rebuilt table (6,781 sites,
  705 positives), to the last digit a float32 holds. The August checkpoints
  were all trained on the table before it, 6,787 sites, six of them with an
  impossible height recorded as 0.0 mm (`REPORT.md` C8p.1).
- **The partition is the August one.** `cv_folds.json` from the October machine
  holds the same five folds as August's, patient for patient.
- **The checkpoint loads and the app runs on it**, with its architecture read
  from the file, its temperature and its fitted gate.

A stopped machine restarts into a new container (see 4b): reinstall the
requirements and re-export `TOOTHFAIRY3_ROOT` before anything else.

**B. A new machine.** Start at 4a and run everything in order. The checkpoints
will not reproduce October's fold 0 to the last digit -- GPU training is not
bit-reproducible -- so every number is then this run's, which is the reason
section 6 asks for all of it and not a subset. As reported from the October
machine (RTX 4090, 30 cores): 4a 4 minutes, 4b 22 minutes; one fold ran to the
60-epoch ceiling in 84 minutes, which its `history.csv` confirms.

**Do not mix the two runs' site models in one pooled result.** August's five
and October's fold 0 were trained on different label tables. A pooled figure is
five folds of one run.

### If the budget runs short, in this order

1. **Folds 1 to 4, then `pool_cv.py`.** The only step that cannot be done
   anywhere else, about 84 minutes a fold. With them the paper's
   cross-validation is one run on one label table, and every fold can be loaded.
2. **Calibration for folds 1-4**, seconds each (4d, `--calibration-only`).
3. **The explainability rows on fold 0** (4d, then 4e). These need fold 0's
   checkpoint and nothing else, so they can also be run where that checkpoint
   already is. Slowly: the August XAI suite took the rented card about three
   hours, and a 4 GB laptop GPU has not been timed on it.
4. **The fold-0 localiser and its evaluation** (4f, with `0` in place of the
   loop), then localisers for folds 1-4. With a fold-0 localiser the app is
   whole: one site model and one localiser that have both never seen fold 0's
   test patients.

**The localiser is last because it is the one model in this run that can be
trained without the rented machine.** It reads a cache that builds from the raw
scans in about ten minutes, and its network fits a 4 GB laptop GPU at about
fourteen hours a fold (4f has the measurement). The site checkpoints and the
rows cannot be made anywhere else.

A partial run is worth sending. Section 6's command states what is missing and
what each absence costs, so nobody has to work it out from a file list.

### What was already settled, and what the rows said when they came

> **Superseded for the explanations.** This section records the August run as
> its rows arrived. Its randomisation and localisation readings were remade at
> v4.0.0 on both fold-0 models and over ten draws of random weights, and they
> changed: see the README's status table. The headline is now the October
> five-fold run, scored against the v4.0.1 labels.

All five folds were trained and pooled in August, the XAI suite was run, and a
CNN baseline was measured on fold 0. That run cost about ₹455. Its rows arrived
on 11 October, and `scripts/summarise_results.py` was run on them as they came.
Every table in the August report reproduces from its rows, with three
exceptions and one addition (`REPORT.md` C8q has the tables):

| | |
|---|---|
| **Feasibility, pooled** | **New.** `pool_cv.py --from-predictions` scores the 6,781 August predictions with the current code and no checkpoint: agreement 0.674 [0.661, 0.686] over all sites, 0.723 [0.684, 0.760] over the 705 that need an implant. Until now this was a range of five per-fold figures |
| **Pointing rate** | **Corrected.** Reported as "0.000 for every method". The run's own first table had attention rollout at 0.0106 (2 of 189) and GradientSHAP at 0.0053 (1 of 189); the second table took the median of a hit-or-miss column and that is the one that was quoted. Chance is 0.0045, and no method is distinguishable from it -- the finding stands, "never" does not. Fixed in v3.12.0 |
| **Randomisation at `cls_token`** | **Mismatched.** The report prints each method's mean beside an interval that is around its median; for attention rollout the mean, -0.258, lies outside that interval [-0.366, -0.274]. Quote the median, -0.333. The ordering is unaffected |
| **The mean-baseline faithfulness run** | **Resolved.** It was `--baseline mean --absolute-change`, a flag on the collaborator's branch (commit `f4dbae9`) that scores `|f(perturbed) - f(full input)|`: this repository's `--score deviation` with the sign reversed. So deletion AUC is better HIGHER and insertion AUC better LOWER. Compared on the same 200 cases, GradientSHAP is separated from every other method on both; Integrated Gradients is second on insertion; the two token-resolution methods are last |

Localisation and the ceiling control reproduce as reported (Grad-CAM 1.92,
attention rollout 1.60, Integrated Gradients 1.45, GradientSHAP 0.69). Compared
on the same cases, Grad-CAM leads attention rollout by 0.23 [0.01, 0.40], which
does not survive allowing for the six comparisons made: still no best
localiser. The ceiling control's script was not in this repository then; it
is now (4g), and its matched run replaces the August ceiling.

**Two of those rows were then found to rest on a fault in the script that made
them** (`REPORT.md` C8r), on 12 October:

| | |
|---|---|
| **GradientSHAP's localisation row** | Made at 24 samples; the config asks for 200 (4d). Re-run here on the August checkpoint and the same 189 cases at 200: **0.649 [0.610, 0.703]** against 0.686 [0.623, 0.773], no hit where there had been one, and every ordering as it was. The rows are `results_localization_shap200.csv`. The finding stands at the right setting; the number to quote is the new one |
| **The geometric baseline** | "Height MAE 6.60 mm against a floor of 7.05" divided by the floor of sites the baseline never measured. On the 252 it did, the floor is 5.72 and the ViT's error 3.31 (4e). Its feasibility sweep had never run |

### 4a. Measure every site — about 30 min, CPU only

```bash
python scripts/build_implant_labels.py --config configs/sites.yaml
```

This writes `artifacts_sites/sites_toothfairy3.csv`. Sanity-check it:

```bash
python -c "from src.data.site_dataset import load_sites; d=load_sites('artifacts_sites/sites_toothfairy3.csv',targets=['needs_implant','feasible'],jaws=['lower'],methods=['teeth']); n=d[d.needs_implant==1]; print(len(d),'sites',d.patient_id.nunique(),'patients'); print(len(n),'need an implant |',int((n.feasible==0).sum()),'not feasible')"
```

**At v3.0.1 that printed:**

```
6787 sites 486 patients
709 need an implant | 413 not feasible
```

**At v3.4.0 the label rules changed deliberately, and it prints:**

```
6781 sites 486 patients
705 need an implant | 409 not feasible
```

**At v4.0.1 the occupancy rule changed deliberately, and it prints:**

```
6781 sites 486 patients
719 need an implant | 416 not feasible
```

A crown, bridge or implant now occupies only a site in its own jaw; before, one
in the upper jaw directly above an empty lower site occupied it. 14 rows change
from no need to need, and nothing else. Both five-fold runs trained on the
v3.4.0 table and are scored against this one.

At v3.4.0, `measure_site` stopped clamping an impossible negative height to
0.0 mm; it returns NaN and the row is dropped as unmeasurable, which removes 6
trainable rows. Recorded at v3.7.3 by rebuilding the table from the masks: it differs from
the v3.0.1 table on ten rows, all of them a height of 0.0 that is now NaN, and
on nothing else.

Unlike the test count, this one is worth stopping over. It depends on the
dataset and on the label rules, not on how much code has been written since,
so a difference means one of those two moved. Check the release notes for the
tag you cloned before you continue — if the label rules changed deliberately
the notes will say so and the new figures are correct; if they did not, the
dataset is not the one this was built against. Either way, do not start paying
for a GPU until you know which.

These numbers moved once already, and the reason is worth knowing before you
trust them. An audit found occupancy was decided by centroid distance computed
as `hypot(dx, dy)` -- with z absent -- over teeth from BOTH jaws, so an upper
molar directly above a lower site claimed it. 414 mandibular sites were marked
occupied by a maxillary tooth while their own tooth was missing from the mask.
Occupancy is now a label lookup and `needs_implant` went 530 -> 709.

### 4b. Build the cache — ~19 min on 30 vCPU, 26.4 GB

```bash
python scripts/build_site_cache.py --config configs/sites.yaml
```

Resumable: re-running skips whatever already exists. Use `--force` only when you
actually intend to rebuild from scratch.

It is not a rented-box step any more. On 11 October a laptop built it from the
raw scans -- 508 volumes in 14 minutes, 24.9 GB -- which is what let both fold-0
checkpoints be scored on fold 0's test patients without a rental.

**Ten of the 532 scans are refused for ambiguous anatomical orientation**,
leaving 522. That is the builder working: a wrong orientation inverts every
measurement while still producing clinically plausible numbers, so it declines
rather than guessing.

### What the rented box actually did, measured on the fold-0 run

- **`/dev/shm` was 64 MB** and could not be remounted inside the container. A
  batch of 64 patches at 96³ float32 is ~226 MB, and DataLoader workers pass
  batches through shared memory, so `--num-workers > 0` dies with
  `unable to allocate shared memory`. PyTorch's `file_system` sharing strategy
  does **not** help; it still routes through `/dev/shm` on Linux. Use
  `--num-workers 0`.
- That costs almost nothing here, because the two slow augmentations -- the
  mirror and the rotation -- are off for the site task (`configs/sites.yaml`);
  what is left is a shift and intensity changes on a patch sliced from a
  memory-mapped array. Measured: GPU bursting
  to 97% then idling, CPU 96.5% idle — the bottleneck is disk. Epoch time fell
  118 s to 83 s as the page cache warmed.
- **A stopped pod restarts into a new container.** `/workspace` persists;
  `/opt/venv` and `/root` do not. A run died on `ModuleNotFoundError: nibabel`
  and `TOOTHFAIRY3_ROOT` was gone from `.bashrc`. After any restart:
  `pip install -r requirements.txt` and re-export the dataset root.
- Confirmed adequate: 24 GB VRAM (peak 18 GB at batch 64), 30 vCPU. RAM
  advertised at 64 GB was delivered as 27 GB and did not bind.

### Verify large transfers by checksum, not by size or file count

Three uploads through a JupyterLab browser arrived **truncated at exact
powers of two** — a 294 MB archive short by exactly 2,097,152 bytes, cache files
landing at exactly 1 MB and exactly 5 MB. The same files over SSH were
byte-identical by MD5. Two further faults were caught only by checksum: one
cache file differed in content while matching in size exactly, which would have
fed corrupted voxels into training with no error; and a hung `tar` kept writing
for about an hour after the transfer script reported success.

```bash
md5sum artifacts_sites/cache/toothfairy3/*.npy > local.md5   # then compare on the box
```

### 4c. Train the five folds — the expensive part

```bash
for k in 0 1 2 3 4; do python scripts/train.py --config configs/sites.yaml --fold $k --folds 5; done
```

Each fold writes `artifacts_sites/runs/cv_fold$k/`. Splits are **by patient**,
never by site — two sites from one jaw must never straddle a split. Resuming
after fold 0: `for k in 1 2 3 4`.

**The 64 MB `/dev/shm` of 4b does not need a flag any more.** Until v3.12.0
this command had none, the config asks for four workers, and on such a box the
run died in its first epoch -- in August and again in October, with the remedy
written three paragraphs above. `train.py` now measures the mount against what
its workers would queue, says so in one line and loads in the training process
when it will not fit. `--num-workers 0` still works and means the same.

Then pool them, so every case is predicted once by a model that never saw it:

```bash
python scripts/pool_cv.py --config configs/sites.yaml --folds 5
```

On a card too small for the training batch, add `--batch-size 8`; it changes
memory and nothing else.

It writes `artifacts_sites/cv_pooled_metrics.json` and `cv_predictions.csv`.
Besides the pooled AUROC, the json holds the pooled millimetre errors with a
patient-clustered interval on each MAE, and **feasibility agreement at the
configured rule** -- over every site, and over the sites that need an implant --
with its interval and the share of all those sites that are called feasible
and measure infeasible. That last table is the project's headline result; before v3.8.0 it
was printed per fold and saved nowhere, so bring this file back.

`--model cnn3d` trains the CNN baseline through the same loop. **It is not on
the run list.** Fold 0 was measured and the CNN is ahead there; architecture
selection is outside this project's scope, since the contribution is the
explainability framework and the backbone is the vehicle it runs on. The flag is
documented because it exists, not because anything is waiting on it.

### 4d. Explainability

Sample sizes come from the `xai:` block in `configs/sites.yaml` — 200 cases, 200
GradientSHAP samples, 256 Integrated Gradients steps, 30 randomisation cases.
**Do not pass `--n-cases` or `--shap-samples` to shrink them**; those are the
sizes that make a claim. GradientSHAP at 24 samples measured a relative standard
error of 0.5689, which is not a result; `run_xai.py` and `run_localization.py`
warn if it drops below 128, and `summarise_results.py` says so beside a
localisation table made under it.

**Until v3.13.0 only two of the five scripts read that block.** `run_xai.py` and
`run_faithfulness.py` did. `run_localization.py` had the number 24 written into
it, and `run_adaptive.py` and `make_figures.py` built the ensemble with no
settings at all, which is GradientSHAP at 24 samples again. So the August
localisation row for GradientSHAP is a 24-sample row -- re-running it at 24 on
the August checkpoint returns it to the last digit -- and so would have been any
ablation or figure. All five now build the ensemble through one function,
`runner.ensemble_options`, and write `shap_samples` and `ig_steps` into their
rows; `summarise_results.py` reads a localisation file without those columns as
made at 24.

Budget from a measured rate: faithfulness ran **47 s per case on CPU** at smoke
scale, so 200 cases is ~2.6 h on CPU and considerably less on the GPU. Every
script now logs `N/M cases done` with a per-case time, so you can extrapolate
after the first case rather than guessing.

**What the held rows are clustered on.** The first fold-0 files wrote **case**
ids into a column named `patient_id`, so a "patient-clustered" bootstrap was a
row bootstrap: 30 randomisation cases from 14 patients, counted as 30
independent draws (`REPORT.md` C8j). `run_faithfulness.py` has written `case_id`
and a real `patient_id` since v3.3.0, and `clustered_ci` refuses a grouping
column that carries case ids. The randomisation rows that came back on
11 October are in the new form. The faithfulness and agreement rows of that run
are still in the old one; `summarise_results.py` takes the patient from the part
before `#` and says that it did. A re-run at the current code writes every file
in the new form.

`--only-randomization` re-runs the cascade alone, about an hour:

```bash
python scripts/run_faithfulness.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --only-randomization
```

The cascade is one draw of random weights, and its endpoint depends on the
draw: over ten seeds every endpoint measured for attention rollout, Grad-CAM and
`gradcam_input` changed sign, on both fold-0 models, and two machines given the
same seed draw different weights for the convolutional stem. Before quoting an
endpoint, repeat the cascade over several seeds, each under its own tag, and
report the spread and the per-case average across them. Integrated Gradients
and GradientSHAP did not depend on the draw: over three seeds on the October
model their endpoints moved by less than 0.02.
`--randomization-seed` sets the draw (the default is the config's seed) and is
written into the rows. Integrated Gradients and GradientSHAP take about 20 s a
map, so restrict a sweep to the fast methods with `--methods`:

```bash
for seed in 1 2 3 4 5 6 7 8 9; do python scripts/run_faithfulness.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --methods attention_rollout gradcam gradcam_input --only-randomization --randomization-seed $seed --tag seed$seed; done
```

Every XAI figure in this project is measured on the ViT, and none is claimed to
generalise to another backbone.

All five use fold 0's checkpoint.

```bash
python scripts/run_xai.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt
```

```bash
python scripts/run_faithfulness.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt
```

```bash
python scripts/run_localization.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt
```

```bash
python scripts/run_adaptive.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt
```

```bash
python scripts/make_figures.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt
```

Add `--deterministic` to any of them if you need bit-reproducible attributions;
it is slower.

**Run them in that order.** `run_adaptive.py` reads `xai_runtime.csv`, which
`run_xai.py` writes; without it the Pareto table is skipped.

**Since v4.0.0 `run_adaptive.py` reports a fourth claim**: whether selecting
the single method ranked first by insertion AUC beats the fusion, judged on
deletion AUC like everything else. It costs nothing extra -- the scores are the
fusion's own -- and it writes `selected_method`, `selected_eval` and
`selection_beats_fused` into `results_ablations.csv`, and a
`mean_faithfulness_select` column into `results_pareto.csv`. A file from an
earlier version has none of them; `--from-csv` on it says claim 4 is missing
rather than failing.

**For the millimetre head, run the adaptive layer a second time at the mean
baseline with `--score deviation`.** The default above (blur baseline, raw
response) prints that its direction is not founded for a millimetre head: a
lower deletion curve of a predicted height does not mean a more faithful map,
and the blur cannot separate the methods (`--score deviation` below, and the
report's Section 8.7.3). The founded run is

```bash
python scripts/run_adaptive.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --baseline mean --score deviation
```

It has no `--tag`, so it writes the same three files as the default run. Give
it its own `artifacts_dir` -- a config that extends `configs/sites.yaml`, with
`sites_toothfairy3.csv`, `cv_folds.json` and `xai_runtime.csv` copied in -- and
a copy of the checkpoint, because it also writes `calibration.json` beside the
checkpoint. Pass `--fold 0` when the copy's path does not say `cv_fold0`.

**Every one of these overwrites its own output**, and `run_faithfulness.py`
writes three files in one run: `results_faithfulness.csv`,
`results_agreement.csv` and `results_randomization.csv`. A second faithfulness
run with other settings would replace all three -- and would repeat the
randomisation cascade, the slowest part, which does not depend on the baseline
or the score. So a second run is given a name and told to skip the cascade:

```bash
python scripts/run_faithfulness.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --baseline mean --score deviation --tag mean_deviation --randomization-cases 0
```

That writes `results_faithfulness_mean_deviation.csv` and
`results_agreement_mean_deviation.csv` and touches nothing the first run wrote.
Do not rename the untagged files afterwards: `--only-randomization` reads
`results_faithfulness.csv` by that name to print the deletion and insertion
summary beside the cascade, and skips that summary if the file is not there. The other four scripts have no `--tag`;
if you run one of them twice, rename its output first. Section 6 packs anything
named `results_<kind>*.csv`.

**Then calibrate the other four folds, which takes minutes.** The app shows a
calibrated probability and routes on a fitted gate only for a checkpoint with a
`calibration.json` beside it, and the full `run_adaptive.py` above writes one
for fold 0 alone. `--calibration-only` fits the temperature and the gate on
that fold's validation split, writes the file beside the checkpoint, and stops
before the hour-long sweep:

```bash
for k in 1 2 3 4; do python scripts/run_adaptive.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold$k/best.pt --calibration-only; done
```

**Score both Grad-CAMs if you are re-running any of these.** `gradcam`, the one
every recorded figure was measured on, takes its channel weights from the CLS
token's gradient alone and is unreliable on the planted-signal task;
`gradcam_input` is the usual construction for a CLS-pooled ViT (`README.md`,
"What `gradcam` measures here"). It is not in the default ensemble, so name it:

```bash
python scripts/run_localization.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --methods attention_rollout gradcam gradcam_input integrated_gradients gradient_shap
```

`run_faithfulness.py` takes the same `--methods`. The two maps are written under
their own names, so neither replaces the other's rows.

### 4e. A CPU-only run that needs no GPU and no checkpoint queue

It can run on a laptop, or on the box while folds train, and costs no GPU time.

**The geometric baseline.** A threshold-and-measure estimator scored through the
same `regression_metrics` and `threshold_sensitivity` as the model:

```bash
python scripts/run_geometric_baseline.py --config configs/sites.yaml --fold 0 --split val
```

That scores fold 0's validation split, which is safe to spend. The figures
below are its test split, scored once after every fold was trained:
`--split test`.

It reads only cached CT intensities, never a segmentation mask -- which matters,
because the ground-truth labels come from the mask, and an estimator that read
the mask too would reproduce them and prove nothing. If it lands near the ViT,
the architecture argument is over; better to know before writing results around
it.

**It declines most sites, so read it on the sites it answers.** On fold 0's test
split it measured 252 of 1,355, and only 27 of the 140 that need an implant
(138 before the v4.0.1 labels).
Those 252 are not a sample of the rest: their own no-information floor is
5.72 mm for height, against 7.05 mm over all 1,355. Until v3.13.0 the script
divided by the second, and "6.60 mm, 0.94 of its floor" is what every document
then said. On its own sites it is 6.60 against 5.72, **1.15 of the floor**, and
the August ViT's error on the same 252 sites is 3.31 mm; for width, 6.68
against 4.28 (1.56) where that ViT has 2.65. Feasibility agreement there is 0.50
[0.43, 0.59] for the baseline and 0.65 [0.58, 0.72] for the ViT. The October
fold-0 ViT, the headline model, has 3.20 mm, 2.72 mm and 0.65 on the same
sites. The script now prints the
floor of the sites it measured, with the other beside it, and
`summarise_results.py` does the same.

Its feasibility sweep is new in v3.13.0 as well. The script read its thresholds
from a config key that has never existed, found none, and skipped the sweep
without a word: the August json holds `"threshold_sensitivity": []`. `n` in
that table is the sites both the mask and the estimator could measure.

**The deletion/insertion diagnosis.** The fold-0 run put all four methods within
0.013 of each other, with deletion roughly equal to insertion, which is what a
flat response looks like. Two suspects, and both are now flags rather than
constants:

```bash
python scripts/run_faithfulness.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --baseline mean --score deviation --tag mean_deviation --randomization-cases 0
```

```bash
python scripts/run_faithfulness.py --config configs/sites.yaml --checkpoint artifacts_sites/runs/cv_fold0/best.pt --baseline mean --tag mean_response --randomization-cases 0
```

`--baseline mean` destroys geometry, where the default blur (sigma 4 voxels =
1.2 mm) removes texture and leaves a crest-to-canal distance perfectly readable.
`--score deviation` integrates distance from the full-input prediction instead
of the raw output, because a millimetre head is not a confidence and has no
reason to fall when evidence is removed. The second line changes the baseline
alone. The August column was neither: it was `--baseline mean --absolute-change`
on the collaborator's branch, which is `--score deviation` with the sign
reversed (the table under "What was already settled" has it). Both settings are
written into every row, and `--tag`
puts each run in files of its own (4d), so the default run from 4d is still
there beside them and the three can never be confused.

With `--randomization-cases 0` both skip the hour-long cascade, which the 4d
run has already done and which does not depend on either setting. What is left
is the deletion and insertion sweep: 200 cases each, on the GPU if it is free.

Report all three. If the spread stays at 0.013 with a mean baseline, the null
result is real and belongs in the paper.

### 4f. The site localiser — for the app's image-only path

The site model is measured on mask-derived positions. A scan with no mask needs
the localiser to find its sites, and the localiser is a model in its own right,
trained on the **same folds**:

```bash
python scripts/build_localiser_cache.py --config configs/localiser.yaml
```

Reads the site cache from 4b, so it takes minutes; 1.3 GB for the whole
cohort at 1.2 mm. Without the site cache it reads the raw scans instead:
measured at 628 s for all 522 on a laptop, none failed.

```bash
python scripts/train_localiser.py --config configs/localiser.yaml --fold 0
```

**Time that one before starting the rest.** What a fold costs on a rented GPU
is not known. What is measured: **one epoch of fold 0 on the whole cohort took
645 s on an RTX 3050 laptop GPU with 4 GB**, memory nearly full -- 293 training
and 96 validation patients, volumes of 128 x 128 x 80, batch 4. That puts the
80-epoch ceiling near fourteen hours on that laptop; a 24 GB card should be
several times faster, and training stops early after 15 epochs without
improvement. After that single epoch the validation median position error was
6.3 mm (p90 12.6 mm, orientation 74.5% correct): it learns, and one epoch is
nowhere near a usable localiser. The script logs one line per epoch with its
seconds; multiply the first few by 80 for your ceiling. `--num-workers` is a
flag here too since v3.12.0, and the script makes the same `/dev/shm` check as
`train.py` (4c), so a small mount costs a warning and not the run.

```bash
for k in 1 2 3 4; do python scripts/train_localiser.py --config configs/localiser.yaml --fold $k; done
```

```bash
for k in 0 1 2 3 4; do python scripts/eval_localiser.py --config configs/localiser.yaml --checkpoint artifacts_sites/localiser_runs/cv_fold$k/best.pt --site-checkpoint artifacts_sites/runs/cv_fold$k/best.pt; done
```

Trained fewer than five? Put the folds you have in place of `0 1 2 3 4`. The
evaluation is minutes per fold and needs the site cache from 4b.

The evaluation pairs each localiser with the site model **of the same fold**, so
both have never seen the test patients. Read three things: the median 3D
position error with its patient-clustered interval; the **coverage** line -- how
many test sites the app would predict at all, the rest being ones the localiser
itself places out of view and the app shows as "no position"; and the end-to-end
table -- the site model's height and width MAE from mask-placed patches against
localiser-placed ones, on the sites the app predicts. That last row is the cost
of running without a segmentation, and it is the number to quote beside any
image-only result, **together with the coverage it was measured at**. The
"every site, at face value" rows include sites the app would decline, and
describe the localiser rather than the app.

Check the orientation line too. The app turns a scan over on the localiser's
word only if this checkpoint was at least 95% correct on orientation on its
validation patients (`app.min_orientation_accuracy`); below that it keeps the
default and says so on every result.

### 4g. The achievable-ceiling control — no dataset, any CUDA GPU

The enrichment in 4d cannot be read on its own: a token spans 2.4 mm and the
canal is under one token across, so a low score may be the method or the
resolution. This control measures the bound. It plants a dark tube of the
canal's cross section in synthetic 96³ patches, trains the site ViT until it
has learned the task, and scores each method exactly as `run_localization.py`
scores the canal: the same ensemble from the config, the height output, the
same `topk`.

```bash
python scripts/run_ceiling_control.py --config configs/sites.yaml 2>&1 | tee ceiling.log
```

**It takes no other option and refuses to run on uncommitted changes.** Every
setting is a constant in the script or comes from the config, so the number
reproduces from one commit.

Training stops when the validation cases pass the gate, checked every 5 epochs
up to 200. Those are 32 cases that are neither trained on nor scored, and the
gate is AUROC ≥ 0.85 for the tube and a height error at most half that of
predicting the median. The 64 scoring cases must then pass the same gate
before any attribution. Read three things in the log:

- **The validation lines.** The loss sits near 1.7, which is what a constant
  prediction scores, for about 30 epochs before the model learns. That is
  normal, and it is why the rule is "until learned" and not a number: a fixed
  30 epochs stopped one run on the plateau.
- **The scoring gate.** If either check fails, there is no CSV, by design.
- **The per-method table.** It ends with the methods' median enrichment, which
  is the ceiling.

Measured at `9f3a2fb` on an RTX PRO 4500: learned after 50 epochs; scoring
AUROC 0.981, height ratio 0.41; about 5 minutes in all. The ceilings are
Integrated Gradients 1.48 and GradientSHAP 2.21, against rollout 0.32 and
Grad-CAM 0.12, which are below chance and bound nothing. Rows are in
`artifacts_sites/ceiling_control.csv`, with `ceiling_control.log`. The earlier,
unmatched August rows are kept as `ceiling_control_august_unmatched.csv`.

### Anything produced before v3.1.0 has to be re-run

Three scripts converted model outputs with a bare `sigmoid` across the whole
output row. That is right for the binary head and wrong for the two millimetre
heads, and it was wrong silently:

| Output | What was wrong before v3.1.0 |
|---|---|
| `cv_pooled_metrics.json`, `cv_predictions.csv` | millimetre predictions squashed into (0, 1) and never un-standardised, so the pooled MAE was roughly the mean of the target rather than the model's error |
| `calibration/calibration.json` | temperature fitted against millimetre targets; `T` came back NaN and `ece_before` above 1 |
| `results_ablations.csv`, `results_pareto.csv` | every calibrated probability and uncertainty NaN, so the confidence gate never escalated a case and the Pareto sweep collapsed to a single point; rows were also paired with the wrong case's prediction |
| `figures/case_manifest.csv` | captions reported a bone height as a confidence |

**Check before you trust an existing file:** `ece_before` must be `<= 1`, and
`temperature` must be finite. If either fails, that run predates the fix.

```bash
python -c "import json;d=json.load(open('artifacts_sites/calibration/calibration.json'));print(d['temperature'], d['ece_before'])"
```

**A `calibration.json` from before v3.8.1 holds a temperature short of its
optimum.** The fit took 200 steps of 1% and stopped 10-20% short in log T,
always on the side of T = 1 -- measured against the exact minimum on logits
miscalibrated by a known factor. Fold 0's recorded 1.2566 was predicted to be about 1.30
by that shortfall, and it is: refitted on 11 October from the August
checkpoint, 1.3008. Which cases the gate escalates does not change -- with one binary
head the ordering of the margins is the same at any temperature. What changes
is the temperature itself, `ece_after`, and every calibrated probability shown.
Re-running `run_adaptive.py` refits it.

`results_faithfulness.csv` is affected differently: the deletion and insertion
curves for a millimetre target were read through a sigmoid, which cannot
reverse one curve but can reorder two methods, since an AUC is an integral. The
localisation results do not depend on any of this.

---

## 5. How to tell whether it worked

`train.py` prints these before epoch 0. **A model that has learned nothing
scores exactly this**, so compare against it and never against zero:

```
needs_implant       BCE floor 0.3381   AUROC floor 0.500   AP floor 0.1060
available_height_mm MAE floor 6.90 mm  RMSE floor 7.95 mm
ridge_width_mm      MAE floor 3.58 mm  RMSE floor 4.40 mm
```

| What you see | What it means |
|---|---|
| MAE at or above its floor | that head learned nothing. Not a bug — a result. Report it |
| Macro AUROC CI **includes 0.500** | indistinguishable from chance. Say so plainly |
| AUROC above 0.5 with a CI that excludes it | a real signal |

The floor **moves with the label set**, and it moved when the audit fixes
changed the labels: it was 1.2026 before, 0.3337 on the table both five-fold
runs trained on (705 positives, before v4.0.1), and the superseded three-label
task's was 1.0652. Quoting any of them against another is a category error. `train.py`
solves for the current one and prints it; use what it prints.

`needs_implant` has 10.6% prevalence (10.4% before v4.0.1), so **accuracy is meaningless on it** —
quote AUROC and AP with confidence intervals. For the millimetre heads quote MAE
in millimetres beside its floor; an MAE with no floor next to it is unreadable.

Every interval must be **bootstrapped over patients, not rows**: one jaw
contributes ~14 sites, so resampling rows measures within-patient repeatability
and reports it as between-patient uncertainty -- and narrows the interval by
roughly the square root of the sites-per-patient ratio while saying nothing
about having done so.

`run_faithfulness.py` and `run_localization.py` now do this for you
(`runner.clustered_ci`) and print the interval beside every method. **Read what
they refuse to say as carefully as what they say**: the randomisation table
names the pairs whose intervals overlap, and localisation declines to name a
best localiser when the top method is not separated from the rest. There are no
pass/fail labels anywhere, because Adebayo et al. define no cutoff -- the
intervals are the claim.

**The reported statistic is the MEDIAN**, which is `clustered_ci`'s default, and
it is not incidental. Recomputing the randomisation table with the sample mean
instead moves every point estimate: in the rows of the 30-31 August run,
attention rollout is -0.333 at the median and -0.258 at the mean, and that mean
lies outside the median's interval. In the first fold-0 file it also decided
whether the two least faithful methods were separated at all -- they overlapped
by 0.0002 under the median and separated by about 0.066 under the mean. In the
30-31 August rows every adjacent pair is separated under either statistic, the
top two by 0.02 on 14 patients, which is a likely ordering and not an
established one. Both files are held; say which one a figure comes from.

Two things follow. Quote the statistic beside the number, because a reader
cannot recover it from the table. And **do not reimplement this bootstrap.** Call
`clustered_ci`. Writing a fresh loop is how one pass over these documents came to
"correct" a table that had been right all along: the loop used a mean, the
published values were medians, and the disagreement looked like evidence the
numbers had never come from the CSV. `scripts/summarise_results.py` makes that
call for every table from the files in `artifacts_sites/` (section 6).

---

## 6. What to send back

One command, on the machine that ran it, when the run list is done:

```bash
python scripts/pack_handback.py
```

It does three things, in this order.

**It loads every checkpoint the way the app will.** Site models go through the
app's own loader and localisers through theirs, both refusing to unpickle
anything but plain data -- which is how the app opens a file picked in a
browser. A checkpoint the app would refuse is reported here as a `PROBLEM`,
while fixing it costs a command and not another rental.

**It lists what the run list should have produced and did not**, as `MISSING`,
each with what its absence costs. A partial run is a legitimate thing to send;
an unexplained gap is not.

**It writes the archive**, cache excluded, with a checksum for every file
inside it:

```
handback/capstone_handback_v<version>.tar.gz
handback/capstone_handback_v<version>.tar.gz.sha256
```

**Send both, by `scp` or `rsync`, never through a browser upload** -- see 4b
for what a browser did to three transfers. A few hundred megabytes: five
checkpoints at about 70 MB each are most of it.

Nothing is packed while a `PROBLEM` stands. Read the line: it names the file
and the reason. `--allow-problems` packs anyway, records each problem in the
archive, and includes the refused checkpoint itself -- for when the choice is a
flawed archive or none, and so that a file the app would not load can still be
examined after the rental has ended. `--check-only` reports and writes nothing,
and is worth running after 4c, before the long steps, as well as at the end.

### What the app reads from each file

The app is given files by a person picking them in a dialog, and it recognises
them **by name**. Send them under the names the scripts wrote; a renamed
companion is not found.

| File, beside `cv_fold<k>/best.pt` | Written by | What the app does with it | Without it |
|---|---|---|---|
| `best.pt` | `train.py` | The weights, the millimetre standardiser (`target_spec`), the output names and the architecture (`model_config`) | Nothing to load |
| `best_val_metrics.json` | `train.py`, with the checkpoint | The decision threshold for `needs_implant`, and the validation MAE that decides when a site is "borderline". The threshold was tuned on the uncalibrated probability; with a `calibration.json` the app shows a calibrated one, so it moves the threshold onto that scale before comparing (0.692 becomes 0.651 for the August fold 0; the Models dialog shows both). The pack command's manifest holds the file's own value | No threshold, and no borderline band |
| `calibration.json` | `run_adaptive.py` | The temperature for the probability shown, and the confidence gate that routes an explanation | Every result says it is uncalibrated and gated by a default |
| `artifacts_sites/cv_folds.json` | `train.py`, first fold | Whether an uploaded scan was in that model's training data | Every result says the patient's role is unknown |
| `localiser_runs/cv_fold<k>/best.pt` | `train_localiser.py` | Finds the sites on a scan with no mask. Carries its own validation error and orientation accuracy | A scan can be analysed only with its mask |

Three things about those files that are easy to get wrong:

- **Do not edit, re-save or convert a checkpoint.** `torch.save` of anything
  but the dictionary the training script wrote -- a whole model object, or a
  dictionary with a NumPy number in it -- loads on the machine that made it and
  is refused by the app. The pack command catches this; it cannot repair it.
  Since v3.13.0 the research scripts refuse such a file too (`--resume`, and
  every `--checkpoint`): until then, a file the plain-data loader rejected was
  handed to the unpickling one, which runs whatever the file contains. For a
  checkpoint you wrote yourself and cannot rewrite, set
  `CAPSTONE_ALLOW_UNSAFE_CHECKPOINTS=1` for that one command -- never for a file
  that came from somewhere else.
- **Send `best.pt`, not `last.pt`.** `best.pt` is the epoch selected on
  validation and the one every companion describes.
- **Pair by fold.** The localiser for fold k and the site model for fold k have
  both never seen fold k's test patients. Any other pairing has.

The app turns a scan over on a localiser's word only if that checkpoint's
orientation accuracy on its validation patients is at least 95%; the pack
command prints the figure for each localiser and says when it is under.

### What the paper needs, beyond the checkpoints

All of it is in the archive when it exists. Listed so a gap can be traced to a
step:

```
artifacts_sites/sites_toothfairy3.csv                    4a   the labels the run trained on
artifacts_sites/cv_folds.json                            4c   the partition
artifacts_sites/runs/cv_fold*/metrics.json, history.csv  4c
artifacts_sites/cv_pooled_metrics.json                   4c   pool_cv.py -- must hold a "feasibility" block
artifacts_sites/cv_predictions.csv                       4c
artifacts_sites/xai_*.csv                                4d   run_xai.py
artifacts_sites/results_faithfulness*.csv                4d   one per run: the default, and each --tag (4d, 4e)
artifacts_sites/results_randomization*.csv               4d
artifacts_sites/results_agreement*.csv                   4d
artifacts_sites/results_localization*.csv                4d
artifacts_sites/results_ablations*.csv, results_pareto*  4d   run_adaptive.py
artifacts_sites/calibration/, figures/                   4d
artifacts_sites/results_geometric_baseline_fold*.json    4e
artifacts_sites/localiser_runs/cv_fold*/eval_test.json   4f   and end_to_end_test.csv beside it
artifacts_sites/ceiling_control.csv, ceiling.log          4g   run_ceiling_control.py, with its log
```

**`patient_id` must hold a patient.** It should read `ToothFairy3F_011`, never
`ToothFairy3F_011#45` -- the site id belongs in `case_id`. Files written before
v3.3.0 have the case id there and no `case_id` column, which turned a
patient-clustered bootstrap into a row bootstrap and cost a published claim
(`REPORT.md` C8j). The pack command reports such a file as a `PROBLEM`. The
summary reads that old format by taking the patient from the part before `#`,
and says it did; the August faithfulness and agreement rows are in it.

**Leave `cache/` and `localiser_cache/` behind.** Gigabytes, and rebuilt from
the dataset by 4b and 4f.

### On the machine that receives it

```bash
python scripts/pack_handback.py --verify path/to/capstone_handback_v<version>.tar.gz
```

Keep the `.sha256` file beside the archive: it is compared first, so an archive
cut short in transfer is reported in one line. Then it unpacks beside the
archive, recomputes every checksum, loads every checkpoint again **with that
machine's own PyTorch** -- the two machines will not have the same build, and
this is the test of whether that matters -- and prints which files to pick in
the app's **Models** dialog for each fold. Running it again replaces the folder
it unpacked the first time.

Then the tables, from the rows that came back:

```bash
python scripts/summarise_results.py --artifacts path/to/capstone_handback_v<version>/artifacts_sites
```

`--verify` prints that line with the path filled in. It needs no checkpoint, no
scan and no GPU and takes seconds. It writes `RESULTS_SUMMARY.md` and
`results_summary.json` into that folder: the pooled cross-validation figures
with the feasibility block, calibration per fold, and every explainability
table with the patient-clustered interval the run scripts print -- from the same
function, at the same statistic, which is the median. A file that did not come
back is listed with the step that writes it. **Quote from that file, not from a
terminal log or a message**: twice a figure copied by hand failed when it was
recomputed from its rows (`REPORT.md` C8j, C8m). It runs equally on the machine
that did the run, with no arguments, and is worth reading there before packing.

Under each per-method table it prints the methods **compared on the same
cases**. Read that one for an ordering: two intervals that overlap do not show
a tie, because most of their width is variation between cases that every method
shares. `separated_all` is the column to quote, and with few patients a thin
margin is not a separation -- the summary says when.

A run whose checkpoints are gone can still be re-scored, as long as its
`cv_predictions.csv` came back:

```bash
python scripts/pool_cv.py --config configs/sites.yaml --folds 5 --from-predictions
```

That is the second half of `pool_cv.py` on the rows the first half wrote. It
checks every row against `cv_folds.json`, opens no checkpoint, and writes the
pooled json with whatever the current code computes -- which is how the August
run got its feasibility block six weeks after it finished.

The app itself is one click: `start.bat` on Windows, `python -m app --open`
anywhere. `README.md`, "The app", has the rest.

---

## 7. Traps that have already cost this project time

- **Do not trust the NIfTI affine.** ToothFairy3's header states one orientation
  and its voxel data disagrees. The code determines up from down using anatomy
  instead. If you "fix" this by trusting the header, every measurement inverts —
  and the numbers will still look clinically plausible.
- **Do not raise `patch_size`.** The conv stem has stride 2, so one token covers
  `2 × patch_size` input voxels. At `patch_size: 8` a token spans 4.8 mm — wider
  than the nerve canal the explanations exist to resolve. `4` gives 2.4 mm. This
  was got wrong once already.
- **Do not set `target_spacing`.** `null` means native 0.3 mm, which is the whole
  reason for running this on rented hardware.
- **Do not quote anything produced under `configs/sites_smoke.yaml`.**
- **Do not send files without packing them.** The August run's results were
  only a report for six weeks, and four of its five checkpoints are gone for
  good, because the files were never moved and nothing said which ones
  mattered. `scripts/pack_handback.py` is one command.
- **Do not `torch.save` a checkpoint yourself.** See section 6.
- **`artifacts/` is a different, superseded task.** Read its `SUPERSEDED.md`. Its
  pooled AUROC of 0.835 answers *"is an implant already present?"*, which is not
  this project's question. Never mix the two directories.

---

## 8. If you get stuck

`REPORT.md` Part C is the detailed log of the current task, including why each
decision was made. It lives alongside the code repository rather than inside
it, as does the record of the final audit.
