# Adaptive Multi-XAI 3D ViT for Dental Implant Diagnosis Support

A 3D Vision Transformer written from scratch in PyTorch, and a multi-method
explainability layer that **measures whether its own explanations are truthful**
rather than assuming they are.

The explainability framework is the contribution. The clinical task is the
vehicle it is demonstrated on.

## What the model answers

For each tooth position in the lower jaw:

| | |
|---|---|
| **needs_implant** | nothing occupies this position — no tooth, no crown, no bridge pontic, no existing implant |
| **available_height_mm** | how much bone there is, crest of the ridge down to the inferior alveolar canal |
| **ridge_width_mm** | how wide the ridge is below the crest |

Feasibility — *is there enough bone to place an implant safely, clear of the
nerve* — is **not** one of these. It is a rule applied to the two millimetre
outputs at inference, so a revised clinical threshold is a re-score rather than a
retrain. See "`feasible` is not a label" below.

Labels are derived geometrically from ToothFairy3's own voxel masks. Every row
stores the measured millimetres beside the verdict, so revising a clinical
threshold is a re-score of a CSV, not a reprocess of 28 GB.

## Status

| Stage | State |
|---|---|
| Label builder, arch fitting, site measurement | **Done** — validated against real anatomy |
| Site labels built | **Done** — 6,781 mandibular sites, 486 patients, 719 needing an implant. Corrected in v4.0.1: a crown, bridge or implant in the OTHER jaw directly above or below a site had counted as occupying it, which marked 14 edentulous lower sites as needing nothing; the rebuilt table differs only in those labels |
| Native-resolution cache builder, patch dataset, training wiring | **Done** — the full cache is built: 522 volumes, 26.4 GB, ~19 min on the rented box, and 14 minutes on a laptop with the disk for it |
| Pipeline run end to end on real scans | **Done** — all five XAI stages |
| Test suite | **Green** on Python 3.12, ruff clean — the one version CI gates. Older is refused; newer is not tested |
| XAI stack on the site task | **Done on both fold-0 models, at v4.0.0, rows held** (`artifacts_sites/results_v4.0.0/`). **Localisation** on 189 test sites whose measured verdict is infeasible: no method points at the canal (rollout's peak lands in it in 2 of 189 on August, none on October; chance is 0.45%). The ranking belongs to the model: Grad-CAM leads on August (1.92) and falls below chance on October (0.48), where attention rollout leads (1.40). Rollout alone puts more mass on the nerve than on the jawbone, on both. **Randomisation**, over ten draws of random weights: the endpoints of rollout and both Grad-CAM variants change sign between draws, so one draw cannot order them; averaged, Grad-CAM (input) decorrelates (−0.01), Grad-CAM nearly (0.05-0.08) and rollout keeps the most (0.13-0.24). Integrated Gradients (0.75) and GradientSHAP (0.35) barely move between draws. The August claim that rollout alone decorrelates (−0.33) was one draw and is withdrawn. **Deletion and insertion**, mean baseline, deviation score: GradientSHAP is best on both, on both models. **Ceiling control**, matched to the canal scores (`scripts/run_ceiling_control.py`, run at `9f3a2fb`, rows in `artifacts_sites/ceiling_control.csv`): on a planted tube of the canal's size, Integrated Gradients' ceiling is 1.48 and GradientSHAP's 2.21. On the real canal Integrated Gradients reaches 98% (August) and 79% (October) of its ceiling, neither separated from 100%; GradientSHAP reaches 29% [24, 33] and 28% [24, 32]. Rollout's and Grad-CAM's ceilings are below chance (0.32, 0.12) and bound nothing |
| Training on the site task | **Two five-fold runs, both pooled.** The October run is the headline: AUROC 0.9506 [0.9389, 0.9615] over 6,781 sites from 486 patients, each scored once by the model that never saw it; height MAE 3.41 mm [3.30, 3.52] against a floor of 6.90, width 2.54 mm [2.47, 2.61] against 3.58 (scored against the v4.0.1 labels). Its fold 0 was trained in October, folds 1-4 in November on a rented RTX PRO 4500. The August run, trained with six impossible 0.0 mm heights among 6,787 rows, is the comparison: compared site by site nothing separates the two (AUROC −0.004 [−0.011, +0.002], height −0.04 mm [−0.11, +0.02]) |
| Inference app | **Built, tested, and run on both real fold-0 checkpoints** — FastAPI server and browser page, started by `start.bat`. Each loads with its own companion files, analyses held-out patients with or without a mask (the trained localiser places the sites when there is none) and explains a site (59 s at the configured settings on a 4 GB laptop GPU); the August model's numbers in the app match the rows its pooling wrote to 0.002 mm. **Until v3.13.0 a calibrated model's "needs an implant" call was not the measured one**: the temperature-scaled probability was compared with a threshold tuned on the unscaled one, which showed 6 of the August model's 170 such sites, and 8 of the October model's 146, as "no implant needed". Its fusion replaces deleted voxels with a blurred copy of the patch (it has no training data to average), and says so |
| Hand-back from a GPU run | **Rehearsed end to end, from both starting points, with every exit code recorded.** RUNBOOK 4 and 6 on 14 scans: 31 commands, all exit 0, the archive packed by `pack_handback.py`, verified, its tables recomputed by `summarise_results.py`, and its fold-0 files loaded into the app, which analysed a real scan with and without its mask and explained a site at the configured settings (61 s, 1.9 GB of a 4 GB GPU). Then the same from a folder written by the v3.4.0 code: its five checkpoints load, and predict within 0.004 mm of ones trained by the current code. Those are one-epoch models; the rehearsals prove the files fit, and say nothing about a result. Rehearsed again at v3.13.0 on fifteen patients after five of the scripts changed: 31 commands, 29 exit 0, and two calibration steps that exit 1 by design on a split too small to calibrate |
| Site localiser | **Trained on fold 0 and in the app.** Validation median position error 1.33 mm against a 3 mm bar set before training; on fold 0's 97 test patients 1.25 mm [1.15, 1.34], and localising adds 0.22 mm [0.11, 0.34] to the height error. Weakest where it matters: 2.83 mm on the 140 test sites that need an implant |
| Baselines | A CNN was measured on fold 0 of the August run and is ahead there; architecture selection is outside this project's scope, so it is recorded and not pursued. The geometric estimator declines to answer on 81.4% of fold 0's test sites. On the 252 it measures, height MAE is 6.60 mm against a floor of 5.72 for those sites and 3.20 for the October ViT on the same sites; width is 6.68 mm against 4.28 and 2.72; feasibility agreement 0.50 against 0.65. It is worse than predicting the median on both measurements; its per-site rows are kept since v4.0.1 |
| Result files | **Held as rows**: both runs' pooled predictions (the October run's in `artifacts_sites/results_v4.0.0/rescored_v4.0.1/`, scored against the corrected labels), every explanation run of v4.0.0 on both fold-0 models, the adaptive layer's ablations and runtimes, the localiser's evaluation, the geometric estimator's per-site rows and the matched ceiling control's rows. Not held: the August checkpoints for folds 1-4, and the CNN's rows |
| Clinical thresholds | **From published sources, cited**: 12 mm above the canal (Greenstein & Tarnow 2006), 10 mm below the sinus (Jensen et al. 1998), 6 mm width (Misch 2008). Defaults in the config, not a clinical sign-off for any patient |

**The headline result is a negative one, and it is stated here rather than
buried.** Pooled over all 6,781 sites, the model's feasibility verdict agrees
with the measured one 67.4% of the time, 95% CI [66.2, 68.7] (0.656 to 0.692
per fold). Over the 719 sites that need an implant -- the only ones the
question is asked of -- it is 73.6% [70.0, 77.0]. Mean absolute error on height
is 3.41 mm against a rule whose entire safety margin is 2 mm, so this is
arithmetic rather than an unlucky split. **What is defensible is a screening
aid that flags sites for human review, not a decision tool.**

Which way it fails depends on which sites are counted, and until the rows came
back only the first half of this was known. Over all sites the errors lean
toward calling a site feasible that is not: 21.5% of sites against 11.1% the
other way, a difference of 10.4 points [8.7, 12.2]. That lean comes from the
occupied sites, where no implant is being planned. **Among the sites that need
one it goes the other way**: 10.4% are called feasible and measure infeasible,
16.0% the reverse, a lean of 5.6 points [1.2, 10.1] toward the cautious call.
One site in ten called feasible when it is not is still the figure that rules
out unsupervised use.

Both pipelines now produce a `CaseSet` (`src/xai/runner.py`), so the five XAI
scripts no longer care which task they are on: a case is a whole scan or a
`patient#tooth` pair, and `CaseSet.load` returns the right input either way.

The localisation metric changed with it. It used to ask *"does the explanation
point at the implant?"* — which metal passes trivially, and is how Integrated
Gradients scored 86x chance while failing the randomisation check. It now asks
*"the model says NOT feasible; does the explanation point at the inferior
alveolar canal?"* The canal is a dark tube inside bone, and it is **small**:
over the 189 patches scored in the corrected run its median share of the patch
is **0.469%**. An
edge detector cannot find it by accident — but a token spans 2.4 mm and the
canal is under 3 mm across, which is the resolution caveat §C8i.5 of `REPORT.md`
attaches to every enrichment figure. `scripts/run_ceiling_control.py` measures
that bound: it plants a dark tube of the canal's size in synthetic patches,
trains until the model has learned it, and scores each method exactly as
`run_localization.py` scores the canal (RUNBOOK 4g).

## Quick start

```bash
export TOOTHFAIRY3_ROOT=/path/to/ToothFairy3     # never hard-coded

# 1. sites -> labels  (CPU, ~20 min, reads masks only)
python scripts/build_implant_labels.py --config configs/sites.yaml

# 2. scans -> native-resolution cache  (26.4 GB over 522 scans, ~19 min, rented box)
python scripts/build_site_cache.py --config configs/sites.yaml

# 3. sanity gate before any real run (2 min, CPU)
python scripts/train.py --config configs/synthetic.yaml --synthetic

# 4. train, one fold at a time
python scripts/train.py --config configs/sites.yaml --fold 0 --folds 5
```

Run the synthetic gate first. It plants a bright blob at a known site per label
— a task the model must be able to learn — so a failure there means the code is
broken rather than the problem being hard.

## The app

A browser app that does what the model is for, on one scan at a time.

**On Windows, double-click `start.bat`.** It finds Python, starts the server and
opens the page. The first time, if the packages are missing, it builds a `.venv`
in this folder and installs them -- reusing a PyTorch that is already installed
rather than downloading a second one, and taking the CUDA build when an NVIDIA
driver is present. **Ctrl+C, or closing its window, stops the server and frees
the port**, also in the middle of an explanation.

Anywhere else, or by hand:

```bash
pip install -r requirements-app.txt
python -m app --open                           # http://127.0.0.1:8000
```

If the app is already running on the port, either way opens the page on that
instance instead of failing. If another program holds the port, the next free
one is used and printed -- unless `--port` named it, which is refused rather
than quietly changed. Arguments after `start.bat` are passed through:
`start.bat --port 9000 --device cpu`.

**Where the models come from.** A GPU run ends with `python
scripts/pack_handback.py` (RUNBOOK 6), which loads every checkpoint the way this
app will and packs what it accepts. On the receiving machine,

```bash
python scripts/pack_handback.py --verify path/to/capstone_handback_v<version>.tar.gz
```

checks every file against its checksum, loads each checkpoint with this
machine's PyTorch, and prints which files to pick below for each fold. It also
prints the line that recomputes every table from the rows that came back:

```bash
python scripts/summarise_results.py --artifacts path/to/capstone_handback_v<version>/artifacts_sites
```

which writes `RESULTS_SUMMARY.md` beside them -- the pooled figures, calibration
per fold, and each explainability table with its patient-clustered interval,
from the same function the run scripts print with. No checkpoint or GPU needed.

1. **Models** — pick a site model's `.pt` in the browser, with any of its
   companions: `calibration.json` (temperature and the fitted confidence gate,
   written beside the checkpoint by `run_adaptive.py`), `best_val_metrics.json`
   (decision threshold and validation MAE), `cv_folds.json` (whether a patient
   was in that model's training data). No path is configured anywhere. A file
   is loaded and checked before it is kept, and refused with a reason if its
   architecture, heads or units do not add up. The decision threshold in
   `best_val_metrics.json` was tuned on the uncalibrated probability; when a
   `calibration.json` is there too, the app moves it onto the calibrated scale
   it shows, so the call is the one that was tuned. The dialog lists each
   model with its temperature, that threshold on both scales, and its
   validation error, and marks in amber whatever a model came without.
2. **Scan** — a ToothFairy3-format CBCT (`.nii` / `.nii.gz`), with its mask if
   there is one. With a mask, sites are located and measured by the label
   builder's own `score_one`, and the measured values appear beside each
   prediction. A file that cannot be read, a mask from another scan, a mask
   picked as the scan and a scan picked as its own mask are each refused with
   a sentence that says which. Without a mask, a trained site localiser finds
   the sites (below). It
   also says whether the scan is stored upside down; the app turns a scan over
   only if that head was at least 95% accurate on the localiser's own
   validation patients (`app.min_orientation_accuracy`), and says so either way.
3. **Result** — the fourteen lower sites on an axial projection and a tooth
   chart, each judged *no implant needed / feasible / not feasible / borderline*.
   Borderline means the prediction is within the model's own validation error of
   a threshold. Changing a threshold re-scores every site at once, because
   feasibility is a rule on the predicted millimetres, not a model output. The
   chart works from the keyboard: left and right along the arch, Enter to open
   a tooth.
4. **Explain** — the adaptive layer on one site: the confidence gate routes it
   to attention rollout alone or to all four methods, fused with weights from
   each map's insertion AUC, and the fusion weights, IG completeness error and SHAP standard
   error are shown with the maps. The same per-input scores also name the
   single top-ranked method, and whether it beat the fusion on the held-out
   metric is shown beside it; `app.xai.adaptive_mode` in `configs/app.yaml`
   (`fuse` or `select`) decides which of the two the page opens on. An
   explanation is kept: opening that tooth again shows the latest one, marked
   "Saved earlier", without running anything.

A scan whose analysis failed, or was cut short because the server stopped, keeps
its uploaded files: the page says why it has no result -- the reason is kept
with the scan, so it is still there after a restart -- and offers **Analyse
again**. **Remove scan** deletes a scan and everything computed from it.

**Nothing in the app is a second implementation.** An uploaded scan is prepared
by `src/data/scan.prepare_volume`, the function `build_site_cache.py` writes the
training cache with, and comes out byte-identical to the cached volume; patches
are `patch_centre` / `cut_patch`; outputs go through `to_report_units`;
feasibility is `derived_feasible`; the gate and fusion are `src/xai/adaptive`.
`tests/test_inference.py` pins each of those seams.

**Nothing in the app is sized for a machine.** Jobs run concurrently, every
site of a scan is predicted in one forward pass, and every model added stays
loaded on the device until it is removed. Two things still run one at a time,
and both are correctness rules: jobs on the *same scan* (they write the same
files), and work inside the *same model* (the attribution methods hook its
blocks and switch its attention capture on and off, so two of them in one model
object would read each other's activations). The XAI step counts and batch
sizes in `configs/app.yaml` are the research scripts' own, because those are
the settings the maps were measured at.

The page asks Google Fonts for its two typefaces and falls back to the
system's when there is no network; nothing else leaves the machine, and no scan
or result is ever part of a request to anywhere but the app itself.

Checkpoints written by `train.py` now carry their architecture
(`model_config`). Older ones lack it, and `num_heads` cannot be read off the
weights, so for those the app takes it from a config and checks every other
field against the tensor shapes.

## Why patches, not whole heads

|  | detail | field of view | samples |
|---|---|---|---|
| 128³ @ 1.0 mm | 3.3× blurred | whole head | 522 |
| 256³ @ 0.5 mm | 1.7× blurred | whole head | 522 |
| **96³ @ 0.3 mm** | **native** | one tooth site | **6,781** |

The patch is sharper *and* 19× smaller than the 256³ volume. The structure the
model must respect is the inferior alveolar canal, 2–3 mm across: at 1.0 mm that
is two or three voxels, and no attribution method can point at something it
cannot resolve.

**Mind the conv stem.** It has stride 2, so a token spans `2 × patch_size` input
voxels, not `patch_size`. This was got wrong once — `patch_size: 8` was
documented as 2.4 mm per token and measured at **4.8 mm**, wider than the nerve
itself:

| | tokens | mm per token |
|---|---|---|
| patch 8 | 6³ = 216 | 4.8 mm — too coarse |
| **patch 4** | **12³ = 1,728** | **2.4 mm** ✓ |

Check `model.grid_size` rather than doing the arithmetic; `run_xai.py` prints it
from the checkpoint.

## Mandible only

Measured over all 522 usable scans, of the sites that need an implant:

```
mandible    903 needed,  837 measurable   92.7%
maxilla    2688 needed,   41 measurable    1.5%
```

99% of the unmeasurable maxillary sites have no bone voxels at all — after an
upper tooth is lost the ridge resorbs, the sinus pneumatises, and ToothFairy3's
`UpperJaw` mask does not cover the remnant. Training on them would reproduce an
annotation gap as a clinical verdict.

Nothing important is lost: the inferior alveolar canal is annotated in **every**
scan, and nerve clearance limits 379 of the 416 infeasible sites — which is both
the real clinical danger and a target an edge detector cannot fake, because the
canal is a dark tube inside bone rather than a bright edge.

## Versions

**Always take the latest tag.** No version number is written here as "the
current one", because that line goes stale the moment the next one is cut:

```bash
git clone https://github.com/AGB2210/Adaptive-Multi-XAI-3D-ViT-for-Dental-Implant-Diagnosis-Support.git
cd Adaptive-Multi-XAI-3D-ViT-for-Dental-Implant-Diagnosis-Support
git checkout "$(git tag -l 'v*' --sort=-v:refname | head -1)"
cat VERSION
```

`--sort=-v:refname` orders by version rather than push date, so `head -1` is the
highest tag and not merely the newest. The releases page marks the same one
"Latest".

The rest of this section is about which *older* tags exist and why none of them
may be used or quoted against another. That does not go stale.

**Do not use v1.0.0.** It predates an audit that found two faults in the label
builder, and the release tarball still contains them: occupancy matched teeth
across jaws (414 mandibular sites were held by a maxillary tooth), and ridge
width measured a single cortical plate wherever a tooth was present (a 6.00 mm
ridge measured 1.80 mm). Both change the labels, so nothing measured under
v1.0.0 can be compared with anything measured after it. See `REPORT.md` C8c.

| | v1.0.0 | v2.0.0 | v3.0.0 |
|---|---|---|---|
| `needs_implant` | 530 | 709 | 709 |
| feasibility | classified | classified | **regressed, thresholded at inference** |
| floors | BCE 1.2026 | BCE 0.9145 | BCE 0.3348 + MAE 6.91 / 3.58 mm |

**v3.0.0** replaces the `feasible` classification head with two millimetre heads.
`feasible` is now computed from the predictions and the config, so revising the
12 mm rule is a re-score rather than five folds of retraining -- which matters,
because a 2 mm change to it moves the verdict at about one site in six that
needs an implant. Results are again incomparable
with what came before, and the config schema, `predict`, and `Trainer` all
changed signature.

**v3.4.0 moved the labels once more, by ten rows.** A height that came out
negative used to be written as 0.0 mm; it is now NaN and the site is dropped as
unmeasurable. That takes 6 rows out of the trainable set (6,787 → 6,781) and 4
of its positives (709 → 705), and nothing else in the table changes. Every
count and floor below is for that table, and was recomputed at v3.7.3 by
rebuilding it from the masks.

**v4.0.1 moved 14 of them back.** The occupancy test counted a crown, bridge or
implant in the OTHER jaw, directly above or below a site, as occupying it. A
restoration now occupies only its own jaw, and 14 trainable lower sites with no
tooth of their own become sites that need an implant (705 → 719); nothing else
in the table changes. Both training runs used the earlier table, and every
figure is scored against the corrected one.

Three majors in a day is not inflation. Each marks a point where a number
produced before it stops meaning the same thing as one produced after -- v2.0.0
changed the labels, v3.0.0 changed what the model predicts -- and the floors move
each time, which is the practical test of whether a comparison is legitimate.
**Every number in the paper must carry the tag it was measured under.**

## What the model predicts

| Head | Kind | Question |
|---|---|---|
| `needs_implant` | binary | Is this socket empty? |
| `available_height_mm` | **millimetres** | How much bone is there, crest to canal? |
| `ridge_width_mm` | **millimetres** | How wide is the ridge? |

**`feasible` is not a label.** It is a rule applied to the two measurements, and
it is applied at *inference*, from configuration:

```
feasible = available_height_mm >= 12.0 and ridge_width_mm >= 6.0
```

That matters because the threshold is the largest single lever in the project.
Over the 719 mandibular sites that need an implant, with the width rule held at
6 mm:

```
height rule 10 mm -> 294 infeasible (40.9%)
height rule 12 mm -> 416 infeasible (57.9%)
height rule 14 mm -> 525 infeasible (73.0%)
```

A 2 mm revision changes the verdict at about one site in six of those 719 (122
down, 109 up). As a classifier that revision costs
five folds of retraining; predicting millimetres it costs a re-score, and
`train.py` prints the whole sweep as a result rather than a risk. This is the
project's own rule -- *thresholds are configuration, never code* -- applied to
the model and not only to the label builder.

It is also the more useful output: "14.3 mm of bone here" tells a clinician which
fixture will fit, and stops the pipeline silently assuming a 10 mm one.

`needs_implant` stays binary because it is occupancy, with no millimetre quantity
underneath. Expect it to be easy -- "is there a tooth in this patch" is a simple
visual task -- so a high AUROC there is a sanity check, not a finding.

## The three numbers to quote a result against

```
needs_implant     BCE floor 0.3381   AUROC floor 0.500   AP floor 0.1060
available_height  MAE floor 6.90 mm  RMSE floor 7.95 mm
ridge_width       MAE floor 3.58 mm  RMSE floor 4.40 mm
```

These are for the v4.0.1 table (719 positives); both training runs printed
0.3337 and 0.1040, for the 705 of the table they trained on. The millimetre
floors did not move, because no measurement changed.

`train.py` prints the floor before the first epoch. **It moves with the label
set** — the superseded three-label task's floor was 1.0652, and quoting it here
would be a category error.

## Running this on another machine

**`RUNBOOK.md` is the instruction manual** — setup, the pre-flight gates, the
full command sequence, what the numbers must be at each step, and what to send
back. It is written for someone who has never seen this project. Start there.

## Before renting a GPU, run the smoke config

```bash
python scripts/build_site_cache.py --config configs/sites_smoke.yaml --limit 14
python scripts/train.py            --config configs/sites_smoke.yaml --synthetic
python scripts/train.py            --config configs/sites_smoke.yaml --num-workers 0
python scripts/run_xai.py          --config configs/sites_smoke.yaml --checkpoint artifacts_sites/runs/vit3d/best.pt
```

It shrinks the task until it runs on a 4 GB laptop. **Thirteen** integration
faults were found this way, none of which a unit test caught, because they all
lived in the seams between components — including one that would have silently
reduced a five-fold cross-validation to a single checkpoint. **Nothing measured under it is a result** — a
one-epoch model predicts near-constant, so its curves are flat. Read the exit
codes, not the tables.

## From scratch, deliberately

`src/models/vit3d.py` imports only `torch`, `torch.nn`, `torch.nn.functional`.
No `timm`, no MONAI, no `torchvision`, no pretrained weights. Every attribution
method is implemented here too — no `shap`, no `captum`. This is a project
requirement, not a gap to be filled.

## Layout

```
src/data/      preprocessing, caches, augmentation, splits
               implant_sites  bone height / ridge width / nerve clearance, in mm
               dental_arch    where a tooth site is when the tooth is gone
               site_dataset   one sample per site, patches at native resolution
               scan           scan -> model-frame volume (cache build AND app)
               site_scoring   every site of one scan, from its mask
src/models/    vit3d (from scratch), cnn3d baseline (one fold, not pursued),
               geometric (threshold-and-measure baseline, CPU only),
               localiser (finds the lower sites on a scan with no mask)
src/train/     training loop, metrics with bootstrap CIs, localiser metrics
src/xai/       rollout, IG, GradientSHAP, Grad-CAM, LIME (ablation only),
               faithfulness, localisation, calibration, adaptive fusion
src/inference/ the app's path: checkpoint loading, scan preparation, sites,
               prediction and verdicts, explanation; and the two ends of a
               hand-back: handback (check and pack), results_summary (tables)
app/           FastAPI server and the browser page (python -m app)
start.bat      one click on Windows: environment, server, browser
scripts/       build_implant_labels, build_site_cache, train, evaluate,
               run_xai, run_faithfulness, run_localization, run_adaptive,
               run_geometric_baseline, pool_cv, make_figures,
               compare_gradcam_tokens (needs no dataset),
               pack_handback (check a run against the app, pack it, verify it),
               summarise_results (every table, recomputed from a run's files),
               build_localiser_cache, train_localiser, eval_localiser,
               run_ceiling_control (the achievable ceiling; needs no dataset)
```

### The superseded detection pipeline

`scripts/build_labels.py`, `scripts/build_cache.py`, `src/data/dataset.py` and
`configs/default.yaml`'s `task.labels` implement the earlier task — *is an
implant, crown or bridge already present?* It is kept because it still runs and
the XAI scripts still support it through the same `CaseSet`. It is not the
project's question, and **nothing published here is measured on it any more** --
the randomisation values that were are gone, for the reason given under "the
finding that survives the pivot". `configs/preprocess_256.yaml` belongs to the
same path: a whole-head alternative, deliberately set aside.

## Datasets are configuration, never code

```yaml
data:
  datasets:
    toothfairy3:
      root: ToothFairy3
      volume: "imagesTr/{pid}_0000.nii.gz"
      labels: "labelsTr/{pid}.nii.gz"
  primary: toothfairy3
```

Roots are overridden per machine by `<NAME>_ROOT` env vars (`TOOTHFAIRY3_ROOT`),
which always win over the file. No path in this repo points at anyone's disk.

## Clinical thresholds live in the config

`configs/default.yaml` → `sites:`. The builder refuses to run if any is missing,
rather than inheriting a default nobody has reviewed.

```yaml
sites:
  min_height_mandible_mm: 12.0   # 10 mm implant + 2 mm nerve safety zone
  min_height_maxilla_mm:  10.0   # class A, 1996 Sinus Consensus Conference
  min_width_mm:            6.0   # 3.75-4 mm implant + >=1 mm each plate
```

Sources are cited in the config comments, and in the report and paper. **They
are published defaults, not a clinical sign-off for any patient**, and a
clinician who prefers another value changes the config and re-scores.

## Things that look like improvements and are not

- **Do not import a pretrained backbone.** From-scratch is the spec.
- **Do not trust the NIfTI affine for orientation.** ToothFairy3 reports LPS and
  the voxel data says the opposite. `superior_sign` reads it off the anatomy,
  using only cues validated at 100% agreement over 40 scans.
- **Do not add "lower teeth sit above the nerve" as an orientation cue.** It was
  measured at 82%, and jawbone-over-canal at 46%. The canal climbs toward the
  mandibular foramen.
- **Do not split sites at random.** 28 sites from one scan share anatomy, field
  of view and annotator. Split by patient.
- **Do not treat an unmeasurable site as infeasible.** That trains the model to
  reproduce our measurement failures as clinical findings.
- **Do not snap a site to the nearest spot with more bone.** It raises the
  feasible count and is tuning for a nicer number.
- **Do not delete the `store_attention` path** in `Attention` — the fused kernel
  never materialises the attention matrix, and Attention Rollout needs it.
- **Do not set `WEIGHT_METRIC == EVAL_METRIC`.** Fitting the fusion on the metric
  you then report is circular; `fuse()` raises to stop it.
- **Do not lower Integrated Gradients below 256 steps.** If memory is tight, cut
  the batch size — that costs time, not correctness.
- **Do not use a zero baseline for IG** on z-scored volumes: zero is a real
  tissue value, not absence.
- **Do not print test metrics** outside an explicit `--test` run.
- **Do not compare a loss to a floor computed for a different label set.**

## The finding that survives the pivot

A model-randomisation check (Adebayo et al. 2018) destroys the network stage by
stage and measures how much each explanation changes. A faithful map must
decorrelate; **Integrated Gradients changes least, and is therefore the least
faithful method here.** It produces nearly the same map from a trained network
and a randomised one, which is a property of the method rather than of the task.

**No table of values is published here on purpose.** An earlier version of this
section carried per-method numbers measured on the Part B *detection* model,
before a fault in the cascade's rebuild path was fixed. They described a
different network on a different task, and their ordering was not merely stale
but reversed. The current values belong to the site model and are reported with
their patient-clustered intervals in `RESULTS_SUMMARY.md`, which
`scripts/summarise_results.py` writes from the rows, and in `REPORT.md` §C8q,
which is kept beside this repository and not in it (RUNBOOK 8) and carries the
caveats they must be read with.

## What `gradcam` measures here

This model classifies from the CLS token alone, and the project's Grad-CAM hooks
the tokens *leaving* the last block. There the gradient is exactly zero on every
patch token, so the map's channel weights are the CLS token's gradient and
nothing a patch contributed: it is `ReLU(patch activation . CLS gradient)`, over
activations the prediction does not depend on. **Every `gradcam` figure recorded
by this project is that map**, and a paper should describe it that way and not
as Grad-CAM in Selvaraju et al.'s sense.

On the planted-signal task, where the right answer is known, it is unreliable:
over two runs of eight trained models its median enrichment is at or under
chance (1.05) in ten of the sixteen and ranges from 0.20 to 3.66, with the
worst deletion AUC of the four methods in fifteen. The two runs differ that
much with no change to the code, because GPU training is not bit-reproducible.
The usual construction for a CLS-pooled ViT -- the tokens *entering* the last
block -- is registered as a separate method, `gradcam_input`. It is above chance
in fourteen of the sixteen and is still the weaker of the two token-resolution
methods: it beats attention rollout in four of them and returns an empty map in
up to a third of cases.

`gradcam` stays in the ensemble unchanged, because replacing it changes what
every recorded figure means. `python scripts/compare_gradcam_tokens.py`
reproduces the comparison in minutes with no dataset; `src/xai/gradcam.py` has
the mechanism and the table. Scoring both on real scans is one flag on the XAI
scripts (RUNBOOK 4d) and needs the checkpoints.

## Known limitation

Site positions are fitted to the ground-truth masks. That is legitimate for
training and for measuring this model, and on its own it is **not a deployable
pipeline** — a new patient arrives with an image and no segmentation.

`src/models/localiser.py` is the site-detection step that was missing: a 3D
U-Net predicting the fourteen lower sites, their in-view status and the scan's
orientation from the image alone, trained on the same folds as the site model
(RUNBOOK 4f). **It is trained on fold 0 only.** `eval_localiser.py` measured it
on fold 0's 97 test patients: median position error 1.25 mm [1.15, 1.34], and
placing the site model's patches by the localiser instead of the mask adds 0.22
mm [0.11, 0.34] to its height error -- but 2.83 mm of position error on the 140
sites that need an implant, the ones that matter. The image-only path in the app
is therefore measured on one fold, and the mask path remains the one to quote.

## CI

Seven gates on every push, cheapest first, on Python 3.12:

```
version is the single source of truth   VERSION and pyproject must agree
every module imports                    catches a script the tests never reach
ruff                                    rules pinned in pyproject, linter pinned in CI
pytest
every config resolves                   out_dir must sit under artifacts_dir
training runs end to end on synthetic    config -> loaders -> loss -> metrics -> checkpoint
predictions come back in millimetres     on the checkpoint the gate above wrote, not a mock
```

The last three are the expensive ones and the reason they exist: each catches a
fault that lived in a seam, produced a plausible number, and failed no unit
test. The millimetres gate asserts on a trained checkpoint that the binary head
reads 0.5 at logit zero and each millimetre head returns its training mean --
which is what a sigmoided millimetre head cannot do.

### Browser tests, outside the gate

`tests/test_browser.py` drives the real page in Edge or Chrome through
Playwright: adding a model in the dialog, uploading a scan, the tooth chart,
the viewer, a threshold change, an explanation in both adaptive modes, and the
refusals a person meets when they pick the wrong file. Each test also fails on
a script error in the page or a request the server refused unexpectedly. They
need a browser, so CI does not run them and `pytest` skips the module where
Playwright is not installed. Run them from a venv of their own, which sees the
installed packages and adds Playwright alone:

```bash
python -m venv --system-site-packages .venv-e2e
.venv-e2e/Scripts/python -m pip install -r requirements-e2e.txt
.venv-e2e/Scripts/python -m pytest tests/test_browser.py
```

The installed Edge or Chrome is used, so `playwright install` is not needed.

## Trained models and result rows

The trained models and the per-case result rows behind the paper are attached
to the release
[models-v1](https://github.com/AGB2210/Adaptive-Multi-XAI-3D-ViT-for-Dental-Implant-Diagnosis-Support/releases/tag/models-v1):
- the five October folds, the August run's fold 0 and the site localiser, each
  with its calibration, validation metrics and patient split;
- the result rows, from which `scripts/summarise_results.py` recomputes every
  table without a GPU.

Their checksums are in `SHA256SUMS.txt` on the release. They were trained on
ToothFairy3, which is licensed CC BY-SA 4.0, and are released under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Licence and citation

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE):
research, teaching and personal use are permitted, commercial use is not. If
you use it, please cite the paper listed in [CITATION.cff](CITATION.cff)
(GitHub shows it under "Cite this repository").
