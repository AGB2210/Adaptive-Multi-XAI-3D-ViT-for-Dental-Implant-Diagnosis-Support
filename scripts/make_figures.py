"""Tri-planar overlay figures and the RESULTS.md scaffold.

    python scripts/make_figures.py --config configs/sites.yaml         --checkpoint artifacts_sites/runs/cv_fold0/best.pt

Generates one figure per selected case showing all four methods plus the fused
map, labelled with predictions, calibrated confidences, and faithfulness scores.

Cases are selected to be the ones a guide or examiner will actually ask about:
highest confidence, lowest confidence, and correct versus incorrect.

`select_cases` can also group on auxiliary label columns (`nerve_proximity`,
`bone_quality`). NEITHER EXISTS IN THE SITE CSV, so those groups never populate
-- checked against `artifacts_sites/sites_toothfairy3.csv`. The code path is
kept because it costs nothing and the columns may arrive, but it is not
something this pipeline currently produces, and the previous version of this
docstring described it as though it did.

The example path above also used to read `artifacts/runs/vit3d_vit3d`, which
`train.run_name` cannot produce: a single-split run is `vit3d`, a fold is
`cv_fold{k}`, and the site task writes under `artifacts_sites`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.taskdef import primary_dataset  # noqa: E402
from src.train.targets import TargetSpec, to_report_units  # noqa: E402
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai import ENSEMBLE_METHODS, build_ensemble  # noqa: E402
from src.xai.adaptive import EVAL_METRIC, WEIGHT_METRIC, fuse  # noqa: E402
from src.xai.base import make_baseline  # noqa: E402
from src.xai.runner import (
    ensemble_options,
    explanation_target,  # noqa: E402
    load_case_set,
    load_model,
    patients_of,
    predict_case_logits,
    require_prerequisites,
    resolve_fold,
    training_baselines,
)
from src.xai.visualize import method_comparison_figure  # noqa: E402

log = get_logger("figures")


def select_cases(ids, y, probs, aux: pd.DataFrame, per_group: int = 2,
                 n_bin: int | None = None) -> dict[str, list[str]]:
    """Pick the cases worth showing, grouped by why they are interesting.

    Grouping is a statement about the BINARY block. Comparing a millimetre
    column against 0.5 asks whether 18.4 mm is "predicted true", and comparing
    it for equality against a truth of 18.4 is false for every case -- which is
    why "correct" came out empty and "incorrect" swept the whole cohort on the
    hybrid task.
    """
    k = probs.shape[1] if n_bin is None else n_bin
    p_bin, y_bin = probs[:, :k], y[:, :k]
    confidence = p_bin.max(axis=1)
    predicted = (p_bin >= 0.5).astype(int)
    correct = (predicted == y_bin).all(axis=1)

    order = np.argsort(-confidence)
    groups: dict[str, list[str]] = {
        "highest_confidence": [ids[i] for i in order[:per_group]],
        "lowest_confidence": [ids[i] for i in order[-per_group:]],
        "correct": [ids[i] for i in np.flatnonzero(correct)[:per_group]],
        "incorrect": [ids[i] for i in np.flatnonzero(~correct)[:per_group]],
    }

    # Auxiliary labels: recorded by the label builder, never trained on.
    if aux is not None and not aux.empty:
        # `ids` are CASE ids on the site task and `aux` is keyed by patient, so
        # `.loc[case_id]` misses -- and where a patient has several rows it
        # returns a Series that `int()` cannot take. Unreachable today only
        # because these two columns do not exist in the site CSV; add either and
        # this raises. Look the patient up, and skip what is genuinely absent.
        indexed = aux.set_index("patient_id")
        for label in ("nerve_proximity", "bone_quality"):
            if label not in indexed.columns:
                continue
            positives = []
            for case_id in ids:
                pid = patients_of([case_id])[0]
                if pid not in indexed.index:
                    continue
                value = indexed.loc[pid, label]
                value = value.iloc[0] if hasattr(value, "iloc") else value
                if np.isfinite(value) and int(value) == 1:
                    positives.append(case_id)
            if positives:
                groups[f"aux_{label}"] = positives[:per_group]
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fold", type=int, default=None,
                    help="cross-validation round; inferred from a cv_foldK checkpoint path")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--deterministic", action="store_true",
                    help="pin cuDNN to deterministic kernels: ~100x slower for "
                         "attribution and still non-deterministic in attention")
    ap.add_argument("--per-group", dest="per_group", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--baseline", default="blur", choices=["blur", "mean", "zero"],
                    help="must match the run_faithfulness settings the figures illustrate")
    ap.add_argument("--score", default="response", choices=["response", "deviation"],
                    help="must match the run_faithfulness settings the figures illustrate")
    ap.add_argument("--methods", nargs="*", default=list(ENSEMBLE_METHODS))
    args = ap.parse_args()

    cfg = load_config(args.config)
    fold = resolve_fold(args.checkpoint, args.fold)
    require_prerequisites(cfg, args.checkpoint, fold=fold)
    set_seed(cfg.seed, deterministic=args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_model(cfg, args.checkpoint, device)
    spec = TargetSpec.from_state(ckpt.get("target_spec"))
    baselines, mean_volume = training_baselines(cfg, n=16, device=device, seed=cfg.seed, fold=fold)
    art = artifacts_dir(cfg)
    figures = art / "figures" / "cases"

    primary = primary_dataset(cfg)
    cases = load_case_set(cfg, "test", primary, fold=fold)
    ids, y, label_names = cases.ids, cases.y, cases.labels
    logits = predict_case_logits(model, cases, device)

    # Beside the checkpoint first: that copy was fitted for these weights. The
    # one under artifacts/ belongs to whichever fold `run_adaptive.py` saw last,
    # and once more than one fold is calibrated that is no longer this one.
    calib_path = Path(args.checkpoint).parent / "calibration.json"
    if not calib_path.exists():
        calib_path = art / "calibration" / "calibration.json"
    temperature = 1.0
    if calib_path.exists():
        temperature = json.loads(calib_path.read_text(encoding="utf-8"))["temperature"]
        log.info("using calibrated temperature T=%.4f", temperature)
    else:
        log.warning("no calibration.json — showing UNcalibrated confidences; run run_adaptive.py first")
    # Calibrated probabilities for the binary block, millimetres for the
    # millimetre block. `apply_temperature` over the whole row sigmoided the
    # millimetre heads, so every figure caption reported a bone height as a
    # confidence.
    probs = to_report_units(logits, spec, temperature)
    n_bin = len(spec.binary) if spec.names else probs.shape[1]

    # Auxiliary columns are optional context for case selection -- computed by the
    # label builder but never trained on. Whatever extra columns the cohort's CSV
    # carries beyond the trained labels are used; a cohort with none still works.
    aux_csv = art / (getattr(cfg.task, "sites_csv", None) or f"labels_{primary}.csv")
    aux = pd.read_csv(aux_csv, dtype={"patient_id": str})
    aux = aux[[c for c in aux.columns
               if c == "patient_id" or (c not in label_names and not c.startswith("ev_"))]]

    groups = select_cases(ids, y, probs, aux, args.per_group, n_bin=n_bin)
    # The settings the measured maps were made at, from the `xai:` block.
    methods = build_ensemble(model, device, names=tuple(args.methods),
                             mean_volume=mean_volume, baselines=baselines,
                             **ensemble_options(cfg))

    index = {p: i for i, p in enumerate(ids)}
    manifest = []

    for group, members in groups.items():
        for pid in members:
            i = index[pid]
            volume = cases.load(pid, device)
            baseline = make_baseline(volume, args.baseline, mean_volume=mean_volume)
            target = explanation_target(cfg, spec, probs[i])

            maps = {n: m.attribute(volume, target) for n, m in methods.items()}
            result = fuse(model, volume, maps, target, weight_metric=WEIGHT_METRIC,
                          eval_metric=EVAL_METRIC, steps=args.steps, baseline=baseline,
                          target_is_probability=target < n_bin, score=args.score)
            maps["fused"] = result["fused_map"]

            scores = dict(result["per_method_eval"])
            scores["fused"] = result["fused_eval"]

            predicted = [label_names[j] for j in range(n_bin) if probs[i, j] >= 0.5]
            truth = [label_names[j] for j in range(n_bin) if y[i, j] == 1]
            # A case on the site task is a tooth position, not a whole patient.
            unit = "site" if cases.is_sites else "patient"
            title = (
                f"{group.replace('_', ' ')} — {unit} {pid} — explaining '{label_names[target]}'\n"
                f"predicted: {', '.join(predicted) or 'none'}  |  true: {', '.join(truth) or 'none'}\n"
                f"{'calibrated p' if target < n_bin else 'predicted'}="
                f"{probs[i, target]:.3f}{'' if target < n_bin else ' mm'}"
                # NOT "(lower is better)". That holds for a probability target,
                # where deleting evidence is supposed to drive the score down.
                # On a millimetre head it is not founded -- deleting voxels moves
                # a length toward whatever the baseline implies. The caption
                # names the metric and the scoring mode and stops there.
                f"   column headers show {EVAL_METRIC} (score={args.score})"
            )

            path = figures / f"{group}_{pid}.png"
            method_comparison_figure(volume, maps, path, title=title, scores=scores)
            manifest.append({
                "group": group, "case_id": pid, "patient_id": cases.patient_of(pid),
                "target_label": label_names[target],
                "target_value": float(probs[i, target]),
                "target_unit": "probability" if target < n_bin else "mm",
                "baseline_kind": args.baseline,
                "score": args.score,
                "predicted": "|".join(predicted), "true": "|".join(truth),
                "fused_eval": result["fused_eval"], "figure": str(path),
            })
            log.info("wrote %s", path)

    pd.DataFrame(manifest).to_csv(art / "figures" / "case_manifest.csv", index=False)
    write_results_scaffold(art, temperature)
    print(f"\nwrote {len(manifest)} case figures to {figures}")


def write_results_scaffold(art: Path, temperature: float) -> None:
    """RESULTS.md skeleton wired to the CSVs the code generated.

    Deliberately not pre-filled with numbers: every claim must trace to a value
    in a CSV this pipeline produced, so the narrative is written after reading
    them, never before.
    """
    path = art / "RESULTS.md"
    if path.exists():
        log.info("%s already exists — leaving it alone", path)
        return

    available = sorted(p.name for p in art.glob("*.csv"))
    path.write_text(f"""# Results

> Every claim below must trace to a number in one of the generated CSVs.
> Negative results are findings and stay in.

## Source data
{chr(10).join(f'- `{name}`' for name in available)}
- `calibration/calibration.json` (temperature T = {temperature:.4f})
- `figures/` — tri-planar overlays, curves, agreement matrices, Pareto curve

## 1. Does it learn? (`cv_pooled_metrics.json`, each fold's `metrics.json`)
Every head against its NO-INFORMATION FLOOR -- AUROC 0.5, and the MAE of
predicting the training median. A metric quoted without its floor is unreadable.
Intervals must be clustered on PATIENTS, never rows: one jaw supplies up to
fourteen sites.

## 2. The clinical result (`threshold_sensitivity` in each `metrics.json`)
Agreement between the recovered verdict and the measured one, ACROSS the
threshold sweep rather than at one value. State the direction of the error --
calling a site feasible when it is not is the unsafe direction beside a nerve.

## 3. XAI methods (`xai_sanity.csv`, `xai_ig_completeness.csv`, `xai_runtime.csv`)
- Synthetic planted-signal enrichment per method. Anything <= 1.0 is chance.
- IG completeness relative error (must be < 5%).
- Measured wall-clock per method -- the adaptive layer's justification.
- Plain attention rollout is class-agnostic; compare against grad_rollout.

## 4. Faithfulness (`results_faithfulness.csv`, `results_randomization.csv`)
- Deletion and insertion AUC per method. STATE THE SETTINGS: the direction that
  is "better" depends on them. For a probability target, deletion lower and
  insertion higher. For a MILLIMETRE head under score="response" neither is
  founded -- deleting voxels moves a length toward whatever the baseline
  implies, which may be larger or smaller. Every row carries `baseline_kind` and
  `score`; quote them beside the numbers.
- Model-randomisation: name any method whose map survives -- it is an edge
  detector, not an explanation. No pass/fail labels: Adebayo et al. define no
  cutoff, so report rho with a patient-clustered interval and let the sign carry
  the claim.
- Bone-mass proxy: intensity-threshold derived, not clinical ground truth, and
  it cannot say WHICH anatomy.

## 5. Localisation against anatomy (`results_localization.csv`)
Enrichment and pointing rate against the inferior alveolar canal, with
patient-clustered intervals. Flag any method whose interval spans chance, and do
not name a best localiser when the top methods overlap.

## 6. Adaptive layer (`results_ablations.csv`, `results_pareto.csv`)
Weighted BY `{WEIGHT_METRIC}`, evaluated ON `{EVAL_METRIC}` -- never the same metric.
- Claim 1: fusion beats every individual method on the held-out metric?
- Claim 2: agreement-weighted beats uniform averaging?
- Claim 3: Pareto curve dominates both fixed policies?
Report each as supported or not supported, with the fraction of cases.

## 7. Limitations
- Labels are derived GEOMETRICALLY from ToothFairy3's voxel masks by a rule set,
  not read from clinical annotation. The thresholds are configuration and are
  listed in the config.
- Site positions for missing teeth are fitted from the remaining teeth, and each
  row records which tier produced it. The weaker tiers are extrapolations.
- Mandible only. The maxilla is excluded on measured grounds, not preference.
- The achievable-ceiling control gives enrichment its denominator. Until it runs,
  a low enrichment cannot be told apart from a method hitting the resolution
  limit -- a token spans 2.4 mm and the canal is under 3 mm across.
""", encoding="utf-8")
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
