"""Score explanations against ToothFairy3's ground-truth masks.

    python scripts/run_localization.py --config configs/sites.yaml         --checkpoint artifacts_sites/runs/cv_fold0/best.pt

Writes <artifacts_dir>/results_localization.csv and a summary table.

WHY THIS EXISTS. Deletion and insertion ask whether the model's own score moves
when the highlighted voxels are removed -- self-consistency, not correctness. A
method can be perfectly self-consistent and point at the wrong anatomy.
ToothFairy3 ships voxel masks, so here the question has a ground-truth answer.
This is the only annotation-grounded number in the project.

ON THE SITE TASK, the question is: the model predicts an available height, which
in the mandible IS crest-to-canal distance -- does the explanation point at the
INFERIOR ALVEOLAR CANAL? The competitor is the surrounding jawbone. A map spread
over bone generally is describing where the mandible is, not why the site fails.
The canal is a dark tube inside bone occupying a median 0.48% of a patch, so an
edge detector cannot find it by accident, which is exactly what makes this a
harder test than the one below.

ON THE SUPERSEDED DETECTION TASK, the question was "does the explanation point
at the implant?", scored against the crown/bridge mask as the competitor --
because 68 of its 74 implant cases also carried a restoration, so the classifier
could have been scoring `implant` by detecting the metal crown on top of it. A
dental implant is titanium: the brightest, sharpest object in a CBCT, which any
edge-responsive method finds trivially. That is how Integrated Gradients scored
86x chance on it while failing the randomisation check outright.

Both paths run through the same code; `cfg.task.sites_csv` selects which.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocess import preprocess_mask  # noqa: E402
from src.data.taskdef import all_target_names, primary_dataset  # noqa: E402
from src.utils.config import artifacts_dir, label_path, load_config, volume_path  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai import ENSEMBLE_METHODS, build_ensemble  # noqa: E402
from src.xai.localization import competing_structure_ratio, localization_scores  # noqa: E402
from src.xai.runner import (
    ci_table,
    ensemble_options,
    has_an_interval,
    load_case_set,
    load_model,
    pointing_rate_reading,
    pointing_rate_table,
    require_prerequisites,
    resolve_fold,
    select_cases,
    training_baselines,
    xai_setting,  # noqa: E402
)
from src.xai.site_masks import describe_coverage, patch_masks  # noqa: E402

log = get_logger("localization")


def class_index_map(cfg, labels: list[str]) -> dict[str, int]:
    raw = getattr(cfg.task, "class_indices", None)
    if raw is None:
        raise SystemExit("task.class_indices missing -- cannot map labels to mask values")
    table = dict(vars(raw)) if hasattr(raw, "__dict__") else dict(raw)
    missing = [n for n in labels if n not in table]
    if missing:
        raise SystemExit(f"task.class_indices has no entry for {missing}")
    return {n: int(table[n]) for n in labels}


def report_against_null(table, null: float) -> None:
    """What a `ci_table` supports about chance and about a best method -- or that it supports neither."""
    if not has_an_interval(table):
        # The two checks below would print nothing for such a row -- which
        # reads as "separated from chance, and a clear best method".
        print("   at least one method has no usable interval -- one patient, or nothing "
              "defined -- so nothing is claimed about chance or about a best method")
        return
    indistinguishable = [m for m in table.index
                         if table.loc[m, "ci_lo"] <= null <= table.loc[m, "ci_hi"]]
    if indistinguishable:
        print(f"   interval includes {null:.4g}, so not distinguishable from "
              f"chance: {indistinguishable}")
    best = table.index[-1]
    tied = [m for m in table.index[:-1]
            if table.loc[m, "ci_hi"] >= table.loc[best, "ci_lo"]]
    if tied:
        print(f"   {best} is NOT separated from {tied} -- no best method here")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--deterministic", action="store_true",
                    help="pin cuDNN to deterministic kernels: ~100x slower for attribution")
    ap.add_argument("--fold", type=int, default=None,
                    help="cross-validation round; inferred from a cv_foldK checkpoint path")
    ap.add_argument("--label", default=None,
                    help="which label's explanation to score "
                         "(site task defaults to 'feasible', otherwise 'implant')")
    ap.add_argument("--target-value", dest="target_value", type=int, default=None,
                    help="score cases where the label equals this "
                         "(site task defaults to 0: sites that are NOT feasible, "
                         "because that is the verdict the nerve explains)")
    ap.add_argument("--n-cases", dest="n_cases", type=int, default=None,
                    help="default comes from xai.localization_cases in the config")
    ap.add_argument("--methods", nargs="*", default=list(ENSEMBLE_METHODS))
    ap.add_argument("--ig-steps", dest="ig_steps", type=int, default=None,
                    help="default comes from xai.ig_steps in the config")
    ap.add_argument("--ig-batch", dest="ig_batch", type=int, default=4)
    ap.add_argument("--shap-samples", dest="shap_samples", type=int, default=None,
                    help="default comes from xai.shap_samples in the config")
    ap.add_argument("--topk", type=float, default=0.001, help="fraction of voxels kept for IoU/Dice")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # EVERY head, binary and millimetre. Sizing from the binary block alone
    # builds a 1-output model against a 3-output checkpoint, and torch refuses
    # to load it -- which is the good outcome. The silent version of this bug is
    # a head that happens to match and reports one target under another's name.
    labels = all_target_names(cfg)
    cfg.model.num_classes = len(labels)
    is_sites = bool(getattr(cfg.task, "sites_csv", None))

    # The site task now regresses millimetres, so the explanation being scored is
    # the one for AVAILABLE HEIGHT -- which in the mandible is crest-to-canal
    # distance. That is a strictly stronger test than the old `feasible`==0 one:
    # a model predicting the distance correctly MUST have found both the crest
    # and the canal, so "did the explanation point at the right anatomy?" has a
    # ground-truth answer rather than a plausible-looking one.
    #
    # CASE SELECTION still uses the measured `feasible` column from the CSV,
    # which the label builder still writes. It is no longer a model output, but
    # it is the right filter: the sites where the canal is genuinely the
    # limiting structure are the ones where the explanation has something to
    # point at. Of the 409 infeasible sites that need an implant, 372 are
    # nerve-limited.
    labels = all_target_names(cfg)
    default_label = ("available_height_mm" if "available_height_mm" in labels
                     else ("feasible" if is_sites else "implant"))
    label = args.label or default_label
    if label not in labels:
        raise SystemExit(f"--label {label!r} is not one of {labels}")
    target = labels.index(label)
    want = args.target_value if args.target_value is not None else (0 if is_sites else 1)

    fold = resolve_fold(args.checkpoint, args.fold)
    require_prerequisites(cfg, args.checkpoint, fold=fold)
    set_seed(cfg.seed, deterministic=args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = primary_dataset(cfg)
    # Only the detection path maps label names onto mask class indices. The
    # site task's labels are verdicts, not structures, and its anatomy comes
    # from src/xai/site_masks.py instead.
    indices = None if is_sites else class_index_map(cfg, labels)
    model, ckpt = load_model(cfg, args.checkpoint, device)
    log.info("checkpoint epoch %s | explaining '%s' against %s",
             ckpt.get("epoch"), label,
             "anatomy (nerve vs jawbone)" if is_sites else "restoration masks")

    baselines, mean_volume = training_baselines(cfg, n=16, device=device, seed=cfg.seed, fold=fold)
    # From the `xai:` block, like every other XAI script. This one passed a
    # literal 24 GradientSHAP samples until v3.13.0 -- see `ensemble_options`.
    options = ensemble_options(cfg, ig_steps=args.ig_steps, shap_samples=args.shap_samples,
                               ig_batch=args.ig_batch)
    shap_samples = options["gradient_shap"]["n_samples"]
    log.info("IG: %d steps | GradientSHAP: %d samples", options["integrated_gradients"]["steps"],
             shap_samples)
    if "gradient_shap" in args.methods and shap_samples < 128:
        log.warning("GradientSHAP at %d samples: the 24-sample setting measured a relative "
                    "standard error of 0.5689 and was not quotable. Raise xai.shap_samples "
                    "before reporting its row from this run.", shap_samples)
    methods = build_ensemble(model, device, names=tuple(args.methods),
                             mean_volume=mean_volume, baselines=baselines, **options)

    cases = load_case_set(cfg, "test", dataset, fold=fold)
    ids, y = cases.ids, cases.y

    # WHICH CASES, and WHICH OUTPUT, are two different questions now.
    #
    # The output being explained is a millimetre head, so filtering cases on
    # `int(row[target]) == 0` would ask for sites with zero millimetres of bone
    # and select nothing. Selection comes from the measured `feasible` column in
    # the CSV -- still written by the label builder, no longer a model output --
    # which is the right filter regardless: it picks the sites where something
    # actually blocks the implant, so the explanation has a structure to point at.
    filter_col = "feasible" if (is_sites and cases.sites is not None
                                and "feasible" in cases.sites.columns) else label
    if filter_col in labels:
        selected = [(pid, row) for pid, row in zip(ids, y) if int(row[labels.index(filter_col)]) == want]
    else:
        by_id = {f"{r.patient_id}#{int(r.tooth)}": r for r in cases.sites.itertuples()}
        selected = [(pid, row) for pid, row in zip(ids, y)
                    if pid in by_id and int(getattr(by_id[pid], filter_col, -1)) == want]
    if not selected:
        raise SystemExit(f"no cases with {filter_col}=={want} in the fold-{fold} test split")
    n_available = len(selected)
    # `selected[:n]` is not a sample. The case list comes out of the CSV in
    # (patient, tooth) order, so the first 200 sites are the first ~15 patients
    # -- one contiguous alphabetical block -- and the patient-clustered
    # intervals below would then be computed over a handful of jaws while
    # looking exactly like every other interval in the report. `select_cases`
    # draws at a fixed seed and prints the patient count; this was the one XAI
    # script that never adopted it.
    #
    # `localization_cases` in the config was also dead: `xai_setting` was
    # imported here and called only for `ig_steps`, so the block existed and
    # nothing read it -- the same failure `xai_setting` was written to end.
    n_cases = xai_setting(cfg, "localization_cases", args.n_cases, n_available)
    sel_ids, sel_y = select_cases([p for p, _ in selected],
                                  np.asarray([r for _, r in selected]),
                                  n_cases, cfg.seed, log)
    selected = list(zip(sel_ids, sel_y))
    log.info("%d cases with %s==%d in fold-%s test, explaining '%s' (scoring %d)",
             n_available, filter_col, want, fold, label, len(selected))

    # WHAT THE EXPLANATION IS SCORED AGAINST.
    #
    # Site task: the primary structure is the inferior alveolar canal and the
    #   competitor is the surrounding jawbone. The canal is a dark, low-contrast
    #   tube inside bone, so an edge detector cannot find it by accident -- which
    #   is precisely what made the old target useless. Spreading over bone
    #   generally describes where the jaw is, not why the site fails.
    #
    # Detection task: the implant mask, with crown and bridge as competitors,
    #   answering whether the model scores `implant` by detecting the
    #   restoration sitting on top of it.
    primary = "nerve" if is_sites else label
    others = ["jawbone"] if is_sites else [n for n in labels if n != label]

    rows = []
    no_structure = mask_failed = 0
    for i, (case_id, _row) in enumerate(selected, 1):
        pid = cases.patient_of(case_id)
        try:
            if is_sites:
                masks = patch_masks(label_path(cfg, dataset, pid), cases.row(case_id),
                                    cases.patch_size)
            else:
                masks = preprocess_mask(
                    volume_path(cfg, dataset, pid), label_path(cfg, dataset, pid), indices,
                    out_shape=tuple(cfg.preprocess.out_shape), margin=cfg.preprocess.fg_margin,
                    fit_mode=cfg.preprocess.fit_mode,
                    target_spacing=cfg.preprocess.target_spacing,
                )
        except Exception as exc:  # noqa: BLE001 - one bad mask must not lose the run
            mask_failed += 1
            log.error("%s: mask failed (%s) -- skipped", case_id, exc)
            continue

        if not masks[primary].any():
            # No canal inside this patch. Anterior mandibular sites genuinely
            # have none, and scoring them against an empty mask would divide by
            # a zero-size target rather than report a miss.
            no_structure += 1
            log.warning("%s: no %s in this patch -- skipped", case_id, primary)
            continue

        volume = cases.load(case_id, device)
        coverage = describe_coverage(masks) if is_sites else {}
        for name, method in methods.items():
            saliency = method.attribute(volume, target)
            scores = localization_scores(saliency, masks[primary], k_fraction=args.topk)
            record = {"case_id": case_id, "patient_id": pid, "method": name,
                      "label": label, "target_value": want,
                      "structure": primary, **scores,
                      # In the row: a GradientSHAP figure made at 24 samples and one
                      # made at 200 are otherwise the same line in two files.
                      "ig_steps": options["integrated_gradients"]["steps"],
                      "shap_samples": shap_samples}
            record.update({f"coverage_{k}": v for k, v in coverage.items()})
            for other in others:
                record[f"vs_{other}"] = competing_structure_ratio(
                    saliency, masks[primary], masks[other]
                )
                record[f"present_{other}"] = bool(masks[other].any())
            rows.append(record)
        log.info("%d/%d %s", i, len(selected), case_id)

    if not rows:
        raise SystemExit("no case produced a usable mask")

    df = pd.DataFrame(rows)
    # The denominator, in the file. It was only ever printed below, so a figure
    # quoted from this CSV could be traced to its rows and not to how many
    # cases those rows were chosen from. The same three numbers on every row.
    df["cases_selected"] = len(selected)
    df["cases_without_structure"] = no_structure
    df["cases_without_mask"] = mask_failed
    art = artifacts_dir(cfg)
    out = art / "results_localization.csv"
    df.to_csv(out, index=False)

    agg = df.groupby("method").agg(
        cases=("case_id", "nunique"),
        pointing_rate=("pointing_hit", "mean"),
        enrichment_median=("enrichment", "median"),
        mass_inside_median=("mass_inside", "median"),
        iou_median=("iou", "median"),
        dice_median=("dice", "median"),
    )
    chance = float(df["mask_fraction"].median())

    print("\n" + "=" * 78)
    print(f"LOCALISATION vs GROUND-TRUTH ANATOMY  --  '{label}'=={want}, "
          f"structure '{primary}', fold {fold}")
    print(f"enrichment 1.0 = chance;  the {primary} mask is {chance:.5%} of the patch")
    print("=" * 78)
    print(agg.round(4).to_string())

    # Medians alone imply an ordering the data may not support. Intervals are
    # clustered by PATIENT: several sites come from one jaw and share its
    # anatomy, so resampling rows would narrow these by roughly the square root
    # of the sites-per-patient ratio. See runner.clustered_ci.
    table = ci_table(df, "enrichment")
    print()
    print("enrichment with a 95% interval clustered by patient (1.0 = chance):")
    print(table.round(4).to_string())
    report_against_null(table, 1.0)

    # The hit RATE, and it is a mean. This block used to put `pointing_hit`
    # through the same median as enrichment: the median of a 0/1 column is 0
    # until half the cases hit, with an interval of [0, 0], so a run in which
    # attention rollout hit twice printed 0.0106 in the table above and
    # "0.0 [0.0, 0.0]" here -- and the second line is the one that was quoted.
    rates, hit_chance = pointing_rate_table(df)
    print()
    print(f"pointing rate with a 95% interval clustered by patient "
          f"(a peak placed at random hits {hit_chance:.4f} of the time):")
    print(rates.round(4).to_string())
    for line in pointing_rate_reading(rates, hit_chance):
        print("   " + line)

    # The denominator belongs beside the result. This metric is UNDEFINED where
    # the structure is not in the patch -- anterior mandibular sites genuinely
    # have no canal above them -- and quoting a mean over the cases where it
    # happened to be defined, without saying how many those were, overstates the
    # coverage of the only annotation-grounded number in the project.
    attempted = len(selected)
    print()
    print(f"scored on {attempted - no_structure - mask_failed}/{attempted} selected cases: "
          f"{no_structure} had no {primary} inside the patch, {mask_failed} had no usable mask.")
    if attempted and no_structure / attempted > 0.25:
        print(f"  NOTE: {no_structure / attempted:.0%} of cases could not be scored. Report that "
              f"fraction with any enrichment figure taken from this table.")

    for other in others:
        col, present = f"vs_{other}", df[f"present_{other}"]
        sub = df[present & np.isfinite(df[col])]
        if sub.empty:
            continue
        print(f"\n{primary} enrichment / {other} enrichment "
              f"(median over {sub['case_id'].nunique()} cases with both present)")
        print("  > 1 means the explanation prefers the " + primary)
        print(sub.groupby("method")[col].median().round(3).to_string())

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
