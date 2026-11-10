"""Faithfulness metrics that need no annotation.

    python scripts/run_faithfulness.py --config configs/sites.yaml \
        --checkpoint artifacts_sites/runs/cv_fold0/best.pt

Do not pass --n-cases to shrink the run: the sample sizes come from the `xai:`
block and are the sizes that make a claim.

Emits artifacts/results_faithfulness.csv, artifacts/results_agreement.csv,
artifacts/results_randomization.csv and the corresponding figures.

ONE RUN WRITES ALL THREE, and a second run replaces all three. For a second run
with other settings, give it a name and skip the cascade, which does not depend
on the baseline or the score and is the slowest part:

    python scripts/run_faithfulness.py ... --baseline mean --score deviation \
        --tag mean_deviation --randomization-cases 0

writes results_faithfulness_mean_deviation.csv and
results_agreement_mean_deviation.csv, and touches nothing the first run wrote.

Nothing here compares saliency to anatomical ground truth, by design: these
metrics have to work on a cohort without masks. Mask-based localisation scoring
is a separate, additional check. The bone-mass metric is a coarse
intensity-threshold proxy and is labelled as such wherever it appears.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.taskdef import primary_dataset  # noqa: E402
from src.train.targets import TargetSpec, to_report_units  # noqa: E402
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai import ENSEMBLE_METHODS, build_ensemble, build_method  # noqa: E402
from src.xai.base import make_baseline  # noqa: E402
from src.xai.faithfulness import (  # noqa: E402
    agreement_matrix,
    bone_mask,
    bone_mass_fraction,
    deletion_insertion,
    model_randomization_check,
)
from src.xai.runner import (
    ci_table,
    ensemble_options,
    explanation_target,
    load_case_set,
    load_model,
    require_prerequisites,
    resolve_fold,
    select_cases,  # noqa: E402
    training_baselines,
    unordered_pairs,
    xai_setting,
)
from src.xai.visualize import (  # noqa: E402
    agreement_heatmap,
    deletion_insertion_curves,
    randomization_plot,
)

log = get_logger("faithfulness")


def direction_note(target: int, n_bin: int, score: str, label: str) -> str:
    """The one line printed above the deletion/insertion table.

    Pulled out of `main` because it is the only place the table's DIRECTION is
    asserted, and because reading a loop variable to decide it is how this line
    came to raise `UnboundLocalError` under `--only-randomization`: the loop
    that bound `target` is skipped entirely by that flag, so the guard fired on
    a name that was never assigned. A pure function of the four things the
    decision actually depends on cannot repeat that, and can be tested without
    a checkpoint.

    ONLY FOR A PROBABILITY TARGET is the usual reading founded. The metric
    assumes a score that rises with evidence for the class; a millimetre head is
    not that -- deleting voxels moves a length toward whatever the baseline
    implies, which may be larger or smaller. Under score="deviation" the negated
    absolute change restores the assumption and the usual reading applies again.
    """
    usual = "deletion AUC: LOWER is better    insertion AUC: HIGHER is better"
    if target < n_bin:
        return usual
    if score == "deviation":
        return usual + "   (millimetre head, restored by score=deviation)"
    return (f"target {label!r} is a MILLIMETRE head at score={score!r}: "
            f"neither direction is founded here. Compare methods, do not rank "
            f"them against an absolute.")


def tag_suffix(tag: str) -> str:
    """`_<tag>`, or nothing. Refused if it could not be part of a file name."""
    if not tag:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", tag):
        raise SystemExit(f"--tag {tag!r}: letters, digits, '-' and '_' only; it goes into file names")
    return f"_{tag}"


def output_files(art: Path, tag: str = "") -> tuple[Path, Path, Path]:
    """The three files one run writes: deletion/insertion, agreement, randomisation.

    Named in one place, so a tagged run cannot write two of them under its tag
    and the third over an earlier run's. Every name still starts
    `results_<kind>`, which is what `pack_handback.py` collects and
    `summarise_results.py` reads.
    """
    suffix = tag_suffix(tag)
    return tuple(art / f"results_{kind}{suffix}.csv"
                 for kind in ("faithfulness", "agreement", "randomization"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--deterministic", action="store_true",
                    help="pin cuDNN to deterministic kernels: ~100x slower for "
                         "attribution and still non-deterministic in attention")
    ap.add_argument("--fold", type=int, default=None,
                    help="cross-validation round; inferred from a cv_foldK checkpoint path")
    ap.add_argument("--dataset", default=None,
                    help="dataset name from the config; defaults to data.primary")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-cases", dest="n_cases", type=int, default=None,
                    help="default comes from xai.faithfulness_cases in the config")
    ap.add_argument("--steps", type=int, default=100, help="deletion/insertion steps (~1%% each)")
    ap.add_argument("--randomization-cases", dest="rand_cases", type=int, default=None,
                    help="default comes from xai.randomization_cases in the config; "
                         "0 skips the cascade and leaves any existing file alone")
    ap.add_argument("--only-randomization", dest="only_randomization", action="store_true",
                    help="skip the deletion/insertion sweep and redo only the sanity check, "
                         "reusing the existing results_faithfulness.csv")
    ap.add_argument("--randomization-seed", dest="rand_seed", type=int, default=None,
                    help="seed for the weights the randomisation cascade draws; default "
                         "the config's seed. The cascade is one draw of random weights, "
                         "and on the site model the rollout and Grad-CAM endpoints changed sign "
                         "between draws (Integrated Gradients and GradientSHAP moved by under 0.02), "
                         "so run several seeds (each under its own --tag) before quoting "
                         "it. Written into the rows as randomization_seed")
    ap.add_argument("--baseline", default="blur", choices=["blur", "mean", "zero"],
                    help="what a deleted voxel is replaced with. The default blur is "
                         "sigma=4 voxels = 1.2 mm at 0.3 mm, which removes TEXTURE and "
                         "leaves geometry -- and the explained head is a crest-to-canal "
                         "DISTANCE, so a deleted region still carries the measurement. "
                         "Use 'mean' to destroy geometry")
    ap.add_argument("--score", default="response", choices=["response", "deviation"],
                    help="what the curve integrates. 'response' is the model output, "
                         "correct for a probability. 'deviation' is minus the distance "
                         "from the full-input prediction, which is the reading a "
                         "millimetre head needs -- see deletion_insertion")
    ap.add_argument("--methods", nargs="*", default=list(ENSEMBLE_METHODS))
    ap.add_argument("--tag", default="",
                    help="written into the names of this run's three output files and its "
                         "figures: results_faithfulness_<tag>.csv and so on. A second run "
                         "with other settings then replaces nothing the first one wrote")
    args = ap.parse_args()
    suffix = tag_suffix(args.tag)

    cfg = load_config(args.config)
    dataset = args.dataset or primary_dataset(cfg)
    fold = resolve_fold(args.checkpoint, args.fold)
    require_prerequisites(cfg, args.checkpoint,
                          need_external=(dataset != primary_dataset(cfg)), fold=fold)
    set_seed(cfg.seed, deterministic=args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_model(cfg, args.checkpoint, device)
    spec = TargetSpec.from_state(ckpt.get("target_spec"))
    baselines, mean_volume = training_baselines(cfg, n=16, device=device, seed=cfg.seed, fold=fold)
    cases = load_case_set(cfg, args.split, dataset, fold=fold)
    ids, y, label_names = cases.ids, cases.y, cases.labels
    # Where the binary block ends. Deletion/insertion reads a probability on one
    # side of this line and a standardised length on the other. A checkpoint
    # with no target_spec predates the hybrid head and is all-binary.
    n_bin = len(spec.binary) if spec.names else len(label_names)
    n_cases = xai_setting(cfg, "faithfulness_cases", args.n_cases, 20)
    log.info("%s/%s: %d cases available", dataset, args.split, len(ids))
    ids, y = select_cases(ids, y, n_cases, cfg.seed, log)

    # Kept so the randomisation cascade can rebuild each method IDENTICALLY.
    # `build_method(name, m, device)` with no options was rebuilding
    # integrated_gradients at its 256-step default against a config asking for
    # 16, and gradient_shap at 24 samples against 8 -- and, worse, without the
    # training baselines. The cascade then compared an intact attribution built
    # with one baseline against re-initialised attributions built with another,
    # so part of what it measured was the baseline change rather than the weight
    # randomisation. It also made the stage 70x slower than the other methods,
    # which is how it was noticed at all.
    method_opts = ensemble_options(cfg)
    methods = build_ensemble(model, device, names=tuple(args.methods),
                             mean_volume=mean_volume, baselines=baselines,
                             **method_opts)

    def rebuild(m, name):
        opts = dict(method_opts.get(name, {}))
        if name == "integrated_gradients" and mean_volume is not None:
            opts.setdefault("mean_volume", mean_volume)
        if name == "gradient_shap" and baselines is not None:
            opts.setdefault("baselines", baselines)
        return build_method(name, m, device, **opts)
    art = artifacts_dir(cfg)
    figures = art / "figures"
    out_faithfulness, out_agreement, out_randomization = output_files(art, args.tag)

    rows, agreement_rows = [], []
    # Independent of the case loop below, which --only-randomization skips.
    # On the hybrid task and under an explicit task.explain_target this is
    # exact; on a pure-classification task it falls back to column 0, and there
    # every column is binary, so the direction the header reports is the same
    # whichever one is explained.
    header_target = explanation_target(cfg, spec)
    todo = [] if args.only_randomization else ids
    # Progress, because this loop prints nothing for tens of minutes on CPU and
    # a remote operator cannot tell a slow run from a hung one. The RUNBOOK sends
    # someone else to run this on a rented box; silence there costs real money.
    for case_index, pid in enumerate(todo):
        started = time.perf_counter()
        volume = cases.load(pid, device)
        baseline = make_baseline(volume, args.baseline, mean_volume=mean_volume)
        mask = bone_mask(volume)

        with torch.no_grad():
            outputs = to_report_units(model(volume)[0].cpu().numpy(), spec)

        # See runner.explanation_target: on the hybrid task this is
        # available_height_mm, whose evidence is crest-to-canal distance and
        # therefore checkable against an annotated structure.
        target = explanation_target(cfg, spec, outputs)
        maps, results = {}, {}

        for name, method in methods.items():
            saliency = method.attribute(volume, target)
            maps[name] = saliency
            result = deletion_insertion(model, volume, saliency, target,
                                        baseline=baseline, steps=args.steps,
                                        target_is_probability=target < n_bin,
                                        score=args.score)
            results[name] = result
            plausibility = bone_mass_fraction(saliency, mask)

            rows.append({
                "dataset": dataset,
                # `pid` is a case id -- `patient#tooth` on the site task. Writing
                # it into a column named `patient_id` is what defeated the
                # clustered bootstrap: `clustered_ci` resampled distinct values
                # of `patient_id`, found one per row, and produced a row
                # bootstrap while every printed table said "patient-clustered".
                "case_id": pid,
                "patient_id": cases.patient_of(pid),
                "target_label": label_names[target] if target < len(label_names) else target,
                # In the target's own unit -- a probability for the binary
                # block, millimetres for the millimetre block. `int()` on the
                # truth turned 17.4 mm of bone into 17.
                "predicted_value": float(outputs[target]),
                "true_value": (float(y[case_index, target])
                               if target < y.shape[1] else float("nan")),
                "target_unit": "probability" if target < n_bin else "mm",
                # In the row, because a deletion AUC means nothing without them
                # and two runs with different settings are otherwise
                # indistinguishable in the CSV.
                "baseline_kind": args.baseline,
                "score": args.score,
                "method": name,
                "deletion_auc": result["deletion_auc"],
                "insertion_auc": result["insertion_auc"],
                # Coarse intensity-threshold proxy, NOT clinical ground truth.
                "bone_mass_fraction": plausibility["bone_mass_fraction"],
                "bone_mask_volume_fraction": plausibility["mask_volume_fraction"],
                "bone_enrichment": plausibility["enrichment"],
            })

        matrix = agreement_matrix(maps)
        for pair, rho in matrix["spearman"].items():
            a, b = pair.split("|")
            if a == b:
                continue
            agreement_rows.append({
                "dataset": dataset,
                "case_id": pid, "patient_id": cases.patient_of(pid),
                "method_a": a, "method_b": b, "spearman": rho,
                "jaccard_top1pct": matrix["jaccard"]["top1pct"][pair],
                "jaccard_top5pct": matrix["jaccard"]["top5pct"][pair],
            })

        if case_index == 0:
            deletion_insertion_curves(results, figures / f"deletion_insertion_{dataset}_{pid}{suffix}.png",
                                      title=f"{dataset} / {pid} / target={label_names[target]}",
                                      target_is_probability=(target < n_bin))
            agreement_heatmap(matrix, figures / f"agreement_spearman_{dataset}_{pid}{suffix}.png",
                              "spearman", f"Inter-method agreement — {pid}")

        # Every case, not every fifth. At `% 5` a 4-case run printed nothing at
        # all between "cases selected" and the randomisation stage -- tens of
        # minutes of silence that a remote operator cannot distinguish from a
        # hang. The per-case time is also the only estimate available for how
        # long the full run will take.
        log.info("%d/%d cases done (%.1fs)", case_index + 1, len(todo),
                 time.perf_counter() - started)

    faithfulness = pd.DataFrame(rows)
    if args.only_randomization:
        existing = out_faithfulness
        # The deletion rows are read only to print their summary again. A folder
        # with no deletion run -- a second checkpoint, or a seed sweep under its
        # own --tag -- still gets its randomisation rows; the summary is skipped.
        if existing.is_file():
            faithfulness = pd.read_csv(existing)
            log.info("reusing %d deletion/insertion rows from %s", len(faithfulness), existing)
        else:
            log.info("no %s here: the deletion/insertion summary is skipped", existing)
    else:
        faithfulness.to_csv(out_faithfulness, index=False)
        pd.DataFrame(agreement_rows).to_csv(out_agreement, index=False)

    print("\n" + "=" * 86)
    print(f"FAITHFULNESS — {dataset}/{args.split}, n={len(ids)} cases")
    label = (label_names[header_target] if header_target < len(label_names)
             else str(header_target))
    print(direction_note(header_target, n_bin, args.score, label))
    print("=" * 86)
    cols = ["deletion_auc", "insertion_auc", "bone_mass_fraction", "bone_enrichment"]
    if faithfulness.empty:
        print("(no deletion/insertion rows in this run)")
    else:
        # pandas `.mean()` skips NaN, and `bone_mass_fraction` / `bone_enrichment`
        # return NaN when the proxy mask is empty -- so without a count column two
        # methods can be averaged over different subsets of cases and printed side
        # by side as if they were comparable. The randomisation block below already
        # counts its undefined rows and says so; this table did not.
        summary = faithfulness.groupby("method")[cols].agg(["mean", "std", "count"])
        print(summary.round(4).to_string())
        n_cases = faithfulness.groupby("method").size()
        short = {c: summary[(c, "count")][summary[(c, "count")] < n_cases]
                 for c in cols}
        for c, rows in short.items():
            if len(rows):
                print(f"   NOTE: {c} is undefined on some cases -- averaged over "
                      f"{rows.to_dict()} of {n_cases.iloc[0]}. Not comparable across "
                      f"methods with different counts.")
        print("\nbone_* columns are a coarse intensity-threshold proxy, not clinical ground truth:")
        print("they cannot tell WHICH anatomy the saliency landed on.")

    # ---- model randomisation sanity check --------------------------------
    rand_cases = xai_setting(cfg, "randomization_cases", args.rand_cases, 3)
    rand_seed = cfg.seed if args.rand_seed is None else args.rand_seed
    log.info("model-randomisation sanity check on %d cases...", rand_cases)
    randomization = {}
    rand_rows = []
    for case_no, pid in enumerate(ids[:rand_cases], 1):
        volume = cases.load(pid, device)
        with torch.no_grad():
            target = explanation_target(cfg, spec,
                                        to_report_units(model(volume)[0].cpu().numpy(), spec))

        for name in methods:
            # Per method, not per case: the cascade re-initialises the network 12
            # times and re-attributes at every stage, so one case takes minutes
            # and a whole run printed nothing between "sanity check on N cases"
            # and its own results. That silence is indistinguishable from a hang,
            # which is exactly the failure mode the deletion/insertion loop had.
            t0 = time.perf_counter()
            intact = methods[name].attribute(volume, target)
            stages = model_randomization_check(
                model,
                lambda m, _n=name: rebuild(m, _n),
                volume, target, intact, seed=rand_seed,
            )
            randomization.setdefault(name, stages)
            for stage in stages:
                rand_rows.append({"case_id": pid,
                                  "patient_id": cases.patient_of(pid),
                                  "method": name, "randomization_seed": rand_seed,
                                  **stage})
            log.info("  randomisation %d/%d %s (%.0fs)", case_no, rand_cases, name,
                     time.perf_counter() - t0)

    rand_df = pd.DataFrame(rand_rows)
    if rand_rows:
        rand_df.to_csv(out_randomization, index=False)
    else:
        # `--randomization-cases 0` is how a second run with another baseline
        # skips a cascade that does not depend on the baseline. Writing the
        # empty frame replaced the first run's thirty cases with a blank file.
        log.info("no randomisation cases were run: %s is left as it is", out_randomization)
    if randomization:
        randomization_plot(randomization, figures / f"model_randomization{suffix}.png")

    print("\n" + "=" * 86)
    print("MODEL-RANDOMISATION SANITY CHECK (Adebayo et al. 2018)")
    print("A faithful map must DECORRELATE as weights are destroyed.")
    print("=" * 86)
    if not rand_df.empty and "spearman_vs_intact" in rand_df:
        # `.agg(["mean", "last"])` SKIPS NaN, and a constant degraded map yields
        # NaN rather than a number. An earlier version therefore reported the
        # FIRST stage of the cascade under the heading "last" and concluded the
        # opposite of what the data said. Select the final stage explicitly, and
        # count the undefined rows instead of letting pandas drop them.
        last_stage = rand_df["stage"].iloc[-1]
        tail = rand_df[rand_df["stage"] == last_stage]
        # Named by statistic. These two columns are MEANS and the interval
        # table below is around the MEDIAN; printed as "mean" and "at_<stage>"
        # they were copied into one table, a mean beside the median's interval,
        # with attention rollout's point outside its own interval.
        col = f"mean_at_{last_stage}"
        final = pd.DataFrame({
            "mean_over_stages": rand_df.groupby("method")["spearman_vs_intact"].mean(),
            col: tail.groupby("method")["spearman_vs_intact"].mean(),
            "n_undefined": rand_df.groupby("method")["spearman_vs_intact"]
                                  .apply(lambda s: int(s.isna().sum())),
            "n_stages": rand_df.groupby("method")["stage"].nunique(),
        })
        print(final.round(4).to_string())
        print()
        print(f"last stage of the cascade: {last_stage!r}")

        # An ordering without intervals is an ordering the data may not support.
        # Adebayo et al. define no pass/fail cutoff, so no verdict is printed
        # here -- the intervals are the claim. They are clustered by PATIENT
        # because several sites come from one jaw; see runner.clustered_ci.
        if "patient_id" in tail:
            table = ci_table(tail, "spearman_vs_intact")
            print()
            print(f"MEDIAN at {last_stage} with its 95% interval, clustered by patient "
                  "(lower = decorrelates = more faithful). Quote this pair together:")
            print(table.round(4).to_string())
            overlapping = unordered_pairs(table)
            if overlapping is None:
                print()
                print("   at least one method has no usable interval -- one patient, or nothing "
                      "defined -- so no ordering is claimed")
            elif overlapping:
                print()
                print("   intervals OVERLAP, so these pairs are not ordered by the data:")
                for a, b in overlapping:
                    print(f"      {a} / {b}")
            else:
                print("   no intervals overlap: the ordering above is supported")

        undefined = final[final["n_undefined"] > 0]
        if not undefined.empty:
            print()
            print("!! Some stages produced a CONSTANT map, so Spearman is undefined")
            print("   (NaN, not 0). A constant map means the degraded network lost all")
            print("   input dependence -- confirm randomisation RE-INITIALISED the weights")
            print("   rather than nullifying them before reading this as a pass:")
            print(f"   {undefined.index.tolist()}")

        # Two different failures, and calling both "barely changed" misreports
        # one of them. A map still correlated with the intact one is tracking
        # the image rather than the weights. A map that has INVERTED is not
        # unchanged -- but a stable anti-correlation is still structural
        # dependence on the input, not the decorrelation this check looks for.
        stuck = final[final[col] > 0.5].index.tolist()
        flipped = final[final[col] < -0.5].index.tolist()

        if stuck:
            print()
            print(f"!! {stuck} barely change under FULL randomisation")
            print(f"   (rho > 0.5 at {last_stage!r}). That is the edge-detector")
            print("   signature: the same map from a trained and a random network.")
        if flipped:
            print()
            print(f"!! {flipped} INVERT rather than decorrelate")
            print(f"   (rho < -0.5 at {last_stage!r}). Not unchanged, but a stable")
            print("   anti-correlation is still structure carried from the input.")
        if not stuck and not flipped:
            print()
            print(f"all methods decorrelated (|rho| <= 0.5 at {last_stage!r}).")


    written = [] if args.only_randomization else [out_faithfulness, out_agreement]
    if rand_rows:
        written.append(out_randomization)
    print("\nwrote " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
