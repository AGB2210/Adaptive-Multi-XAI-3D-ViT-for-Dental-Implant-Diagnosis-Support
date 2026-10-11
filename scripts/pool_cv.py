"""Pool the test folds of a finished cross-validation into one result.

    python scripts/pool_cv.py --config configs/default.yaml --folds 5

Each CV round trains on three folds, selects on a fourth, and scores the fifth.
Averaging the five resulting AUROCs is *not* the same as scoring every case
together: the mean of five per-fold estimates has no straightforward confidence
interval, and it silently weights a fold with 14 implant positives the same as
one with 15. (Folds hold PATIENTS -- ~97 each -- while the rows scored are
SITES, ~1,339 each. The two counts are not interchangeable and the interval
must be clustered on the first, not the second.)

So this script rebuilds the per-case predictions instead. For each round it
reloads that round's best checkpoint, runs it over its own held-out test fold --
the only cases that model never saw -- and concatenates. Every case is then
predicted exactly once, by a model blind to it, and the pooled numbers are
ordinary metrics over the whole cohort with an ordinary bootstrap CI.

Predictions are written to artifacts/cv_predictions.csv so the XAI phase and any
later analysis can reuse them without touching a GPU.

    python scripts/pool_cv.py --config configs/sites.yaml --folds 5 --from-predictions

does the second half alone: it reads that file back, checks it against
`cv_folds.json`, and writes the pooled json with the current code. No
checkpoint, cache or GPU. It is how a figure added to this script after a run --
the millimetre intervals, feasibility agreement -- is obtained for a run whose
checkpoints no longer exist. See `read_predictions`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import check_folds_disjoint, load_folds  # noqa: E402
from src.data.taskdef import (  # noqa: E402
    all_target_names,
    label_names_for,
    primary_dataset,
    regression_names_for,
)
from src.models import build_model  # noqa: E402
from src.train.loop import load_checkpoint_file  # noqa: E402
from src.train.metrics import bootstrap_ci, evaluate, format_metrics  # noqa: E402
from src.train.targets import (  # noqa: E402
    TargetSpec,
    feasibility_report,
    format_regression,
    regression_metrics,
    threshold_sensitivity,
    to_report_units,
)
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai.runner import (  # noqa: E402
    SITE_SEP,
    load_case_set,
    model_img_size,
    patients_of,
    predict_case_logits,
)

log = get_logger("pool_cv")


def f1_from_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2 * tp / denom


def read_predictions(path: Path, folds: list, labels: list[str], n_bin: int, previous: Path):
    """The pooled predictions of a finished run, read back from `cv_predictions.csv`.

    WHY THIS EXISTS. The five August checkpoints were trained on a rented
    machine and four of them were never copied off it. Their predictions were:
    6,781 rows, each written by the model that never saw that patient. Every
    pooled figure is a function of those rows and of nothing else -- this
    script's own second half reads no checkpoint -- so a figure added to the
    script after the run, like feasibility agreement, does not need the run
    repeated. It needs the rows.

    WHAT IS CHECKED, because a file is being trusted in place of a model:

      * every label the config names has its truth and its prediction column;
      * no case appears twice;
      * every patient sits in the fold `cv_folds.json` puts them in. A row
        whose fold disagrees was not predicted by a model blind to it, or
        belongs to another partition, and either way it is not pooled.

    WHAT CANNOT COME BACK. The file holds each fold's thresholded decision
    (`pred_`), not the threshold. The thresholds are carried over from the
    pooled json this run wrote at the time, `previous`, when it is there and
    describes the same number of cases; otherwise they are recorded as unknown.
    Truths and predictions were written at six decimals, which moves a rank
    here and there: on the August rows AUROC came back within 7e-7 of the
    original and AP within 6e-5, and F1, the millimetre errors and every
    interval to the digit.

    Returns what the checkpoint loop produces, plus a `source` record for the
    output file.
    """
    if not path.is_file():
        raise SystemExit(f"{path} not found -- --from-predictions re-scores a file an earlier run wrote")
    frame = pd.read_csv(path)
    binary, millimetre = labels[:n_bin], labels[n_bin:]
    wanted = (["case_id", "patient_id", "fold"] + [f"true_{n}" for n in labels]
              + [f"prob_{n}" for n in binary] + [f"mm_{n}" for n in millimetre]
              + [f"pred_{n}" for n in binary])
    absent = [c for c in wanted if c not in frame.columns]
    if absent:
        raise SystemExit(f"{path} has no column {absent}: it was not written by this script for "
                         f"the labels the config names ({labels})")
    if frame.empty:
        raise SystemExit(f"{path} holds no rows")
    repeated = frame["case_id"][frame["case_id"].duplicated()].tolist()
    if repeated:
        raise SystemExit(f"{path}: {len(repeated)} case(s) appear more than once, e.g. {repeated[:3]}")

    fold_of = {str(p): k for k, fold in enumerate(folds) for p in fold}
    patients = frame["patient_id"].astype(str)
    if (patients != pd.Series(patients_of(frame["case_id"]), index=frame.index)).any():
        raise SystemExit(f"{path}: patient_id does not match the patient in case_id on some rows")
    expected = patients.map(fold_of)
    wrong = frame[expected.isna() | (expected != frame["fold"])]
    if len(wrong):
        raise SystemExit(
            f"{path}: {len(wrong)} row(s) are not in the fold cv_folds.json gives their patient, "
            f"e.g. {wrong['case_id'].head(3).tolist()}. These predictions belong to another "
            f"partition; pooling them would not be 'each case scored by a model that never saw it'.")

    y_true = frame[[f"true_{n}" for n in labels]].to_numpy(dtype=np.float64)
    y_prob = frame[[f"prob_{n}" for n in binary] + [f"mm_{n}" for n in millimetre]].to_numpy(dtype=np.float64)
    y_pred = frame[[f"pred_{n}" for n in binary]].to_numpy(dtype=int)

    per_fold = []
    for k in sorted(frame["fold"].unique()):
        rows = (frame["fold"] == k).to_numpy()
        per_fold.append({"fold": int(k), "n": int(rows.sum()),
                         "macro_auroc": evaluate(y_true[rows, :n_bin], y_prob[rows, :n_bin], binary)["macro_auroc"]})
    if len(per_fold) != len(folds):
        raise SystemExit(f"{path} holds {len(per_fold)} folds; cv_folds.json holds {len(folds)}")

    thresholds = None
    if previous.is_file():
        try:
            old = json.loads(previous.read_text(encoding="utf-8"))
            if old.get("n_cases") == len(frame):
                by_fold = [old["pooled"]["per_label"][n]["thresholds_by_fold"] for n in binary]
                thresholds = {int(k): np.array([float(t[str(k)]) for t in by_fold])
                              for k in range(len(folds))}
        except (ValueError, KeyError, TypeError):
            thresholds = None
    source = {
        "from_predictions": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "thresholds": (f"carried over from the earlier {previous.name}" if thresholds is not None
                       else "not in the predictions file, and no earlier pooled json to take them from"),
        "note": "re-scored from the rows; no checkpoint was opened",
    }
    return frame["case_id"].astype(str).tolist(), y_true, y_prob, y_pred, per_fold, thresholds, source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--runs", default=None,
                    help="directory holding cv_fold0..N (default: <train.out_dir>)")
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=None,
                    help="patches per forward pass (default: train.batch_size, which is sized "
                         "for the training card; lower it to pool on a smaller one)")
    ap.add_argument("--out", default=None, help="where to write pooled metrics json")
    ap.add_argument("--from-predictions", dest="from_predictions", nargs="?", const="", default=None,
                    metavar="CSV",
                    help="re-score an existing cv_predictions.csv (default: the one in the artifacts "
                         "directory) with the current code. No checkpoint, no cache and no GPU: for "
                         "a run whose checkpoints are gone and whose rows are not")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # EVERY head, binary and millimetre. Sizing from the binary block alone
    # builds a 1-output model against a 3-output checkpoint, and torch refuses
    # to load it -- which is the good outcome. The silent version of this bug is
    # a head that happens to match and reports one target under another's name.
    labels = all_target_names(cfg)
    n_bin = len(label_names_for(cfg))
    cfg.model.num_classes = len(labels)

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device=%s labels=%s", device, ", ".join(labels))

    dataset = primary_dataset(cfg)
    adir = artifacts_dir(cfg)

    folds = load_folds(adir / "cv_folds.json")
    check_folds_disjoint(folds)
    if len(folds) != args.folds:
        raise SystemExit(f"cv_folds.json holds {len(folds)} folds, --folds says {args.folds}")

    source = None
    if args.from_predictions is not None:
        pred_csv = Path(args.from_predictions) if args.from_predictions else adir / "cv_predictions.csv"
        out_path = Path(args.out or adir / "cv_pooled_metrics.json")
        pooled_ids, y_true, y_prob, y_pred, per_fold, fold_thresholds, source = read_predictions(
            pred_csv, folds, labels, n_bin, out_path)
        log.info("re-scoring %d rows of %s: no checkpoint is opened", len(pooled_ids), pred_csv)
    else:
        runs_root = Path(args.runs or cfg.train.out_dir)

        fold_thresholds: dict[int, np.ndarray] = {}
        pooled_ids: list[str] = []
        pooled_true: list[np.ndarray] = []
        pooled_prob: list[np.ndarray] = []
        pooled_pred: list[np.ndarray] = []
        per_fold: list[dict] = []

        for k in range(len(folds)):
            run_dir = runs_root / f"cv_fold{k}"
            ckpt_path = run_dir / "best.pt"
            if not ckpt_path.exists():
                raise SystemExit(f"{ckpt_path} missing -- round {k} has not finished")

            # Each round predicts ONLY on its own held-out fold, so no case is ever
            # scored by a model that trained on it. load_case_set applies that
            # fold's partition and works on either task.
            cases = load_case_set(cfg, "test", dataset, fold=k)
            test_ids, targets = cases.ids, cases.y
            if not test_ids:
                raise SystemExit(f"round {k} has no held-out cases")

            model = build_model(cfg.model, img_size=model_img_size(cfg))
            ckpt = load_checkpoint_file(ckpt_path, device)
            if ckpt.get("label_names") and list(ckpt["label_names"]) != list(labels):
                raise SystemExit(
                    f"round {k} was trained on {ckpt['label_names']} but the config says {labels}"
                )
            model.load_state_dict(ckpt["model"])
            model.to(device).eval()

            logits = predict_case_logits(model, cases, device,
                                         batch_size=args.batch_size or cfg.train.batch_size)
            # Sigmoid the BINARY block only, and un-standardise the millimetre block
            # with this round's own scaler. Sigmoiding the whole row -- which this
            # script did until the millimetre metrics below were checked against a
            # hand computation -- turns an 18 mm prediction into 0.9999 and then
            # scores it against a truth of 18, so the pooled MAE reported roughly
            # the mean of the target instead of the model's error. Each fold carries
            # its own scaler, so the conversion has to happen here, inside the loop,
            # before anything is pooled.
            spec = TargetSpec.from_state(ckpt.get("target_spec"))
            if n_bin < len(labels) and not spec.is_hybrid:
                raise SystemExit(
                    f"round {k}: the config declares millimetre targets "
                    f"{labels[n_bin:]} but the checkpoint carries no target_spec, so "
                    f"there is no scaler to undo. Retrain, or pool a classification "
                    f"config -- do not report standardised units as millimetres."
                )
            probs = to_report_units(logits, spec)

            # Thresholds come from that round's own validation fold, never from the
            # pooled set -- picking one threshold on all 532 would tune it on the
            # same cases it is scored against.
            metrics_path = run_dir / "metrics.json"
            val = json.loads(metrics_path.read_text(encoding="utf-8"))["val"]
            # metrics.json is nested by unit now -- {"val": {"classification": ...,
            # "regression": ...}} -- because millimetre heads have no thresholds to
            # report. The flat shape is still read so checkpoints from before the
            # hybrid head can be pooled without being retrained.
            thresholds = val.get("classification", val).get("thresholds", {})
            thr = np.array([thresholds[name] for name in labels[:n_bin]], dtype=np.float64)
            fold_thresholds[k] = thr
            preds = (probs[:, :n_bin] >= thr).astype(int)

            # Binary block only: macro AUROC over a millimetre column is not a
            # quantity. The millimetre heads are pooled and scored below, in mm.
            fold_macro = evaluate(targets[:, :n_bin], probs[:, :n_bin],
                                  labels[:n_bin])["macro_auroc"]
            per_fold.append({"fold": k, "n": len(test_ids), "macro_auroc": fold_macro})
            log.info("round %d: n=%3d  macro AUROC %.4f  (epoch %s)",
                     k, len(test_ids), fold_macro, ckpt.get("epoch", "?"))

            pooled_ids.extend(test_ids)
            pooled_true.append(targets)
            pooled_prob.append(probs)
            pooled_pred.append(preds)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        y_true = np.concatenate(pooled_true)
        y_prob = np.concatenate(pooled_prob)
        y_pred = np.concatenate(pooled_pred)

        if len(pooled_ids) != len(set(pooled_ids)):
            raise SystemExit("a case appears in more than one test fold -- partition is broken")
        log.info("pooled %d cases, each predicted once by a model that never saw it", len(pooled_ids))

        pred_csv = adir / "cv_predictions.csv"
        with pred_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            # Column names carry the unit: `prob_` for the binary block, `mm_` for
            # the millimetre block. A header that calls 18.4 mm a probability is how
            # a reader ends up quoting it as one.
            def _pred_col(i: int, name: str) -> str:
                return f"prob_{name}" if i < n_bin else f"mm_{name}"

            w.writerow(["case_id", "patient_id", "fold"]
                       + [f"true_{n}" for n in labels]
                       + [_pred_col(i, n) for i, n in enumerate(labels)]
                       + [f"pred_{n}" for n in labels[:n_bin]])
            # Folds hold PATIENT ids. On the site task a case id is
            # "<patient>#<tooth>", so the fold is looked up by the patient it
            # belongs to -- 28 sites from one scan always move together.
            fold_of = {p: k for k, f in enumerate(folds) for p in f}
            for i, case_id in enumerate(pooled_ids):
                pid = str(case_id).split(SITE_SEP)[0]
                # `.astype(int)` truncated the truth: a site with 17.4 mm of bone
                # was written to the predictions CSV as 17, and any later analysis
                # reading this file inherited a silently rounded ground truth.
                w.writerow([case_id, pid, fold_of[pid]]
                           + [str(int(v)) if j < n_bin else f"{v:.6f}"
                              for j, v in enumerate(y_true[i])]
                           + [f"{v:.6f}" for v in y_prob[i]]
                           + y_pred[i][:n_bin].tolist())
        log.info("wrote %s", pred_csv)


    binary_names = labels[:n_bin]
    # Cluster the interval on PATIENTS. A pooled row is a site, and 6,781 sites
    # come from 486 patients, so resampling rows would treat fourteen views of
    # one jaw as fourteen independent draws and return an interval far narrower
    # than the data supports. `bootstrap_ci` used to do exactly that while its
    # docstring said otherwise.
    pooled = evaluate(y_true[:, :n_bin], y_prob[:, :n_bin], binary_names,
                      n_boot=cfg.eval.bootstrap_n, ci=cfg.eval.bootstrap_ci,
                      groups=np.asarray(patients_of(pooled_ids)))

    # F1 is recomputed from each fold's own thresholds rather than retuned on the
    # pooled set, so it stays comparable with the per-round numbers.
    #
    # `evaluate` above was called WITHOUT `thresholds`, so it ran `best_f1` on
    # the pooled TEST set. That is a threshold tuned on the data it is scored
    # against. Overwriting `f1` alone left two leaked values behind: the
    # `threshold` it reported, and `f1_ci`, which was bootstrapped at that
    # threshold. Both are replaced here -- the interval by bootstrapping the
    # per-fold binary predictions directly, clustered on patients like every
    # other interval in this file.
    groups = np.asarray(patients_of(pooled_ids))
    for i, name in enumerate(binary_names):
        entry = pooled["per_label"][name]
        entry["f1"] = f1_from_binary(y_true[:, i], y_pred[:, i])
        if cfg.eval.bootstrap_n:
            _, lo, hi = bootstrap_ci(y_true[:, i], y_pred[:, i], f1_from_binary,
                                     cfg.eval.bootstrap_n, cfg.eval.bootstrap_ci,
                                     cfg.seed + i, groups)
            entry["f1_ci"] = [lo, hi]
        # There is no single pooled threshold: each fold applied its own, tuned
        # on its own validation split. Reporting one would invent it.
        entry["threshold"] = None
        entry["thresholds_by_fold"] = (None if fold_thresholds is None else
                                       {str(k): float(fold_thresholds[k][i]) for k in sorted(fold_thresholds)})
        pooled["thresholds"][name] = None
    pooled["macro_f1"] = float(np.mean([pooled["per_label"][n]["f1"] for n in binary_names]))

    print("\n" + format_metrics(pooled, binary_names,
                                f"VIT3D -- POOLED across {len(folds)} test folds"))

    mm_names = regression_names_for(cfg)
    millimetres: dict = {}
    if mm_names:
        # Every case predicted once, by a model that never saw it -- the same
        # discipline as the classification pooling, in millimetres.
        true_mm, pred_mm = y_true[:, n_bin:], y_prob[:, n_bin:]
        pooled_mm = regression_metrics(true_mm, pred_mm, mm_names)
        n_boot, level = cfg.eval.bootstrap_n, cfg.eval.bootstrap_ci
        if n_boot:
            for j, name in enumerate(mm_names):
                seen = np.isfinite(true_mm[:, j]) & np.isfinite(pred_mm[:, j])
                _, lo, hi = bootstrap_ci(true_mm[seen, j], pred_mm[seen, j],
                                         lambda t, p: float(np.abs(t - p).mean()),
                                         n_boot, level, cfg.seed + j, groups[seen])
                pooled_mm[name]["mae_ci"] = [lo, hi]
        print(format_regression(pooled_mm,
                                f"pooled across {len(folds)} test folds -- millimetres"))
        for name in mm_names:
            if "mae_ci" in pooled_mm[name]:
                lo, hi = pooled_mm[name]["mae_ci"]
                print(f"{name:24}MAE {level:.0%} CI [{lo:.3f}, {hi:.3f}] mm, patient-clustered")

        # THE HEADLINE, and until now it was the one result this script did not
        # produce: feasibility agreement was quoted as a range of five per-fold
        # figures, and the pooled millimetre errors were printed
        # here and written nowhere. Both go in the json, with the interval and
        # the direction of the disagreements. The second group is the clinical
        # one -- a site with a tooth in it is not a candidate for an implant.
        rules = dict(vars(cfg.sites))
        jaw = (list(getattr(cfg.task, "site_jaws", ["lower"])) or ["lower"])[0]
        feasibility = {"all_sites": feasibility_report(
            true_mm, pred_mm, mm_names, rules, groups, n_boot, level, cfg.seed, jaw)}
        if "needs_implant" in binary_names:
            need = y_true[:, binary_names.index("needs_implant")] == 1
            feasibility["sites_that_need_an_implant"] = feasibility_report(
                true_mm[need], pred_mm[need], mm_names, rules, groups[need],
                n_boot, level, cfg.seed, jaw)
        print("\nFEASIBILITY AT THE CONFIGURED RULE, pooled")
        print(f"{'':28}{'n':>6}{'agreement':>11}{level:>9.0%} CI{'':7}"
              f"{'feasible when not':>19}{'infeasible when feasible':>26}")
        for title, r in feasibility.items():
            if not r["n"]:
                continue
            lo, hi = r.get("agreement_ci", [float("nan")] * 2)
            print(f"{title.replace('_', ' '):28}{r['n']:>6}{r['agreement']:>11.3f}"
                  f"   [{lo:.3f}, {hi:.3f}]{r['called_feasible_when_not']:>19.3f}"
                  f"{r['called_infeasible_when_feasible']:>26.3f}")
        millimetres = {
            "regression": pooled_mm,
            "threshold_sensitivity": threshold_sensitivity(true_mm, pred_mm, mm_names,
                                                           rules, jaw=jaw),
            "feasibility": feasibility,
        }

    macros = [f["macro_auroc"] for f in per_fold]
    print(f"\nper-fold macro AUROC: {', '.join('%.4f' % m for m in macros)}")
    print(f"  mean {np.mean(macros):.4f}   sd {np.std(macros, ddof=1):.4f}"
          f"   range {min(macros):.4f}-{max(macros):.4f}")

    out_path = Path(args.out or adir / "cv_pooled_metrics.json")
    out_path.write_text(json.dumps({
        "pooled": pooled,
        **millimetres,
        "per_fold": per_fold,
        "n_cases": len(pooled_ids),
        # The count every interval in `pooled` actually rests on. A reader
        # checking whether a CI is plausible needs the number of INDEPENDENT
        # units, and on the site task that is patients, not the ~14x larger
        # case count sitting beside it.
        "n_patients": len(set(patients_of(pooled_ids))),
        "labels": labels,
        "n_folds": len(folds),
        **({"source": source} if source else {}),
    }, indent=2), encoding="utf-8")
    log.info("wrote %s", out_path)


if __name__ == "__main__":
    main()
