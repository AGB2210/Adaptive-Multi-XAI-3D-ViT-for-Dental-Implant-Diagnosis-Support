"""Pooled figures are a function of the prediction rows, so they can be made from the rows.

Four of the five August checkpoints were never copied off the machine that
trained them; `cv_predictions.csv` was. `pool_cv.py --from-predictions` is the
script's own second half run on that file, and what is pinned here is that it
scores exactly what the checkpoint path would have scored, and refuses a file
that is not the pooled predictions of this partition.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train.targets import feasibility_report

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["needs_implant", "available_height_mm", "ridge_width_mm"]
FOLDS = [[f"P{p:02d}" for p in range(k * 6, k * 6 + 6)] for k in range(3)]


@pytest.fixture(scope="module")
def pool_cv():
    """Import the script by path; `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location("pool_cv_under_test", ROOT / "scripts" / "pool_cv.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predictions(seed: int = 0) -> pd.DataFrame:
    """What the checkpoint loop writes: one row per site, in the fold its patient is held out in."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, fold in enumerate(FOLDS):
        for patient in fold:
            for tooth in (36, 37, 46, 47):
                need = int(rng.random() < 0.4)
                height, width = rng.uniform(4, 22), rng.uniform(3, 12)
                prob = float(np.clip(0.7 * need + rng.normal(0.15, 0.2), 0.001, 0.999))
                rows.append({"case_id": f"{patient}#{tooth}", "patient_id": patient, "fold": k,
                             "true_needs_implant": need,
                             "true_available_height_mm": round(height, 6), "true_ridge_width_mm": round(width, 6),
                             "prob_needs_implant": round(prob, 6),
                             "mm_available_height_mm": round(height + rng.normal(0, 3), 6),
                             "mm_ridge_width_mm": round(width + rng.normal(0, 2), 6),
                             "pred_needs_implant": int(prob >= 0.5)})
    return pd.DataFrame(rows)


def read(pool_cv, path: Path, previous: Path | None = None):
    return pool_cv.read_predictions(path, FOLDS, LABELS, 1, previous or path.with_name("no_such.json"))


class TestTheRowsComeBackAsTheyWereWritten:
    def test_the_arrays_are_the_columns(self, pool_cv, tmp_path):
        frame = predictions()
        frame.to_csv(tmp_path / "cv_predictions.csv", index=False)
        ids, y_true, y_prob, y_pred, per_fold, thresholds, source = read(pool_cv, tmp_path / "cv_predictions.csv")
        assert ids == frame["case_id"].tolist()
        np.testing.assert_array_equal(y_true[:, 0], frame["true_needs_implant"])
        np.testing.assert_allclose(y_true[:, 1], frame["true_available_height_mm"])
        np.testing.assert_allclose(y_prob[:, 0], frame["prob_needs_implant"])
        np.testing.assert_allclose(y_prob[:, 2], frame["mm_ridge_width_mm"])
        np.testing.assert_array_equal(y_pred[:, 0], frame["pred_needs_implant"])
        assert [f["n"] for f in per_fold] == [24, 24, 24]
        assert thresholds is None and "no earlier pooled json" in source["thresholds"]
        assert len(source["sha256"]) == 64 and source["from_predictions"] == "cv_predictions.csv"

    def test_thresholds_are_carried_from_the_pooled_json_of_the_same_run(self, pool_cv, tmp_path):
        predictions().to_csv(tmp_path / "cv_predictions.csv", index=False)
        by_fold = {"0": 0.69, "1": 0.62, "2": 0.74}
        earlier = tmp_path / "cv_pooled_metrics.json"
        earlier.write_text(json.dumps(
            {"n_cases": 72, "pooled": {"per_label": {"needs_implant": {"thresholds_by_fold": by_fold}}}}))
        thresholds = read(pool_cv, tmp_path / "cv_predictions.csv", earlier)[5]
        assert {k: float(v[0]) for k, v in thresholds.items()} == {0: 0.69, 1: 0.62, 2: 0.74}

    def test_a_pooled_json_of_another_run_lends_nothing(self, pool_cv, tmp_path):
        predictions().to_csv(tmp_path / "cv_predictions.csv", index=False)
        earlier = tmp_path / "cv_pooled_metrics.json"
        earlier.write_text(json.dumps({"n_cases": 6781, "pooled": {"per_label": {
            "needs_implant": {"thresholds_by_fold": {"0": 0.1, "1": 0.1, "2": 0.1}}}}}))
        assert read(pool_cv, tmp_path / "cv_predictions.csv", earlier)[5] is None


class TestAFileThatIsNotThePooledPredictions:
    def test_a_row_in_the_wrong_fold_is_refused(self, pool_cv, tmp_path):
        """Scored by a model that trained on that patient, or a file from another partition."""
        frame = predictions()
        frame.loc[frame.patient_id == "P00", "fold"] = 1
        frame.to_csv(tmp_path / "cv_predictions.csv", index=False)
        with pytest.raises(SystemExit, match="not in the fold cv_folds.json gives their patient"):
            read(pool_cv, tmp_path / "cv_predictions.csv")

    def test_a_patient_the_partition_does_not_know_is_refused(self, pool_cv, tmp_path):
        frame = predictions()
        frame.loc[frame.patient_id == "P03", ["case_id", "patient_id"]] = ["Q99#36", "Q99"]
        frame = frame.drop_duplicates("case_id")
        frame.to_csv(tmp_path / "cv_predictions.csv", index=False)
        with pytest.raises(SystemExit, match="another"):
            read(pool_cv, tmp_path / "cv_predictions.csv")

    def test_a_case_twice_is_refused(self, pool_cv, tmp_path):
        frame = predictions()
        pd.concat([frame, frame.iloc[:2]]).to_csv(tmp_path / "cv_predictions.csv", index=False)
        with pytest.raises(SystemExit, match="more than once"):
            read(pool_cv, tmp_path / "cv_predictions.csv")

    def test_a_file_without_a_millimetre_column_is_refused(self, pool_cv, tmp_path):
        predictions().drop(columns="mm_ridge_width_mm").to_csv(tmp_path / "cv_predictions.csv", index=False)
        with pytest.raises(SystemExit, match="mm_ridge_width_mm"):
            read(pool_cv, tmp_path / "cv_predictions.csv")

    def test_a_patient_column_that_disagrees_with_the_case_is_refused(self, pool_cv, tmp_path):
        frame = predictions()
        frame.loc[0, "patient_id"] = "P07"
        frame.to_csv(tmp_path / "cv_predictions.csv", index=False)
        with pytest.raises(SystemExit, match="does not match the patient in case_id"):
            read(pool_cv, tmp_path / "cv_predictions.csv")

    def test_a_fold_with_no_rows_is_refused(self, pool_cv, tmp_path):
        frame = predictions()
        frame[frame.fold != 2].to_csv(tmp_path / "cv_predictions.csv", index=False)
        with pytest.raises(SystemExit, match="holds 2 folds"):
            read(pool_cv, tmp_path / "cv_predictions.csv")

    def test_no_file_is_one_line(self, pool_cv, tmp_path):
        with pytest.raises(SystemExit, match="not found"):
            read(pool_cv, tmp_path / "cv_predictions.csv")


class TestTheCommand:
    @pytest.fixture
    def run(self, tmp_path):
        art = tmp_path / "artifacts"
        art.mkdir()
        (art / "cv_folds.json").write_text(json.dumps({"folds": FOLDS, "meta": {}}))
        frame = predictions()
        frame.to_csv(art / "cv_predictions.csv", index=False)
        config = tmp_path / "pool.yaml"
        config.write_text(f"extends: {(ROOT / 'configs' / 'sites.yaml').as_posix()}\n"
                          f"data:\n  artifacts_dir: {art.as_posix()}\n"
                          f"eval:\n  bootstrap_n: 200\n", encoding="utf-8")

        def go(*extra):
            return subprocess.run([sys.executable, str(ROOT / "scripts" / "pool_cv.py"), "--config", str(config),
                                   "--folds", "3", "--from-predictions", *extra],
                                  capture_output=True, text=True, cwd=ROOT)
        return art, frame, go

    def test_it_writes_the_feasibility_block_from_rows_alone(self, run):
        art, frame, go = run
        before = (art / "cv_predictions.csv").read_bytes()
        done = go()
        assert done.returncode == 0, done.stderr[-2000:]
        assert "FEASIBILITY AT THE CONFIGURED RULE" in done.stdout
        out = json.loads((art / "cv_pooled_metrics.json").read_text())
        assert out["n_cases"] == 72 and out["n_patients"] == 18 and out["n_folds"] == 3
        assert out["source"]["note"] == "re-scored from the rows; no checkpoint was opened"
        assert out["pooled"]["per_label"]["needs_implant"]["thresholds_by_fold"] is None

        mm = LABELS[1:]
        true_mm = frame[[f"true_{n}" for n in mm]].to_numpy(float)
        pred_mm = frame[[f"mm_{n}" for n in mm]].to_numpy(float)
        expected = feasibility_report(true_mm, pred_mm, mm, {"min_height_mandible_mm": 12.0,
                                                             "min_height_maxilla_mm": 10.0, "min_width_mm": 6.0},
                                      frame["patient_id"].to_numpy(), 0, 0.95, 1337, "lower")
        got = out["feasibility"]["all_sites"]
        assert got["agreement"] == pytest.approx(expected["agreement"])
        assert got["called_feasible_when_not"] == pytest.approx(expected["called_feasible_when_not"])
        assert out["regression"]["available_height_mm"]["mae"] == pytest.approx(
            float(np.abs(true_mm[:, 0] - pred_mm[:, 0]).mean()), abs=1e-6)
        assert (art / "cv_predictions.csv").read_bytes() == before, "the rows are read, never rewritten"

    def test_a_file_from_another_partition_is_exit_1_and_writes_nothing(self, run):
        art, frame, go = run
        frame.assign(fold=(frame["fold"] + 1) % 3).to_csv(art / "cv_predictions.csv", index=False)
        done = go()
        assert done.returncode == 1
        assert "not in the fold cv_folds.json gives their patient" in done.stderr
        assert not (art / "cv_pooled_metrics.json").exists()
