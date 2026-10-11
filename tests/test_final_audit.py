"""What a file-by-file audit found, each pinned where it would come back.

Every one of these produced a plausible number, or no error at all:

  * the app compared a temperature-scaled probability with a threshold tuned on
    the raw one;
  * three XAI scripts made GradientSHAP maps at 24 samples while the config --
    and the RUNBOOK -- said 200;
  * the geometric baseline's feasibility sweep read thresholds from a config
    key that does not exist, and was skipped in silence;
  * `train.py --test` tuned its F1 threshold on the test split;
  * a checkpoint the safe loader refused was handed to the unsafe one.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.inference.checkpoint import load_bundle
from src.inference.predict import score_sites
from src.inference.results_summary import summarise
from src.train import loop
from src.train.loop import ALLOW_UNSAFE_ENV, Trainer, load_checkpoint_file
from src.utils.config import load_config
from src.xai.runner import ensemble_options
from tests.toy_scan import (
    MODEL_CONFIG,
    NAMES,
    tiny_model,
    tiny_spec,
    write_tiny_checkpoint,
    write_toy_scan,
)

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
RULES = {"min_height_mandible_mm": 12.0, "min_height_maxilla_mm": 10.0, "min_width_mm": 6.0}


def script(name: str):
    """Import a script by path; `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location(f"{name}_under_audit", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source(name: str) -> str:
    return (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    return float(np.log(p / (1.0 - p)))


# --------------------------------------------------------------------------
class TestTheDecisionIsMadeOnOneScale:
    """Training tunes the `needs_implant` threshold on sigmoid(logit). The app
    shows sigmoid(logit / T). It compared the second with a threshold for the
    first: on the October fold 0 (T = 1.49, threshold 0.901) that changed 8 of
    146 "needs an implant" calls on its test patients."""

    @staticmethod
    def bundle(tmp_path, temperature=None, threshold=0.8):
        path = write_tiny_checkpoint(tmp_path / "m.pt")
        if temperature is not None:
            (tmp_path / "calibration.json").write_text(json.dumps({"temperature": temperature}))
        (tmp_path / "best_val_metrics.json").write_text(json.dumps(
            {"thresholds": {"needs_implant": threshold}, "regression": {}}))
        return load_bundle(path, CPU)

    def test_without_a_temperature_the_threshold_is_the_file_s(self, tmp_path):
        b = self.bundle(tmp_path)
        assert b.reported_thresholds() == {"needs_implant": 0.8} == b.thresholds

    def test_with_one_it_moves_to_the_reported_scale(self, tmp_path):
        b = self.bundle(tmp_path, temperature=2.0)
        assert b.thresholds == {"needs_implant": 0.8}, "what training wrote is kept as written"
        assert b.reported_thresholds()["needs_implant"] == pytest.approx(sigmoid(logit(0.8) / 2.0))
        d = b.describe(0.3)
        assert d["decision_thresholds"] == b.reported_thresholds()
        assert d["decision_thresholds_raw"] == {"needs_implant": 0.8}

    @pytest.mark.parametrize("temperature", [0.6, 1.0, 1.3008, 1.4916, 3.0])
    def test_the_app_decides_exactly_as_the_validated_rule_does(self, tmp_path, temperature):
        """For every logit, calibrated p against the reported threshold is raw p against the raw one."""
        b = self.bundle(tmp_path, temperature=temperature, threshold=0.9010578)
        info = {"thresholds": b.describe(0.3)["decision_thresholds"], "mae": {}}
        for raw in np.linspace(0.02, 0.995, 197):
            z = logit(raw)
            site = {"tooth": 36, "jaw": "lower", "prediction": {"outputs": {
                "needs_implant": float(sigmoid(z / temperature)),
                "available_height_mm": 20.0, "ridge_width_mm": 9.0}}}
            got = score_sites([site], info, RULES)[0]["verdict"]["needs_implant"]
            assert got == (raw >= 0.9010578), (temperature, raw)

    def test_a_result_stored_before_the_fix_is_judged_like_a_new_one(self, tmp_path):
        """Its description holds the threshold as the file wrote it, and no raw copy beside it."""
        from app.analysis import bundle_info

        new = self.bundle(tmp_path, temperature=1.4916, threshold=0.901).describe(0.3)
        old = {k: v for k, v in new.items() if k != "decision_thresholds_raw"}
        old["decision_thresholds"] = {"needs_implant": 0.901}
        assert bundle_info(old)["thresholds"] == pytest.approx(bundle_info(new)["thresholds"])
        assert bundle_info(new)["thresholds"] == new["decision_thresholds"], "a new one is not moved twice"
        uncalibrated = {"decision_thresholds": {"needs_implant": 0.901}, "temperature": 1.0}
        assert bundle_info(uncalibrated)["thresholds"] == {"needs_implant": 0.901}

    def test_a_model_kept_from_before_the_fix_is_listed_on_the_new_scale(self, tmp_path):
        """Its meta.json was written once, when it was added."""
        from app.registry import ModelRegistry
        from app.settings import load_settings

        self.bundle(tmp_path, temperature=1.4916, threshold=0.901)
        settings = load_settings(ROOT / "configs" / "app.yaml", data_dir=str(tmp_path / "data"), device="cpu")
        registry = ModelRegistry(settings)
        added = registry.add([(name, tmp_path / name) for name in
                              ("m.pt", "calibration.json", "best_val_metrics.json")])
        new = added["description"]["decision_thresholds"]
        path = registry._meta_path(added["id"])
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["description"]["decision_thresholds"] = meta["description"].pop("decision_thresholds_raw")
        path.write_text(json.dumps(meta), encoding="utf-8")

        listed = registry.list()[0]["description"]
        assert listed["decision_thresholds"] == pytest.approx(new)
        assert listed["decision_thresholds_raw"] == {"needs_implant": 0.901}

    def test_the_old_comparison_would_have_missed_a_site_the_rule_calls(self, tmp_path):
        b = self.bundle(tmp_path, temperature=1.4916, threshold=0.901)
        raw = 0.93                                   # above the validated threshold
        shown = sigmoid(logit(raw) / 1.4916)
        assert shown < 0.901, "against the raw threshold the app said 'no implant needed'"
        assert shown >= b.reported_thresholds()["needs_implant"]


# --------------------------------------------------------------------------
class TestEveryXaiScriptReadsTheSameSettings:
    SCRIPTS = ("run_xai", "run_faithfulness", "run_localization", "run_adaptive", "make_figures")

    def test_the_research_config_gives_the_sizes_that_make_a_claim(self):
        opts = ensemble_options(load_config(ROOT / "configs" / "sites.yaml"))
        assert opts == {"integrated_gradients": {"steps": 256, "batch_size": 4},
                        "gradient_shap": {"n_samples": 200, "batch_size": 4}}

    def test_the_smoke_config_gives_its_own(self):
        opts = ensemble_options(load_config(ROOT / "configs" / "sites_smoke.yaml"))
        assert opts["integrated_gradients"]["steps"] == 16
        assert opts["gradient_shap"]["n_samples"] == 8

    def test_a_flag_still_wins(self):
        opts = ensemble_options(load_config(ROOT / "configs" / "sites.yaml"), ig_steps=32, shap_samples=24)
        assert opts["integrated_gradients"]["steps"] == 32 and opts["gradient_shap"]["n_samples"] == 24

    @pytest.mark.parametrize("name", SCRIPTS)
    def test_no_script_builds_the_ensemble_any_other_way(self, name):
        """`run_localization.py` passed a literal 24; two others passed nothing and got the class default."""
        text = source(name)
        assert "ensemble_options(" in text, f"{name} does not take its XAI settings from the config"
        assert '"n_samples":' not in text and "'n_samples':" not in text, f"{name} sets a sample count itself"
        build = text[text.index("build_ensemble("):]
        call = build[:build.index(")\n") + 1]
        assert "**" in call, f"{name} builds the ensemble without the options: {call}"

    def test_the_sample_count_is_written_into_the_rows(self):
        for name in ("run_localization", "run_adaptive"):
            assert '"shap_samples":' in source(name), name

    def test_a_localisation_file_that_does_not_say_is_read_as_24(self, tmp_path):
        rows = [{"case_id": f"P{p}#36", "patient_id": f"P{p}", "method": m, "structure": "nerve",
                 "enrichment": 1.0 + 0.1 * p, "mask_fraction": 0.005, "pointing_hit": False}
                for p in range(4) for m in ("gradcam", "gradient_shap")]
        art = tmp_path / "artifacts_sites"
        art.mkdir()
        pd.DataFrame(rows).to_csv(art / "results_localization.csv", index=False)
        summary = summarise(art)
        assert summary.data["localisation"]["results_localization.csv"]["shap_samples"] is None
        assert "made at 24 samples" in " ".join(summary.lines)

        pd.DataFrame(rows).assign(shap_samples=200, ig_steps=256).to_csv(
            art / "results_localization.csv", index=False)
        summary = summarise(art)
        assert summary.data["localisation"]["results_localization.csv"]["shap_samples"] == [200]
        assert "do not quote its row" not in " ".join(summary.lines)

        pd.DataFrame(rows).assign(shap_samples=24).to_csv(art / "results_localization.csv", index=False)
        assert "do not quote its row" in " ".join(summarise(art).lines)


# --------------------------------------------------------------------------
class TestTheBaselineIsScoredOnTheVerdictToo:
    def test_the_rules_come_from_where_every_other_script_reads_them(self):
        rules = script("run_geometric_baseline").clinical_rules(load_config(ROOT / "configs" / "sites.yaml"))
        assert rules == RULES

    def test_a_config_without_them_stops_and_does_not_skip(self):
        with pytest.raises(SystemExit, match="sites"):
            script("run_geometric_baseline").clinical_rules(SimpleNamespace(task=SimpleNamespace()))

    def test_the_key_that_never_existed_is_not_read(self):
        text = source("run_geometric_baseline")
        assert '"rules", {}' not in text
        assert not hasattr(load_config(ROOT / "configs" / "sites.yaml").task, "rules")

    def test_it_is_read_against_the_floor_of_the_sites_it_measured(self, tmp_path):
        """It answers the easy fifth of the sites; the other four fifths are not its floor."""
        from src.train.targets import no_information_regression, regression_metrics

        names = ["available_height_mm"]
        true = np.concatenate([np.linspace(10.0, 12.0, 20), np.linspace(0.0, 40.0, 80)])[:, None]
        pred = np.full_like(true, np.nan)
        pred[:20, 0] = true[:20, 0] + 1.0                      # 1 mm off, on a subset whose spread is 0.5
        measured, floors = regression_metrics(true, pred, names), no_information_regression(true, names)
        assert measured[names[0]]["n"] == 20 and floors[names[0]]["n"] == 100
        assert measured[names[0]]["mae"] / floors[names[0]]["mae"] < 1 < \
            measured[names[0]]["mae"] / measured[names[0]]["mae_floor"]

        art = tmp_path / "artifacts_sites"
        art.mkdir()
        (art / "results_geometric_baseline_fold0.json").write_text(json.dumps({
            "split": "test", "fold": 0, "n": 100, "targets": names, "regression": measured,
            "floors": floors, "unmeasured": 80, "threshold_sensitivity": []}), encoding="utf-8")
        summary = summarise(art)
        row = summary.data["geometric_baseline"][0]
        assert row["measured"] == 20 and row["sites"] == 100
        assert row["mae/floor"] > 1, "the ratio is against the floor of the sites it measured"
        assert row["floor_on_measured"] < row["floor_all_sites"]
        assert "No feasibility sweep" in " ".join(summary.lines)

    def test_the_printout_names_the_floor_it_divides_by(self):
        text = source("run_geometric_baseline")
        assert 'm["mae"] / own' in text and 'm["mae"] / f["mae"]' not in text


# --------------------------------------------------------------------------
class TestTheTestSplitDoesNotTuneItsOwnThreshold:
    def test_the_validation_thresholds_are_passed_when_test_is_scored(self):
        text = source("train")
        assert 'score("test", thresholds=' in text
        assert "thresholds=thresholds," in text, "score() does not hand them to evaluate()"

    def test_what_passing_them_changes(self):
        """`evaluate` without thresholds picks the best F1 on the data it is given."""
        from src.train.metrics import evaluate
        rng = np.random.default_rng(0)
        y = (rng.random(400) < 0.2).astype(int)[:, None]
        p = np.clip(0.3 * y + rng.normal(0.4, 0.2, size=(400, 1)), 0, 1)
        tuned = evaluate(y, p, ["needs_implant"])
        fixed = evaluate(y, p, ["needs_implant"], thresholds={"needs_implant": 0.9})
        assert tuned["thresholds"]["needs_implant"] != 0.9
        assert fixed["thresholds"]["needs_implant"] == 0.9
        assert fixed["per_label"]["needs_implant"]["f1"] <= tuned["per_label"]["needs_implant"]["f1"]


# --------------------------------------------------------------------------
class TestACheckpointIsPlainDataOrItIsNotOpened:
    """The fallback to `weights_only=False` unpickled exactly the files the safe loader had refused."""

    @staticmethod
    def hostile(tmp_path) -> Path:
        path = tmp_path / "best.pt"
        torch.save({"model": tiny_model().state_dict(), "extra": SimpleNamespace(x=1)}, path)
        return path

    def test_a_training_checkpoint_loads(self, tmp_path):
        ckpt = load_checkpoint_file(write_tiny_checkpoint(tmp_path / "m.pt"), CPU)
        assert ckpt["label_names"] == NAMES

    def test_anything_else_is_refused_by_default(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ALLOW_UNSAFE_ENV, raising=False)
        with pytest.raises(RuntimeError, match="not a plain-data checkpoint"):
            load_checkpoint_file(self.hostile(tmp_path), CPU)

    def test_the_owner_can_still_open_their_own_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv(ALLOW_UNSAFE_ENV, "1")
        assert load_checkpoint_file(self.hostile(tmp_path), CPU)["extra"].x == 1
        monkeypatch.delenv(ALLOW_UNSAFE_ENV)
        assert load_checkpoint_file(self.hostile(tmp_path), CPU, allow_unsafe=True)["extra"].x == 1

    def test_a_file_that_is_not_there_is_reported_as_that(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_checkpoint_file(tmp_path / "nothing.pt", CPU)

    def test_resuming_a_checkpoint_without_a_best_score_starts_below_any_skill(self, tmp_path):
        cfg = SimpleNamespace(model=SimpleNamespace(**MODEL_CONFIG), task=SimpleNamespace(mm_weight=1.0),
                              train=SimpleNamespace(lr=1e-3, weight_decay=0.0, amp=False, out_dir=str(tmp_path)))
        trainer = Trainer(tiny_model(), cfg, NAMES, device=CPU, out_dir=tmp_path, spec=tiny_spec())
        trainer.save_checkpoint(0, "last.pt")
        ckpt = torch.load(tmp_path / "last.pt", weights_only=True)
        del ckpt["best_macro_auroc"]
        torch.save(ckpt, tmp_path / "old.pt")
        trainer.load_checkpoint(tmp_path / "old.pt")
        assert trainer.best_macro_auroc == float("-inf"), "an untrained hybrid head scores about -3"
        assert loop.ALLOW_UNSAFE_ENV == "CAPSTONE_ALLOW_UNSAFE_CHECKPOINTS"


# --------------------------------------------------------------------------
class TestSmallerThings:
    def test_a_resumed_cache_build_keeps_the_rows_it_already_had(self, tmp_path):
        root = tmp_path / "ToothFairy3"
        for pid in ("A_001", "B_002"):
            image, mask = write_toy_scan(tmp_path / pid, image_name=f"{pid}_0000.nii.gz")
            (root / "imagesTr").mkdir(parents=True, exist_ok=True)
            (root / "labelsTr").mkdir(parents=True, exist_ok=True)
            image.rename(root / "imagesTr" / image.name)
            mask.rename(root / "labelsTr" / f"{pid}.nii.gz")
        config = tmp_path / "cache.yaml"
        config.write_text(f"extends: {(ROOT / 'configs' / 'sites.yaml').as_posix()}\n"
                          f"data:\n  cache_dir: {(tmp_path / 'cache').as_posix()}\n", encoding="utf-8")
        env = {**os.environ, "TOOTHFAIRY3_ROOT": str(root)}

        def build(*extra):
            done = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_site_cache.py"),
                                   "--config", str(config), *extra], capture_output=True, text=True,
                                  cwd=ROOT, env=env)
            assert done.returncode == 0, done.stderr[-1500:] + done.stdout[-500:]
            return pd.read_csv(tmp_path / "cache" / "site_cache_manifest.csv", dtype={"patient_id": str})

        assert build("--limit", "1").patient_id.tolist() == ["A_001"]
        assert build().patient_id.tolist() == ["A_001", "B_002"], "the second run wrote over the first's row"

    def test_a_pooled_file_cut_short_is_a_problem_and_not_a_traceback(self, tmp_path):
        from src.inference.handback import PROBLEM, Report, check_results
        art = tmp_path / "artifacts_sites"
        art.mkdir()
        (art / "cv_pooled_metrics.json").write_text('{"pooled": {"per_la', encoding="utf-8")
        report = Report()
        check_results(report, art)
        assert any(f.status == PROBLEM and "cannot be read as JSON" in f.detail for f in report.findings)

    def test_a_report_cell_cannot_be_a_formula(self):
        from app.server import as_text
        assert as_text("=HYPERLINK(1)") == "'=HYPERLINK(1)"
        assert as_text("+1") == "'+1" and as_text("-1") == "'-1" and as_text("@x") == "'@x"
        assert as_text("ToothFairy3P_339") == "ToothFairy3P_339" and as_text(None) == ""

    def test_a_split_that_cannot_be_calibrated_ends_in_one_line(self):
        """`fit_temperature` refuses a split with no minimum. `run_adaptive.py` let
        the refusal out as a traceback: two of five folds of a rehearsal."""
        text = source("run_adaptive")
        call = text.index("temperature = fit_temperature(")
        assert "try:" in text[call - 40:call], "the call sits directly under a try"
        handler = text[call:call + 700]
        assert "except ValueError as exc" in handler and "raise SystemExit(" in handler

    def test_the_randomisation_printout_names_its_statistics(self):
        text = source("run_faithfulness")
        assert 'f"mean_at_{last_stage}"' in text and '"mean_over_stages"' in text
        assert "MEDIAN at {last_stage}" in text

    def test_pooling_takes_a_batch_size_and_no_flag_it_ignores(self):
        text = source("pool_cv")
        assert '"--batch-size"' in text and '"--num-workers"' not in text
        assert "args.batch_size or cfg.train.batch_size" in text

    def test_the_release_workflow_runs_what_its_header_says(self):
        import yaml
        flow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
        runs = [s.get("run", "") for s in flow["jobs"]["release"]["steps"]]
        for wanted in ("scripts/version.py --check", "scripts/check_imports.py", "ruff check .", "pytest"):
            assert any(wanted in r for r in runs), wanted
