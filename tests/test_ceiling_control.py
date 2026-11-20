"""The planted tube must match the canal's SHAPE, not merely its volume.

`src/xai/localization.py` records why the ceiling control could not be built on
the existing planted sphere: enrichment is bounded by output resolution, so a
ceiling transfers between two targets only if they have a similar aspect ratio.
The sphere and the canal have patch fractions within 1.5x of each other and
shapes that are nothing alike, which is exactly the substitution that looks
harmless.

These pin the geometry so that premise is checked rather than assumed, and so a
later tweak to TUBE_RADIUS cannot quietly reintroduce the sphere's problem.
"""

from __future__ import annotations

import numpy as np

from tests.synthetic import (
    TUBE_RADIUS,
    make_tube_case,
    make_tube_dataset,
    signal_mask,
    tube_mask,
)

PATCH = 96
TOKEN_VOXELS = 8          # patch_size 4 x the conv stem's stride 2
CANAL_FRACTION = 0.00478  # measured; run_localization prints it
CANAL_TOKENS = 0.94       # canal diameter in tokens, from localization.py


def tokens_across(mask: np.ndarray, axis: int = 2) -> float:
    """Diameter of a tube's cross section, in tokens."""
    cross = mask.take(mask.shape[axis] // 2, axis=axis)
    radius_voxels = (cross.sum() / np.pi) ** 0.5
    return 2 * radius_voxels / TOKEN_VOXELS


def test_the_tube_matches_the_canals_patch_fraction():
    m = tube_mask(np.array([1, 0, 0]), shape=(PATCH,) * 3)
    assert abs(m.mean() - CANAL_FRACTION) / CANAL_FRACTION < 0.15, (
        f"tube is {m.mean():.4%} of the patch, canal is {CANAL_FRACTION:.4%}"
    )


def test_the_tube_matches_the_canals_aspect_ratio():
    """The premise the sphere fails, and the reason this file exists."""
    m = tube_mask(np.array([1, 0, 0]), shape=(PATCH,) * 3)
    got = tokens_across(m)
    assert abs(got - CANAL_TOKENS) < 0.2, (
        f"tube is {got:.2f} tokens across, canal is {CANAL_TOKENS}. A ceiling "
        f"measured on this would not transfer."
    )


def test_the_sphere_would_have_been_an_optimistic_control():
    """Guards the reason, not just the value.

    If someone ever swaps the tube back for the sphere, this says why that is
    wrong in the failure message rather than leaving it to be rediscovered.
    """
    blob = signal_mask(np.array([1, 0, 0]), shape=(PATCH,) * 3)
    blob_radius = (3 * blob.sum() / (4 * np.pi)) ** (1 / 3)
    blob_tokens = 2 * blob_radius / TOKEN_VOXELS

    tube = tube_mask(np.array([1, 0, 0]), shape=(PATCH,) * 3)

    assert blob_tokens > 2.5, "the sphere should span several tokens"
    assert tokens_across(tube) < 1.2, "the tube should be sub-token"
    # Comparable volumes is what makes the mistake easy; the shapes are not.
    assert 0.5 < blob.mean() / tube.mean() < 3.0, (
        "the two fractions should be within a small factor -- that similarity is "
        "precisely why substituting one for the other looks harmless"
    )


def test_the_tube_is_dark_like_a_lumen_not_bright_like_metal():
    """A bright tube would be findable by the edge response IG relies on.

    The canal is a low-contrast lumen inside bone. Planting a bright one would
    make the ceiling optimistic for exactly the methods this project has shown
    to be edge detectors.
    """
    with_tube, _ = make_tube_case(0, shape=(PATCH,) * 3, present=np.array([1]))
    without, _ = make_tube_case(0, shape=(PATCH,) * 3, present=np.array([0]))
    m = tube_mask(np.array([1]), shape=(PATCH,) * 3)
    assert with_tube[m].mean() < without[m].mean(), "the planted tube is not darker"


def test_the_tube_is_actually_present_when_the_label_says_so():
    on, _ = make_tube_case(3, shape=(48,) * 3, present=np.array([1]))
    off, _ = make_tube_case(3, shape=(48,) * 3, present=np.array([0]))
    assert not np.allclose(on, off), "the label does not change the volume"


def test_the_millimetre_columns_stay_continuous():
    """Same property make_hybrid_dataset guarantees, re-pinned for the tube task."""
    _, y = make_tube_dataset(40, seed=0, shape=(32,) * 3)
    assert set(np.unique(y[:, 0])) <= {0.0, 1.0}
    for j in (1, 2):
        assert len(np.unique(np.round(y[:, j], 3))) > 30
        assert y[:, j].std() > 1.0


def test_the_mask_is_empty_when_nothing_is_planted():
    """An empty mask must not be scored -- enrichment would divide by zero."""
    assert not tube_mask(np.array([0, 0, 0]), shape=(48,) * 3).any()


def test_radius_is_the_only_knob_and_it_moves_both_numbers_together():
    """Fraction scales with radius squared; token width scales linearly.

    Recorded so the next person tuning TUBE_RADIUS knows they cannot match one
    without moving the other, and that matching both at once is what fixed it.
    """
    assert 0.03 < TUBE_RADIUS < 0.05, (
        f"TUBE_RADIUS {TUBE_RADIUS} is outside the range that matches the canal "
        f"on both fraction and aspect ratio"
    )


# ---------------------------------------------------------------------------
# The run itself: settings come from the config and the constants, nowhere else.
# ---------------------------------------------------------------------------

import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from src.utils.config import load_config  # noqa: E402
from src.xai import ENSEMBLE_METHODS  # noqa: E402
from src.xai.runner import ensemble_options  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_ceiling_control.py"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "sites.yaml"


def _script():
    spec = importlib.util.spec_from_file_location("run_ceiling_control", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_config_asks_for_256_ig_steps_and_200_shap_samples():
    opts = ensemble_options(load_config(str(CONFIG)))
    assert opts["integrated_gradients"]["steps"] == 256
    assert opts["gradient_shap"]["n_samples"] == 200


def test_the_script_passes_exactly_ensemble_options_to_build_ensemble(monkeypatch):
    mod = _script()
    cfg = load_config(str(CONFIG))
    seen = {}

    def fake_build_ensemble(model, device, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(mod, "build_ensemble", fake_build_ensemble)
    x = np.arange(mod.N_TRAIN, dtype=np.float32).reshape(-1, 1, 1, 1, 1) * np.ones((1, 1, 2, 2, 2),
                                                                               np.float32)
    mod.build_methods(None, "cpu", cfg, x)

    assert seen.pop("names") == ENSEMBLE_METHODS
    baselines, mean_volume = seen.pop("baselines"), seen.pop("mean_volume")
    assert seen == ensemble_options(cfg)
    expected = np.random.default_rng(cfg.seed).choice(mod.N_TRAIN, size=16, replace=False)
    assert baselines.shape == (16, 1, 2, 2, 2)
    assert np.array_equal(baselines[:, 0, 0, 0, 0].numpy(), expected.astype(np.float32))
    assert mean_volume.shape == (1, 1, 2, 2, 2)


def test_the_scoring_seeds_give_32_tubes_and_the_training_seeds_43():
    mod = _script()
    _, y = make_tube_dataset(mod.N_TRAIN, seed=0, shape=(8,) * 3)
    _, ys = make_tube_dataset(mod.N_SCORE, seed=90_000, shape=(8,) * 3)
    assert int(y[:, 0].sum()) == 43
    assert int(ys[:, 0].sum()) == 32


@pytest.mark.parametrize("flag", [
    ["--n-train", "8"], ["--n-score", "8"], ["--epochs", "60"], ["--lr", "0.001"],
    ["--ig-steps", "64"], ["--shap-samples", "32"], ["--min-auroc", "0.5"],
    ["--methods", "gradcam"], ["--max-epochs", "500"], ["--check-every", "1"],
])
def test_every_deleted_option_is_refused(flag):
    mod = _script()
    with pytest.raises(SystemExit):
        mod.parse_args(["--config", str(CONFIG), *flag])


def test_the_only_option_is_config():
    assert _script().parse_args([]).config == "configs/sites.yaml"


def test_the_csv_row_carries_every_setting():
    mod = _script()
    meta = dict.fromkeys(
        ["ig_steps", "shap_samples", "ig_reference", "shap_baselines", "target",
         "target_index", "topk", "n_train", "n_score", "n_scored", "epochs", "lr",
         "seed", "heldout_auroc", "height_mae_ratio", "code_version", "git_commit",
         "max_epochs", "check_every", "n_val", "val_seed"], 0)
    scores = {"pointing_hit": 1, "mass_inside": 0.1, "enrichment": 2.0, "mask_fraction": 0.004}

    class IG:
        last_completeness_error = 0.01

    ig = mod.case_row(scores, 3, "integrated_gradients", IG(), meta)
    other = mod.case_row(scores, 3, "gradcam", object(), meta)
    for row in (ig, other):
        assert set(meta) | set(scores) | {"case", "method"} <= set(row)
    assert ig["completeness_error"] == 0.01
    assert "completeness_error" not in other


def test_the_script_does_not_build_its_own_methods_or_baselines():
    text = SCRIPT.read_text(encoding="utf-8")
    for banned in ("build_method(", "make_baseline", "baseline=", "METHODS = ", "measured = "):
        assert banned not in text, banned


def test_the_training_rule_constants():
    mod = _script()
    assert (mod.N_TRAIN, mod.N_VAL, mod.N_SCORE) == (96, 32, 64)
    assert (mod.MAX_EPOCHS, mod.CHECK_EVERY, mod.LR, mod.BATCH) == (200, 5, 3.0e-4, 8)
    assert (mod.MIN_AUROC, mod.MAX_HEIGHT_RATIO) == (0.85, 0.50)
    assert not hasattr(mod, "EPOCHS")


def test_the_validation_seeds_give_17_tubes_and_share_no_case():
    mod = _script()
    _, yv = make_tube_dataset(mod.N_VAL, seed=50_000, shape=(8,) * 3)
    assert int(yv[:, 0].sum()) == 17
    train = set(range(0, mod.N_TRAIN))
    val = set(range(50_000, 50_000 + mod.N_VAL))
    score = set(range(90_000, 90_000 + mod.N_SCORE))
    assert not (train & val) and not (val & score) and not (train & score)


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 3)

    def forward(self, x):
        return self.lin(x.reshape(len(x), -1))


def _tiny_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 1, 2, 2, 2)).astype(np.float32)
    y = np.c_[rng.integers(0, 2, 16), rng.normal(18, 3, 16),
              rng.normal(10, 2, 16)].astype(np.float32)
    return x, y


def test_training_stops_at_the_first_validation_check_that_passes(monkeypatch):
    mod = _script()
    x, y = _tiny_data()
    results = iter([(0.90, 0.80), (0.80, 0.40), (0.90, 0.40)])
    seen = []

    def fake_gate(out, ys, y_train):
        seen.append(y_train)
        return next(results)

    monkeypatch.setattr(mod, "gate_values", fake_gate)
    n = mod.train_until_learned(_Tiny(), x, y, x[:8], y[:8], torch.device("cpu"), 50, 1e-3,
                                batch=8, check_every=5)
    assert n == 15                       # check 1 fails the ratio, check 2 the AUROC
    assert len(seen) == 3
    assert all(t is y for t in seen)     # the unstandardised training labels


def test_training_that_never_passes_stops_the_run(monkeypatch):
    mod = _script()
    x, y = _tiny_data()
    monkeypatch.setattr(mod, "gate_values", lambda *a: (0.5, 1.0))
    with pytest.raises(SystemExit, match="not learned"):
        mod.train_until_learned(_Tiny(), x, y, x[:8], y[:8], torch.device("cpu"), 10, 1e-3,
                                batch=8, check_every=5)


def test_the_csv_metadata_records_the_training_rule():
    text = SCRIPT.read_text(encoding="utf-8")
    for key in ('"epochs": epochs_trained', '"max_epochs": MAX_EPOCHS',
                '"check_every": CHECK_EVERY', '"n_val": N_VAL', '"val_seed": 50_000'):
        assert key in text, key
