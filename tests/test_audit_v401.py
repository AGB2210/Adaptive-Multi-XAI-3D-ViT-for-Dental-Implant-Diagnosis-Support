"""Faults found by the November 2026 audit and fixed in v4.0.1.

The occupancy fault has behavioural tests in `test_implant_sites.py`
(`TestRestorationsBelongToOneJaw`); these pin the three script-level ones.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch

from src.xai.adaptive import pareto_sweep

ROOT = Path(__file__).resolve().parents[1]


def source(name: str) -> str:
    return (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")


class TestTheEnsembleIsCostedOnItsOwnMethods:
    """`run_xai.py` times `gradcam_input` too, which is not in the ensemble.
    Summing every row costed the full ensemble at 37.57 s where its four
    methods take 37.48 s."""

    def test_pareto_sweep_costs_exactly_what_it_is_given(self):
        per_case = [{"uncertainty": 1.0, "cheap_eval": 0.0, "fused_eval": 0.0}]
        runtimes = {"attention_rollout": 1.0, "gradcam": 2.0}
        row = pareto_sweep(per_case, runtimes, fractions=(1.0,))[0]
        assert row["mean_cost_seconds"] == 3.0

    def test_run_adaptive_passes_only_the_methods_it_ran(self):
        tree = ast.parse(source("run_adaptive"))
        comprehensions = [n for n in ast.walk(tree) if isinstance(n, ast.DictComp)]
        assert any(ast.unparse(n) == "{m: runtimes[m] for m in args.methods}" for n in comprehensions), (
            "the Pareto sweep must be costed on the methods this run fused, not on every "
            "row of xai_runtime.csv")


class TestTheGeometricBaselineKeepsItsRows:
    def test_it_writes_per_site_rows_beside_the_summary(self):
        text = source("run_geometric_baseline")
        assert '_sites.csv' in text and "geo_" in text, (
            "without per-site rows the comparison with the ViT on the same sites, and "
            "its intervals, cannot be recomputed")


class TestTheAppSaysWhichReplacementItsFusionUses:
    def test_the_note_is_on_the_result(self):
        from src.inference.checkpoint import ModelBundle
        from src.inference.explain import explain_patch
        from src.models.vit3d import ViT3D
        from src.train.targets import TargetSpec

        model = ViT3D(num_classes=3, img_size=16, stem_channels=8, embed_dim=16,
                      patch_size=4, depth=1, num_heads=2).eval()
        spec = TargetSpec(binary=["needs_implant"],
                          millimetres=["available_height_mm", "ridge_width_mm"],
                          mean=np.array([15.0, 8.0]), std=np.array([5.0, 3.0]))
        bundle = ModelBundle(model=model, device=torch.device("cpu"), spec=spec,
                             names=spec.names, architecture={"img_size": 16},
                             architecture_source="test")
        volume = torch.randn(1, 1, 16, 16, 16)
        out = explain_patch(bundle, volume, 1, [0.0, 0.0, 0.0],
                            {"ig_steps": 4, "shap_samples": 4, "fusion_steps": 4},
                            force_ensemble=True)
        assert any("blurred copy of the patch, not the training mean" in n for n in out["notes"])
