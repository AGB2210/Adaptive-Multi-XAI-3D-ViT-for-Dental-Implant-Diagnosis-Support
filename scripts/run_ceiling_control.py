"""The achievable-ceiling control: what enrichment could a perfect method reach?

    python scripts/run_ceiling_control.py --config configs/sites.yaml

WHY EVERY LOCALISATION NUMBER NEEDS THIS.

`run_localization.py` reports each method's enrichment on the inferior alveolar
canal. On its own that number is unreadable, because enrichment is bounded by
the method's own output resolution and nothing in the table says where that
bound is.

A token here spans `patch_size` 4 x the conv stem's stride 2 = 8 input voxels =
2.4 mm. The canal is 0.94 tokens across. A method that places mass at token
granularity therefore CANNOT concentrate inside it, however faithful it is. So a
low enrichment has two possible causes and the table cannot separate them:

    the method failed          <- a finding
    the resolution forbade it  <- not a finding

This control separates them. It plants a tube of the canal's own cross section in
synthetic data where the answer is known exactly, trains until the model has
clearly learned it, and measures what each method actually achieves. That number
is the denominator; the division is done from the rows, not here.

MEASURED THE SAME WAY AS THE REAL CANAL. The ceiling is only a denominator if it
is measured exactly as `run_localization.py` measures the canal: the same
ensemble from `build_ensemble(**ensemble_options(cfg))` (Integrated Gradients
256 steps from a blurred copy of the input, GradientSHAP 200 samples from 16
training volumes), the same output (`available_height_mm`), the same `topk`.
So the script takes no option but `--config`, every other setting is a constant
below or comes from the config, and it refuses to run on uncommitted code: the
number has to reproduce from one commit of the public repository.

WHY A TUBE AND NOT THE EXISTING BLOB. The planted sphere is 0.71% of the patch
and the canal 0.478%, which are within 1.5x -- close enough that substituting one
for the other looks harmless. Their shapes are not close: 2.85 tokens across
against 0.94. A ceiling measured on the sphere comes back optimistic and scores
every token-resolution method against a bar it was never allowed to reach.
`tests/test_ceiling_control.py` pins both geometries so the premise is checked
rather than assumed.

WHAT THIS IS NOT. It is not a claim about real anatomy. Synthetic background is
smoother than bone and the planted contrast is clean, so the ceiling is an upper
bound under favourable conditions -- which is the right direction for a
denominator: a method that cannot reach its ceiling here will not do better on
real scans.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.inference.handback import environment  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai import ENSEMBLE_METHODS, build_ensemble  # noqa: E402
from src.xai.localization import localization_scores  # noqa: E402
from src.xai.runner import ensemble_options  # noqa: E402
from tests.synthetic import make_tube_dataset, tube_mask  # noqa: E402

log = get_logger("ceiling")

# Fixed. Not options: a setting that can be passed can be passed by mistake.
N_TRAIN, N_SCORE = 96, 64
EPOCHS, LR, BATCH = 30, 3.0e-4, 8
MIN_AUROC, MAX_HEIGHT_RATIO = 0.85, 0.50
N_BASELINES, TOPK, TARGET = 16, 0.001, 1     # TARGET 1 = available_height_mm
SHAPE = (96, 96, 96)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/sites.yaml")
    return ap.parse_args(argv)


def require_committed_code() -> None:
    """Stop if tracked files differ from HEAD: the run must be one commit."""
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout
    if dirty.strip():
        print(dirty, end="")
        raise SystemExit("uncommitted changes to tracked files: the ceiling must be run "
                         "from a commit. Commit or discard them and re-run.")


def train_until_learned(model, x, y, device, epochs: int, lr: float, batch: int = 8):
    """Fit the planted task. The ceiling is only meaningful once the model has it.

    A model that has not learned the tube has no reason to attribute to it, and
    the resulting enrichment would measure the failure to converge rather than
    the resolution bound this control exists to find.
    """
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    xb_all = torch.from_numpy(x).float()

    # STANDARDISE THE MILLIMETRE COLUMNS. Summing BCE with a RAW mm MSE puts a
    # term of order 100 (targets centred at 18 and 10) beside a term of order
    # 0.7, so the optimiser spends the whole budget on the regression heads and
    # never learns the planted tube -- held-out AUROC 0.651 against a 0.85 gate,
    # with the loss plateaued at ~10. `src/train/targets.py` standardises for
    # exactly this reason and this harness did not, which made the convergence
    # gate look like a hard task rather than an unbalanced objective.
    y = np.asarray(y, dtype=np.float32).copy()
    if y.shape[1] > 1:
        mu = y[:, 1:].mean(axis=0, keepdims=True)
        sd = y[:, 1:].std(axis=0, keepdims=True) + 1e-6
        y[:, 1:] = (y[:, 1:] - mu) / sd
    yb_all = torch.from_numpy(y).float()
    n = len(xb_all)
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb, yb = xb_all[idx].to(device), yb_all[idx].to(device)
            out = model(xb)
            # Binary column with BCE, millimetre columns with a plain MSE. This
            # is a convergence harness, not the training loop -- it deliberately
            # does not reuse Trainer, whose standardiser and skill metric would
            # add machinery this control does not need.
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                out[:, 0], yb[:, 0])
            if out.shape[1] > 1:
                loss = loss + torch.nn.functional.mse_loss(out[:, 1:], yb[:, 1:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(idx)
        log.info("  epoch %2d  loss %.4f", epoch, total / n)
    model.eval()
    return model


def gate_values(out: np.ndarray, ys: np.ndarray, y_train: np.ndarray) -> tuple[float, float]:
    """Held-out AUROC of output 0, and output 1's MAE over the MAE of the median.

    Heights are standardised with the TRAINING mean and SD, as
    `train_until_learned` does, so output 1 is on the scale it was fitted to and
    the ratio has no units. Below 1 the head beats predicting the median.
    """
    truth = (ys[:, 0] > 0.5).astype(int)
    if truth.min() == truth.max():
        raise SystemExit("every scoring case has the same label -- the gate cannot be computed")
    pos, neg = out[truth == 1, 0], out[truth == 0, 0]
    auroc = float((pos[:, None] > neg[None, :]).mean()
                  + 0.5 * (pos[:, None] == neg[None, :]).mean())

    mu, sd = y_train[:, 1].mean(), y_train[:, 1].std() + 1e-6
    h = (ys[:, 1] - mu) / sd
    ratio = float(np.abs(out[:, 1] - h).mean() / np.abs(h - np.median(h)).mean())
    return auroc, ratio


def build_methods(model, device, cfg, x: np.ndarray):
    """Baselines drawn as `training_baselines` draws them, ensemble as `run_localization.py`."""
    idx = np.random.default_rng(cfg.seed).choice(N_TRAIN, size=N_BASELINES, replace=False)
    baselines = torch.from_numpy(x[idx]).float().to(device)
    mean_volume = baselines.mean(dim=0, keepdim=True)
    return build_ensemble(model, device, names=ENSEMBLE_METHODS,
                          mean_volume=mean_volume, baselines=baselines,
                          **ensemble_options(cfg))


def main(argv=None) -> None:
    args = parse_args(argv)
    require_committed_code()
    cfg = load_config(args.config)
    set_seed(cfg.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = environment(REPO)
    opts = ensemble_options(cfg)
    ig_steps = opts["integrated_gradients"]["steps"]
    shap_samples = opts["gradient_shap"]["n_samples"]

    x, y = make_tube_dataset(N_TRAIN, seed=0, shape=SHAPE)
    xs, ys = make_tube_dataset(N_SCORE, seed=90_000, shape=SHAPE)
    n_train_tube, n_score_tube = int((y[:, 0] > 0.5).sum()), int((ys[:, 0] > 0.5).sum())
    tube_fraction = float(tube_mask(np.array([1]), shape=SHAPE).mean())

    log.info("command: %s", " ".join([Path(sys.executable).name, *sys.argv]))
    log.info("VERSION %s | git commit %s", env["code_version"], env["git_commit"])
    log.info("python %s | torch %s | GPU %s | device %s",
             env["python"], env["torch"], env["gpu"], device)
    log.info("IG: %d steps | GradientSHAP: %d samples", ig_steps, shap_samples)
    log.info("%d of %d training cases and %d of %d scoring cases have a tube",
             n_train_tube, N_TRAIN, n_score_tube, N_SCORE)
    log.info("tube fraction of the patch: %.4f%%", 100 * tube_fraction)

    model = build_model(cfg.model, img_size=SHAPE[0]).to(device)
    log.info("%s: %.2fM params", cfg.model.name,
             sum(p.numel() for p in model.parameters()) / 1e6)
    train_until_learned(model, x, y, device, EPOCHS, LR, batch=BATCH)
    model.eval()

    # REFUSE TO REPORT A CEILING FROM A MODEL THAT HAS NOT LEARNED THE TUBE.
    # Attribution explains what a model uses; a model that ignores the planted
    # signal has no reason to attribute to it, and its enrichment would measure
    # failure to converge -- then be used as the denominator under every
    # localisation figure. Checked on all 64 scoring cases, before attribution.
    with torch.no_grad():
        out = torch.cat([model(torch.from_numpy(xs[s:s + BATCH]).float().to(device)).cpu()
                         for s in range(0, N_SCORE, BATCH)]).numpy()
    auroc, ratio = gate_values(out, ys, y)
    log.info("gate: held-out AUROC %.4f (need >= %.2f) | height MAE ratio %.4f (need <= %.2f)",
             auroc, MIN_AUROC, ratio, MAX_HEIGHT_RATIO)
    if auroc < MIN_AUROC or ratio > MAX_HEIGHT_RATIO:
        raise SystemExit(f"gate failed: held-out AUROC {auroc:.4f}, height MAE ratio "
                         f"{ratio:.4f}. No ceiling is reported from a model that has not "
                         f"learned the task.")

    methods = build_methods(model, device, cfg, x)
    meta = {
        "ig_steps": ig_steps, "shap_samples": shap_samples, "ig_reference": "blur",
        "shap_baselines": N_BASELINES, "target": "available_height_mm",
        "target_index": TARGET, "topk": TOPK, "n_train": N_TRAIN, "n_score": N_SCORE,
        "n_scored": n_score_tube, "epochs": EPOCHS, "lr": LR, "seed": cfg.seed,
        "heldout_auroc": auroc, "height_mae_ratio": ratio,
        "code_version": env["code_version"], "git_commit": env["git_commit"],
    }

    rows = []
    for i in range(N_SCORE):
        present = (ys[i, 0] > 0.5).astype(np.int64).reshape(1)
        if not present.any():
            continue                                   # no tube: not scored
        mask = tube_mask(present, shape=SHAPE)
        volume = torch.from_numpy(xs[i]).float().unsqueeze(0).to(device)   # (1, 1, 96, 96, 96)
        for name, method in methods.items():
            saliency = method.attribute(volume, TARGET)                    # (96, 96, 96)
            scores = localization_scores(saliency, mask, k_fraction=TOPK)
            rows.append(case_row(scores, i, name, method, meta))
        log.info("  scored case %d", i)

    df = pd.DataFrame(rows)
    out_csv = artifacts_dir(cfg) / "ceiling_control.csv"
    df.to_csv(out_csv, index=False)
    log.info("wrote %s", out_csv)

    agg = df.groupby("method", sort=False).agg(
        cases=("case", "nunique"),
        median_enrichment=("enrichment", "median"),
        pointing_rate=("pointing_hit", "mean"),
    )
    log.info("per method:\n%s", agg.round(4).to_string())


def case_row(scores: dict, case: int, name: str, method, meta: dict) -> dict:
    """One CSV row: the scores, which case and method, and every setting."""
    row = {**scores, "case": case, "method": name, **meta}
    if name == "integrated_gradients":
        row["completeness_error"] = method.last_completeness_error
    return row


if __name__ == "__main__":
    main()
