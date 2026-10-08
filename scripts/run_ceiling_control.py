"""The achievable-ceiling control: what enrichment could a perfect method reach?

    python scripts/run_ceiling_control.py --config configs/sites.yaml

WHY EVERY LOCALISATION NUMBER NEEDS THIS.

`run_localization.py` reports that Integrated Gradients reaches 2.61x chance on
the inferior alveolar canal and attention rollout 1.10x. Those are the numbers
the paper's negative result rests on, and on their own they are unreadable,
because enrichment is bounded by the method's own output resolution and nothing
in the table says where that bound is.

A token here spans `patch_size` 4 x the conv stem's stride 2 = 8 input voxels =
2.4 mm. The canal is 0.94 tokens across. A method that places mass at token
granularity therefore CANNOT concentrate inside it, however faithful it is. So a
low enrichment has two possible causes and the table cannot separate them:

    the method failed          <- a finding
    the resolution forbade it  <- not a finding

This control separates them. It plants a tube of the canal's own cross section in
synthetic data where the answer is known exactly, trains until the model has
clearly learned it, and measures what each method actually achieves. That number
is the denominator: a method scoring 2.0x against a ceiling of 2.2x is doing
nearly all it can, and the same 2.0x against a ceiling of 40x is failing.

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model  # noqa: E402
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai import build_method  # noqa: E402
from src.xai.base import make_baseline  # noqa: E402
from src.xai.localization import localization_scores  # noqa: E402
from tests.synthetic import make_tube_dataset, tube_mask  # noqa: E402

log = get_logger("ceiling")

METHODS = ("attention_rollout", "gradcam", "integrated_gradients", "gradient_shap")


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sites.yaml")
    ap.add_argument("--n-train", dest="n_train", type=int, default=96)
    ap.add_argument("--n-score", dest="n_score", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--ig-steps", dest="ig_steps", type=int, default=64)
    ap.add_argument("--shap-samples", dest="shap_samples", type=int, default=32)
    ap.add_argument("--min-auroc", dest="min_auroc", type=float, default=0.85,
                    help="refuse to report a ceiling unless the model has learned "
                         "the planted tube this well on held-out cases")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = int(getattr(cfg.model, "img_size", 96))
    shape = (size, size, size)

    log.info("planting tubes at the canal's cross section, %s, device=%s", shape, device)
    x, y = make_tube_dataset(args.n_train, seed=0, shape=shape)
    n_out = y.shape[1]
    cfg.model.num_classes = n_out
    model = build_model(cfg.model, img_size=size).to(device)
    log.info("%s: %.1fM params, %d heads",
             cfg.model.name, sum(p.numel() for p in model.parameters()) / 1e6, n_out)

    train_until_learned(model, x, y, device, args.epochs, args.lr)

    # Score on cases the model was not fitted on. A ceiling measured on training
    # cases would be an upper bound on memorisation, not on attribution.
    xs, ys = make_tube_dataset(args.n_score, seed=90_000, shape=shape)

    # REFUSE TO REPORT A CEILING FROM A MODEL THAT HAS NOT LEARNED THE TUBE.
    #
    # Attribution explains what a model uses. A model that has not learned the
    # planted signal has no reason to attribute to it, so its enrichment
    # measures failure to converge and NOT the resolution bound this control
    # exists to establish. That number would then be used as the denominator
    # under every localisation figure in the paper.
    #
    # The tell is unmistakable and was seen on the first smoke run: with two
    # epochs, three of four methods came back BELOW chance and the resulting
    # "share of ceiling" exceeded 100%, which is impossible by construction.
    # Reported without this gate it would have looked like a result.
    with torch.no_grad():
        probe = model(torch.from_numpy(xs).float().to(device))[:, 0].cpu().numpy()
    truth = (ys[:, 0] > 0.5).astype(int)
    if truth.min() == truth.max():
        raise SystemExit("every scoring case has the same label -- raise --n-score")
    pos, neg = probe[truth == 1], probe[truth == 0]
    auroc = float((pos[:, None] > neg[None, :]).mean()
                  + 0.5 * (pos[:, None] == neg[None, :]).mean())
    log.info("held-out AUROC on the planted tube: %.3f", auroc)
    if auroc < args.min_auroc:
        raise SystemExit(
            f"model has not learned the planted tube (held-out AUROC {auroc:.3f} "
            f"< {args.min_auroc}). A ceiling measured now would describe a model "
            f"that ignores the signal, and it would become the denominator for "
            f"every localisation figure. Raise --epochs or --n-train and re-run."
        )
    opts = {
        "integrated_gradients": {"steps": args.ig_steps, "batch_size": 4},
        "gradient_shap": {"n_samples": args.shap_samples, "batch_size": 4},
    }

    rows = []
    for i in range(args.n_score):
        present = (ys[i, 0] > 0.5).astype(np.int64).reshape(1)
        if not present.any():
            continue                      # no tube planted: nothing to score against
        mask = tube_mask(present, shape=shape)
        volume = torch.from_numpy(xs[i]).float().unsqueeze(0).to(device)
        baseline = make_baseline(volume, "blur")

        for name in args.methods:
            method = build_method(name, model, device, **opts.get(name, {}))
            try:
                saliency = method.attribute(volume, target_label=0, baseline=baseline)
            except TypeError:
                saliency = method.attribute(volume, target_label=0)
            s = localization_scores(saliency.squeeze(), mask)
            s.update({"case": i, "method": name})
            rows.append(s)
        if (i + 1) % 8 == 0:
            log.info("  scored %d/%d", i + 1, args.n_score)

    if not rows:
        raise SystemExit("no case had a planted tube -- nothing to score")

    df = pd.DataFrame(rows)
    out = artifacts_dir(cfg) / "ceiling_control.csv"
    df.to_csv(out, index=False)

    agg = df.groupby("method").agg(
        cases=("case", "nunique"),
        ceiling_enrichment=("enrichment", "median"),
        pointing_rate=("pointing_hit", "mean"),
        mask_fraction=("mask_fraction", "median"),
    ).sort_values("ceiling_enrichment", ascending=False)

    print("\n" + "=" * 78)
    print("ACHIEVABLE-CEILING CONTROL -- planted tube at the canal's cross section")
    print("=" * 78)
    print(f"tube is {100 * df.mask_fraction.median():.4f}% of the patch; "
          f"the real canal is 0.478%")
    print("enrichment 1.0 = chance. This is what each method reaches when the")
    print("answer is known exactly and the model has learned it.")
    print()
    print(agg.round(4).to_string())

    # The measured table this is a denominator for.
    # v3.4.0, run_localization on fold 0 AFTER the 7.2 mm mask-alignment fix.
    # The previous values here (IG 2.6083, gradcam 2.2176, gshap 2.0269,
    # rollout 1.1016) were measured against masks cut 7.2 mm from the model's
    # input and are withdrawn -- their ordering was not merely stale, it was
    # reversed.
    measured = {"gradcam": 1.9154, "attention_rollout": 1.5951,
                "integrated_gradients": 1.4523, "gradient_shap": 0.6860}
    print()
    print("AGAINST THE REAL CANAL (fold 0, run_localization)")
    print("  method                 measured   ceiling   share of ceiling")
    for name, row in agg.iterrows():
        m = measured.get(name)
        if m is None:
            continue
        share = m / row.ceiling_enrichment if row.ceiling_enrichment > 0 else float("nan")
        flag = "  <- IMPOSSIBLE, the ceiling is not valid" if share > 1.05 else ""
        print(f"  {name:<22} {m:8.3f}  {row.ceiling_enrichment:8.3f}   {share:6.1%}{flag}")
    print()
    print("  A method near 100% of its ceiling is doing all its resolution allows;")
    print("  the shortfall is the part that is a finding about the method.")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
