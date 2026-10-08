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
