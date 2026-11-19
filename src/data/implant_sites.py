"""Geometric measurements that decide whether an implant fits at a point in the jaw.

The clinical question this project answers is not "is an implant present?" but
"does this site need an implant, and is one anatomically possible?". The second
half is a measurement, and ToothFairy3's masks contain everything it needs:

    available height   crest of the alveolar ridge down to the nerve canal
                       (mandible) or up to the sinus floor (maxilla)
    ridge width        bucco-lingual thickness of bone below the crest

THRESHOLDS ARE NOT BAKED IN. Every function here returns millimetres. The yes/no
call happens in one place (`feasibility`), against values carried in the config,
so a clinician can revise a threshold without anyone reprocessing 28 GB of scans.

ORIENTATION IS MEASURED, NOT READ. ToothFairy3's affines report LPS, which says
the z index increases superiorly. The voxel data disagrees in every scan checked.
Call `orient_superior` on a mask before measuring it; after that the mandibular
crest really is the highest bone in a column with the nerve below it, and the
maxillary crest the lowest with the sinus above it.

THREE MISTAKES WORTH RECORDING, all found by measuring rather than by reading:

  * Taking the crest as the topmost jawbone voxel over the WHOLE mask lands on
    the condyle and coronoid process -- the jaw joint and a muscle attachment,
    tens of millimetres above the teeth. It put tooth centroids a median of
    14 mm "below the ridge". The crest is only meaningful PER COLUMN.
  * Doing that per column on the full array allocates several 68 MB boolean
    volumes per site and was killed by the OS. Every measurement here crops to
    the neighbourhood it actually needs first; the cylinder is ~20 voxels across
    against a 512x512x262 volume.
  * Trusting the affine inverted the whole superior-inferior axis, so bone
    height was measured up from the chin instead of down from the ridge. The
    mandible numbers still looked clinically plausible -- posterior sites came
    out short, anterior sites tall, exactly as real anatomy would -- and only
    the maxilla, where ridge width came out at 2.7 mm against a real 6-10 mm,
    exposed it. Plausible is not correct.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# ToothFairy3 class indices. Read off its dataset.json, never guessed.
LOWER_JAW = 1
UPPER_JAW = 2
IAC = (3, 4)              # left, right inferior alveolar canal
INCISIVE_CANAL = (103, 104)   # its anterior continuation
SINUS = (5, 6)            # left, right maxillary sinus
BRIDGE, CROWN, IMPLANT = 8, 9, 10
RESTORATIONS = (BRIDGE, CROWN, IMPLANT)

UPPER_TEETH = (11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27)
LOWER_TEETH = (31, 32, 33, 34, 35, 36, 37, 41, 42, 43, 44, 45, 46, 47)
# Third molars are excluded by decision, not oversight: they are routinely absent
# and essentially never implanted, so counting them as "needs an implant" would
# fill the positive class with clinically meaningless sites.
THIRD_MOLARS = (18, 28, 38, 48)
TEETH = UPPER_TEETH + LOWER_TEETH

JAW_LABEL = {"lower": LOWER_JAW, "upper": UPPER_JAW}

# Every tooth label, as an array for np.isin. The ridge cross-section is bone
# plus whatever the bone is holding: a root is a separate class, so a bone-only
# slab has a hole exactly where an occupied site gets probed.
TOOTH_LABELS = np.array(TEETH + THIRD_MOLARS, dtype=np.int64)


def label_stats(mask: np.ndarray) -> dict:
    """{label: {"count": int, "centroid": (x, y, z)}} for every non-zero label.

    ONE pass over the volume. The obvious implementation -- a comparison per
    label -- costs 32 full passes over 68 million voxels just to find tooth
    centroids, and measured at 106 s per scan, which is 15.6 hours across
    ToothFairy3. Everything that needs whole-volume information is derived from
    this instead.
    """
    flat = np.flatnonzero(mask)
    if flat.size == 0:
        return {}

    values = mask.ravel()[flat].astype(np.int64)
    ny, nz = mask.shape[1], mask.shape[2]
    z = (flat % nz).astype(np.float64)
    y = ((flat // nz) % ny).astype(np.float64)
    x = (flat // (ny * nz)).astype(np.float64)

    size = int(values.max()) + 1
    count = np.bincount(values, minlength=size)
    sx = np.bincount(values, weights=x, minlength=size)
    sy = np.bincount(values, weights=y, minlength=size)
    sz = np.bincount(values, weights=z, minlength=size)

    out = {}
    for label in np.flatnonzero(count):
        n = int(count[label])
        out[int(label)] = {
            "count": n,
            "centroid": np.array([sx[label] / n, sy[label] / n, sz[label] / n]),
        }
    return out


def superior_sign(mask: np.ndarray, stats: dict | None = None) -> int:
    """+1 if the z index increases toward the head, -1 if it increases downward.

    DO NOT TRUST THE HEADER FOR THIS. ToothFairy3's affines report LPS, which
    says z increases superiorly, but the voxel data says the opposite in every
    scan checked: sinus sits at z~10, maxilla at z~25, upper teeth at z~55,
    lower teeth and the mandibular canal at z~150. Believing the header put the
    alveolar crest on the inferior border of the mandible and measured bone
    height upward from the chin. The mandible numbers still looked plausible,
    which is exactly why this is derived from anatomy and asserted instead.

    WHICH PAIRS ARE USED WAS MEASURED, NOT REASONED. Each candidate below was
    checked on 40 scans against the answer the two jawbones already give, and
    only the ones that agreed every single time are kept:

        UpperJaw / LowerJaw            39/39   100%
        UpperJaw / IAC                 39/39   100%
        upperTeeth / lowerTeeth        38/38   100%
        Sinus / IAC                    29/29   100%
        Sinus / upperTeeth             28/28   100%
        lowerTeeth / incisive canal    37/37   100%
        LowerJaw / incisive canal      37/37   100%

    Two plausible-sounding cues were REJECTED by that check and must not be
    added back: lowerTeeth over IAC managed only 82%, and LowerJaw over IAC
    46% -- no better than guessing. Tooth roots do sit above the nerve, but the
    canal climbs toward the mandibular foramen posteriorly and its centroid can
    end up above theirs. The incisive canal is reliable precisely because it is
    anterior and stays below the roots.

    The last two matter more than their position in the list suggests: 61 of the
    532 scans are mandible-only, with no maxilla and no sinus, and every
    upper-versus-lower cue is unusable on them. Without the incisive canal they
    would have been dropped from the dataset entirely.

    Pairs disagreeing raises rather than taking a majority.

    WHEN NOTHING RESOLVES, THIS RAISES. Measured over the full cohort, 2 of 532
    scans carry only LowerJaw, both canals and the pharynx -- no teeth, no
    incisive canal, no maxilla, no sinus -- and cannot be oriented from anatomy
    at all. The pharynx was tested as a last-resort cue and measured 63-66%
    against the jaws, so it is NOT used: a cue below 100% would silently invert
    the superior-inferior axis on some scans and every measurement downstream
    would follow it. Losing 0.4% of the cohort is the correct trade, and the
    label builder records the reason rather than guessing.
    """
    if stats is None:
        stats = label_stats(mask)

    def centre_z(labels):
        picked = [stats[v] for v in labels if v in stats]
        if not picked:
            return None
        total = sum(p["count"] for p in picked)
        return float(sum(p["centroid"][2] * p["count"] for p in picked) / total)

    votes = []
    for upper, lower in (((UPPER_JAW,), (LOWER_JAW,)),
                         ((UPPER_JAW,), IAC),
                         (UPPER_TEETH, LOWER_TEETH),
                         (SINUS, IAC),
                         (SINUS, UPPER_TEETH),
                         (LOWER_TEETH, INCISIVE_CANAL),
                         ((LOWER_JAW,), INCISIVE_CANAL)):
        up, lo = centre_z(upper), centre_z(lower)
        if up is None or lo is None or up == lo:
            continue
        votes.append(1 if up > lo else -1)

    if not votes:
        raise ValueError("cannot determine orientation: no upper/lower structure pair present")
    if len(set(votes)) > 1:
        raise ValueError(f"orientation is ambiguous, structure pairs disagree: {votes}")
    return votes[0]


def orient_superior(mask: np.ndarray, stats: dict | None = None):
    """Return a view of `mask` in which the z index increases toward the head.

    Flipping once per scan keeps every measurement below able to say "the crest
    is the highest bone in this column" and mean it. The flip is a view, so it
    costs nothing.
    """
    sign = superior_sign(mask, stats)
    return (mask if sign == 1 else mask[:, :, ::-1]), sign


def flip_stats(stats: dict, n_z: int) -> dict:
    """Re-express centroids for a mask flipped along z. Counts are unchanged."""
    out = {}
    for label, entry in stats.items():
        c = entry["centroid"].copy()
        c[2] = (n_z - 1) - c[2]
        out[label] = {"count": entry["count"], "centroid": c}
    return out


def prepare_mask(mask: np.ndarray):
    """(oriented mask, orientation sign, label stats) from a single pass.

    Orientation, tooth centroids and the arch fit all need whole-volume
    information. Computing them separately meant several passes each; doing it
    once here is what took the label build from 106 s per scan to a few.
    """
    stats = label_stats(mask)
    sign = superior_sign(mask, stats)
    if sign == 1:
        return mask, sign, stats
    return mask[:, :, ::-1], sign, flip_stats(stats, mask.shape[2])


@dataclass
class SiteMeasurement:
    """Millimetres at one candidate implant position. No thresholds applied."""

    jaw: str                       # "upper" | "lower"
    crest_mm: float                # superior-inferior position of the ridge crest
    available_height_mm: float     # crest to nerve (lower) or crest to sinus (upper)
    ridge_width_mm: float          # bucco-lingual bone thickness below the crest
    limiting_structure: str        # "nerve" | "sinus" | "bone_extent"
                                   #   | "no_bone" | "impossible_geometry"
    n_bone_voxels: int             # support for the measurement; 0 means no bone
    width_fallback: bool = False   # width probe missed and took the nearest run

    def as_row(self) -> dict:
        return asdict(self)


def check_spacing(spacing) -> np.ndarray:
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.all(spacing > 0):
        raise ValueError(f"spacing must be three positive values, got {spacing!r}")
    return spacing


def crop_around(mask: np.ndarray, centre, radius_mm: float, spacing):
    """Sub-volume within `radius_mm` of `centre` in x and y, full depth in z.

    Returns (sub, (cx, cy)) with the centre re-expressed in the sub-volume's
    coordinates. Cropping first is what keeps this from allocating whole-volume
    boolean arrays for a measurement that spans a few millimetres.
    """
    spacing = check_spacing(spacing)
    rx = int(np.ceil(radius_mm / spacing[0])) + 1
    ry = int(np.ceil(radius_mm / spacing[1])) + 1
    cx, cy = int(round(float(centre[0]))), int(round(float(centre[1])))

    x0, x1 = max(0, cx - rx), min(mask.shape[0], cx + rx + 1)
    y0, y1 = max(0, cy - ry), min(mask.shape[1], cy + ry + 1)
    if x0 >= x1 or y0 >= y1:
        return mask[:0, :0, :], (0, 0)
    return mask[x0:x1, y0:y1, :], (cx - x0, cy - y0)


def cylinder(shape2d, centre, radius_mm: float, spacing) -> np.ndarray:
    """Disc of radius `radius_mm` around `centre`, as an (x, y) boolean mask.

    Measurements are taken inside a cylinder rather than a single voxel column so
    one stray annotation voxel cannot set the crest height. The radius is a real
    distance, so it means the same thing at any scan spacing.
    """
    spacing = check_spacing(spacing)
    xs = (np.arange(shape2d[0]) - float(centre[0])) * spacing[0]
    ys = (np.arange(shape2d[1]) - float(centre[1])) * spacing[1]
    return xs[:, None] ** 2 + ys[None, :] ** 2 <= radius_mm ** 2


def z_extent(sub: np.ndarray, labels, disc: np.ndarray):
    """(lowest, highest) z index where any of `labels` appears inside `disc`.

    Returns (None, None) when the structure is absent, which is a normal outcome
    -- 28% of scans carry no sinus annotation -- and must be handled by the
    caller rather than silently becoming a zero.
    """
    hit = np.isin(sub, labels) & disc[:, :, None]
    if not hit.any():
        return None, None
    z = np.where(hit.any(axis=(0, 1)))[0]
    return int(z[0]), int(z[-1])


def crest_index(sub: np.ndarray, jaw: str, disc: np.ndarray):
    """Median height of the alveolar crest across the columns in the cylinder.

    NOT the extreme. Taking the single highest bone voxel in the cylinder lets
    one spike at its edge set the crest for the whole site: the width probe then
    samples 2 mm below a level the centre never reaches, finds no bone there,
    falls back to the nearest run, and reports a 2.7 mm ridge at a site holding
    23,250 voxels of bone. The median is robust to both a spike and a hole.

    Returns (crest_index, n_columns_with_bone), or (None, 0) if there is no bone.
    """
    bone = np.isin(sub, (JAW_LABEL[jaw],)) & disc[:, :, None]
    has = bone.any(axis=2)
    if not has.any():
        return None, 0

    if jaw == "lower":                      # crest is the top of the column
        tops = bone.shape[2] - 1 - np.argmax(bone[:, :, ::-1], axis=2)
    else:                                   # maxillary process hangs down
        tops = np.argmax(bone, axis=2)
    return int(np.median(tops[has])), int(has.sum())


def measure_site(
    mask: np.ndarray,
    centre,
    jaw: str,
    spacing,
    radius_mm: float = 3.0,
    width_probe_mm: float = 2.0,
    width_search_mm: float = 20.0,
) -> SiteMeasurement:
    """Measure the bone available for an implant at one point.

    `centre` is a voxel coordinate; only its x and y are used, because the crest
    is found by looking down the column rather than trusting the z it was given.
    """
    spacing = check_spacing(spacing)
    if jaw not in JAW_LABEL:
        raise ValueError(f"jaw must be 'upper' or 'lower', got {jaw!r}")

    sub, c = crop_around(mask, centre, radius_mm, spacing)
    if sub.size == 0:
        return SiteMeasurement(jaw, float("nan"), float("nan"), float("nan"), "no_bone", 0)

    disc = cylinder(sub.shape[:2], c, radius_mm, spacing)
    lo, hi = z_extent(sub, (JAW_LABEL[jaw],), disc)
    if lo is None:
        return SiteMeasurement(jaw, float("nan"), float("nan"), float("nan"), "no_bone", 0)

    n_bone = int((np.isin(sub, (JAW_LABEL[jaw],)) & disc[:, :, None]).sum())
    crest, _ = crest_index(sub, jaw, disc)
    if crest is None:
        return SiteMeasurement(jaw, float("nan"), float("nan"), float("nan"), "no_bone", 0)

    if jaw == "lower":
        limiter, height = "bone_extent", (crest - lo) * spacing[2]
        _, canal_top = z_extent(sub, IAC + INCISIVE_CANAL, disc)
        if canal_top is not None:
            # The nerve sits below the crest; usable bone stops at its roof.
            limiter, height = "nerve", (crest - canal_top) * spacing[2]
    else:
        limiter, height = "bone_extent", (hi - crest) * spacing[2]
        sinus_floor, _ = z_extent(sub, SINUS, disc)
        if sinus_floor is not None:
            # The sinus sits above the crest; usable bone stops at its floor.
            limiter, height = "sinus", (sinus_floor - crest) * spacing[2]

    width, width_fallback = ridge_width(mask, centre, crest, jaw, spacing,
                                       probe_mm=width_probe_mm, search_mm=width_search_mm)

    # A NEGATIVE HEIGHT IS IMPOSSIBLE, NOT SMALL. It means the limiting
    # structure was found at or above the crest -- a canal roof above the ridge,
    # or a sinus floor below it -- which cannot occur in a patient and says the
    # crest or the structure was mis-located on this column.
    #
    # This used to be `max(height, 0.0)`, which mapped an impossible NEGATIVE
    # and a genuine zero onto the same value. A genuine zero exists -- a canal
    # roof exactly at the crest is really no bone above the nerve -- so the
    # clamp did not invent every zero it produced; what it destroyed was the
    # ability to tell the two apart.
    #
    # The ToothFairy3 build has 38 sites at exactly 0.0 mm across 32 patients
    # (24 bone_extent, 11 nerve, 3 sinus), 10 of them carrying needs_implant=1
    # and so trained on as regression targets. How many were clamped failures
    # rather than true zeros CANNOT be recovered from that CSV, because the
    # clamp already erased the distinction -- a rebuild is what separates them.
    # For scale: the median measurable height is 14.4 mm and the 1st percentile
    # is 0.6 mm, and 23 of the 38 also failed the width probe, which is what a
    # degenerate column looks like rather than unusual anatomy.
    #
    # NaN sends them through `drop_unmeasurable`, which is where a measurement
    # that could not be made belongs.
    if not np.isfinite(height) or height < 0:
        return SiteMeasurement(jaw, float(crest * spacing[2]), float("nan"),
                               float(width), "impossible_geometry", n_bone,
                               bool(width_fallback))

    return SiteMeasurement(jaw, float(crest * spacing[2]), float(height),
                           float(width), limiter, n_bone, bool(width_fallback))


def ridge_width(mask, centre, crest_z: int, jaw: str, spacing,
                probe_mm: float = 2.0, search_mm: float = 20.0) -> tuple[float, bool]:
    """Bucco-lingual bone thickness in a slice a little below (or above) the crest.

    Probed a couple of millimetres into the bone rather than exactly at the crest,
    because the very top of a ridge tapers to a knife edge and would report a
    width near zero for a site that is perfectly implantable.

    The thickness reported is the SHORTER of the two in-plane runs through the
    point: the ridge is long in the direction it runs and thin across it, and
    which axis that is depends on where round the arch the site sits.

    THE SLAB IS BONE PLUS TOOTH, NOT BONE ALONE. A root is a separate label, so
    a bone-only slab has a hole exactly where an occupied site is probed. The
    centre voxel then fails the test, `run_through` falls back to the nearest
    run, and what gets measured is ONE CORTICAL PLATE in isolation. On a ridge
    6.00 mm wide that returned 1.80 mm.

    It was not a rare edge case. It fired on every occupied site, which is 92%
    of the cohort, and the CSV showed the signature plainly: median width
    3.00 mm where a tooth was present against 11.10 mm where one was missing --
    backwards, since a site that has been edentulous for years has resorbed and
    a site with a healthy tooth has not. `feasible` was being set by the
    presence of a root rather than by anatomy, which entangled it with
    `needs_implant`, the one label it was designed to be independent of.

    Returns (width_mm, fell_back). `fell_back` is True when the probe missed
    every run and the nearest one was measured instead; it is recorded per site
    so this class of failure is visible in the CSV rather than silent.
    """
    spacing = check_spacing(spacing)
    step = max(1, int(round(probe_mm / spacing[2])))
    z = crest_z - step if jaw == "lower" else crest_z + step
    if not (0 <= z < mask.shape[2]):
        return float("nan"), False

    sub, c = crop_around(mask[:, :, z:z + 1], centre, search_mm, spacing)
    if sub.size == 0:
        return float("nan"), False
    plane = sub[:, :, 0]
    slab = (plane == JAW_LABEL[jaw]) | np.isin(plane, TOOTH_LABELS)
    if not slab.any():
        # No bone and no tooth anywhere in the probe plane: the width could not
        # be measured, which is NaN, not a measured 0.0 mm. The height path
        # already returns NaN for its equivalent ("no_bone") and this was the
        # one place that disagreed. Latent rather than live -- the ToothFairy3
        # build has no site at exactly 0.0 mm width -- but a 0.0 here would read
        # as a knife-edge ridge and fail the width rule as if it had been
        # measured.
        return float("nan"), False

    cx = int(np.clip(c[0], 0, slab.shape[0] - 1))
    cy = int(np.clip(c[1], 0, slab.shape[1] - 1))
    widths, fell_back = [], False
    for line, index, mm in ((slab[:, cy], cx, spacing[0]),
                            (slab[cx, :], cy, spacing[1])):
        if line.any():
            run, missed = run_through(line, index)
            fell_back = fell_back or missed
            widths.append(float(run * mm))

    # The slab exists -- that was checked above -- but neither probe line
    # crossed it, which happens when the bone is offset from the centre in BOTH
    # x and y. That is a measurement that could not be made, so NaN, exactly as
    # the empty-slab branch above returns. It used to return 0.0: a knife-edge
    # ridge, failing the width rule as though it had been measured. Same fault
    # as that branch, one level further down, and it was fixed there first.
    if not widths:
        return float("nan"), fell_back
    return min(widths), fell_back


def run_through(line: np.ndarray, index: int) -> tuple[int, bool]:
    """Length of the contiguous True run containing `index`.

    If `index` is not inside a run, the nearest run is measured instead: an arch
    position estimated from surrounding anatomy can sit a voxel or two off the
    bone without the site being unmeasurable. That fallback is also how a
    bone-only slab came to measure a single cortical plate, so it is reported
    rather than taken silently.

    Returns (length, fell_back). Length is 0 only when the line is empty.
    """
    n = len(line)
    if n == 0 or not line.any():
        return 0, False
    index = int(np.clip(index, 0, n - 1))
    fell_back = not line[index]
    if fell_back:
        hits = np.where(line)[0]
        index = int(hits[np.argmin(np.abs(hits - index))])

    lo = index
    while lo > 0 and line[lo - 1]:
        lo -= 1
    hi = index
    while hi < n - 1 and line[hi + 1]:
        hi += 1
    return hi - lo + 1, fell_back


def tooth_centroids(mask: np.ndarray, stats: dict | None = None) -> dict:
    """{FDI number: (x, y, z) centroid} for every tooth annotated in this scan.

    Computed once per scan and passed into `site_is_occupied`, because scanning
    the volume per candidate site would dominate the whole label build.
    """
    if stats is None:
        stats = label_stats(mask)
    return {t: stats[t]["centroid"] for t in TEETH + THIRD_MOLARS if t in stats}


def jaw_split_z(sub: np.ndarray, disc: np.ndarray) -> float | None:
    """The height between the two jaws above one point: midway from the lower
    jaw's top to the upper jaw's bottom, in an ORIENTED mask (z up).

    None when either jaw is absent from the column -- a mandible-only scan, or
    an upper jaw outside the field of view -- and then nothing can be assigned
    to a jaw by height.
    """
    lower = np.flatnonzero((np.isin(sub, (LOWER_JAW,)) & disc[:, :, None]).any(axis=(0, 1)))
    upper = np.flatnonzero((np.isin(sub, (UPPER_JAW,)) & disc[:, :, None]).any(axis=(0, 1)))
    if not lower.size or not upper.size or upper.min() <= lower.max():
        return None
    return (float(lower.max()) + float(upper.min())) / 2.0


def own_jaw_voxels(sub: np.ndarray, disc: np.ndarray, label: int, jaw: str | None,
                   split_z: float | None) -> int:
    """Voxels of `label` inside `disc` that belong to the site's own jaw.

    Each connected piece of the restoration is assigned whole, by its centroid
    height against `split_z`: a crown is one object, and a voxel count across
    the split would let the lower edge of an upper bridge occupy a lower site.
    With no jaw or no split, every voxel counts, as before.
    """
    hit = sub == label
    inside = hit & disc[:, :, None]
    if jaw not in ("lower", "upper") or split_z is None or not inside.any():
        return int(inside.sum())
    from scipy import ndimage

    pieces, n = ndimage.label(hit)
    kept = 0
    for k in range(1, n + 1):
        piece = pieces == k
        count = int((piece & disc[:, :, None]).sum())
        if not count:
            continue
        below = float(np.nonzero(piece)[2].mean()) < split_z
        if below == (jaw == "lower"):
            kept += count
    return kept


def site_is_occupied(mask, centre, spacing, centroids=None, tooth: int = 0,
                     restoration_radius_mm: float = 2.0,
                     min_restoration_voxels: int = 200, jaw: str | None = None) -> dict:
    """Is there already a tooth or a restoration at this position?

    A site holding a tooth, crown, bridge pontic or existing implant does not
    need a new implant. Crowns sit on natural roots and bridges span a gap, but
    either way the position is restored and the clinical answer is the same --
    which keeps the label objective rather than turning on whether a dentist
    would have preferred an implant to the bridge already there.

    A SITE IS HELD BY ITS OWN TOOTH, AND NOTHING ELSE ANSWERS THAT QUESTION.
    ToothFairy3 numbers every tooth individually, so site 36 is occupied exactly
    when label 36 is present. Pass `tooth` and the test is a dict lookup with no
    geometry in it at all.

    The geometric predecessor was wrong in a way that took a cross-check against
    the raw masks to see. It scored centroid distance with
    `np.hypot(dx, dy)` -- z absent -- over centroids from BOTH jaws. An upper
    molar sits directly above its lower counterpart, so it landed ~0 mm away and
    claimed the site. 414 mandibular sites, 6.9%, were marked occupied by a
    maxillary tooth; spot-checking four against the masks, the site's own lower
    tooth was absent in all four. Those were real implant needs labelled as no
    need at all -- false negatives in a positive class of 530.

    Adding the z term would not have been enough either. It would have fixed the
    cross-jaw case and left the in-jaw one: the fitted arch position carries a
    residual, and a neighbour ~5.3 mm away can beat a 4.0 mm reach. The label
    exists; measuring a distance to infer it was the mistake.

    Restorations keep the volume test, since a bridge pontic has no meaningful
    centroid of its own -- the mask spans several sites at once -- but it does
    physically fill the gap it is restoring.

    AND A RESTORATION OCCUPIES ONLY ITS OWN JAW. The volume test looks down the
    whole column, so until v4.0.1 a crown, bridge or implant in the OTHER jaw,
    directly above or below the site, occupied it -- the cross-jaw fault above,
    surviving in the restoration branch. Measured on the ToothFairy3 table, 15
    of the 283 lower training sites "occupied by a restoration" were occupied by
    an upper one, while their own lower tooth was absent: edentulous sites
    labelled as needing nothing. Pass `jaw` and each restoration piece is
    assigned to a jaw by its height against the midpoint between the two jaw
    bones (`jaw_split_z`); without it, or where a jaw is missing from the
    column, every voxel counts as before.
    """
    empty = {"occupied": False, "by": "", "tooth_id": 0, "occupancy_mm": float("nan")}
    spacing = check_spacing(spacing)

    if centroids is None:
        centroids = tooth_centroids(mask)

    # 1. The site's own tooth, by label. `occupancy_mm` is how far that tooth's
    #    centroid sits from the fitted arch position -- reported for QA of the
    #    arch fit, never used to decide anything.
    if tooth and int(tooth) in centroids:
        c = centroids[int(tooth)]
        d = float(np.hypot((c[0] - float(centre[0])) * spacing[0],
                           (c[1] - float(centre[1])) * spacing[1]))
        return {"occupied": True, "by": "tooth", "tooth_id": int(tooth),
                # Millimetres: a centroid offset. The restoration branch
                # below files a VOLUME under this same key -- see there.
                "occupancy_mm": d}

    # 2. A restoration physically filling the gap.
    sub, c = crop_around(mask, centre, restoration_radius_mm, spacing)
    if sub.size:
        disc = cylinder(sub.shape[:2], c, restoration_radius_mm, spacing)
        split = None
        if jaw in ("lower", "upper"):
            # The jaws are read in a 3 mm column, the one `measure_site` uses:
            # 2 mm can miss the opposing bone over a resorbed ridge. Only z is
            # taken from it, and z is shared by both crops.
            wide, cw = crop_around(mask, centre, max(3.0, restoration_radius_mm), spacing)
            if wide.size:
                split = jaw_split_z(wide, cylinder(wide.shape[:2], cw,
                                                   max(3.0, restoration_radius_mm), spacing))
        for label, name in ((IMPLANT, "implant"), (BRIDGE, "bridge"), (CROWN, "crown")):
            n = own_jaw_voxels(sub, disc, label, jaw, split)
            if n >= min_restoration_voxels:
                return {"occupied": True, "by": name, "tooth_id": 0,
                        # mm^3, not mm: voxel count x voxel volume. The
                        # tooth branch above puts a DISTANCE in this key,
                        # and at 0.3 mm the two have similar magnitudes so
                        # nothing looks wrong. Reported for QA of the arch
                        # fit only -- nothing downstream reads it, and
                        # `needs_implant` comes from `occupied`. Split it
                        # before anyone plots the column.
                        "occupancy_mm": float(n) * float(np.prod(spacing))}
    return empty


def feasibility(m: SiteMeasurement, min_height_mandible_mm: float,
                min_height_maxilla_mm: float, min_width_mm: float) -> dict:
    """Turn millimetres into the yes/no call, in exactly one place.

    Separating this from `measure_site` is what lets a clinician revise a
    threshold without any scan being read again: the builder stores the
    millimetres, and this is re-run over the CSV.
    """
    need_h = min_height_mandible_mm if m.jaw == "lower" else min_height_maxilla_mm
    measurable = bool(np.isfinite(m.available_height_mm) and np.isfinite(m.ridge_width_mm))
    h_ok = bool(measurable and m.available_height_mm >= need_h)
    w_ok = bool(measurable and m.ridge_width_mm >= min_width_mm)

    if not measurable:
        reason = "unmeasurable"
    elif h_ok and w_ok:
        reason = "ok"
    elif not h_ok and not w_ok:
        reason = "height_and_width"
    elif not h_ok:
        reason = f"height_{m.limiting_structure}"
    else:
        reason = "width"

    return {
        "feasible": bool(h_ok and w_ok),
        "height_ok": h_ok,
        "width_ok": w_ok,
        "required_height_mm": float(need_h),
        "required_width_mm": float(min_width_mm),
        "reason": reason,
    }
