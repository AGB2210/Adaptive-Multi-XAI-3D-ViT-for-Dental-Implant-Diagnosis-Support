"""Patient-clustered bootstrap intervals.

Every XAI figure in this project is measured over SITES, and a patient
contributes up to fourteen of them. The interval that matters is the one over
patients, and the difference is not cosmetic: row resampling narrows it by
roughly the square root of the sites-per-patient ratio and says nothing about
having done so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.xai.runner import (
    ci_table,
    clustered_ci,
    has_an_interval,
    paired_table,
    patients_of,
    pointing_rate_reading,
    pointing_rate_table,
    unordered_pairs,
)


def sites(n_patients=20, per_patient=14, spread=1.0, within=0.05, seed=0):
    """Sites whose value is almost entirely determined by their patient.

    This is the structure the real data has -- anatomy, field of view, scanner
    and annotator are shared within a scan -- and it is the structure that makes
    row resampling wrong.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        level = rng.normal(0.0, spread)
        for t in range(per_patient):
            rows.append({"patient_id": f"P{p:03d}",
                         "value": level + rng.normal(0.0, within)})
    return pd.DataFrame(rows)


def row_ci(frame, col="value", n_boot=4000, seed=1337):
    """The naive interval, for comparison only. Never report this one."""
    v = frame[col].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = [np.median(rng.choice(v, v.size, replace=True)) for _ in range(n_boot)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


class TestItActuallyClusters:
    def test_the_clustered_interval_is_wider_than_the_row_interval(self):
        """The whole point, on data whose correlation is known by construction."""
        frame = sites()
        _, lo, hi = clustered_ci(frame, "value")
        r_lo, r_hi = row_ci(frame)
        assert (hi - lo) > 3 * (r_hi - r_lo), (
            f"clustered width {hi - lo:.3f} against row width {r_hi - r_lo:.3f}. "
            f"With 14 near-identical sites per patient the row interval should "
            f"be far too narrow; if it is not, the grouping is not happening"
        )

    def test_independent_sites_make_the_two_agree(self):
        """The converse: with no within-patient correlation there is nothing to
        correct for, and a clustering that still inflated would be wrong."""
        frame = sites(n_patients=60, per_patient=1, spread=1.0, within=1.0, seed=3)
        _, lo, hi = clustered_ci(frame, "value")
        r_lo, r_hi = row_ci(frame)
        assert 0.5 < (hi - lo) / (r_hi - r_lo) < 2.0

    def test_the_point_estimate_is_the_plain_statistic(self):
        frame = sites()
        point, _, _ = clustered_ci(frame, "value")
        assert point == float(np.median(frame["value"].to_numpy()))

    def test_the_interval_brackets_the_point(self):
        point, lo, hi = clustered_ci(sites(), "value")
        assert lo <= point <= hi

    def test_it_is_reproducible(self):
        frame = sites()
        assert clustered_ci(frame, "value") == clustered_ci(frame, "value")


class TestItRefusesRatherThanInvents:
    def test_all_nan_gives_nan_not_zero(self):
        """A missing interval and an interval of zero width are opposite claims."""
        frame = pd.DataFrame({"patient_id": ["P1", "P1"], "value": [np.nan, np.nan]})
        point, lo, hi = clustered_ci(frame, "value")
        assert np.isnan(point) and np.isnan(lo) and np.isnan(hi)

    def test_partial_nans_are_dropped_not_propagated(self):
        frame = pd.DataFrame({"patient_id": ["P1", "P1", "P2", "P2"],
                              "value": [1.0, np.nan, 3.0, 3.0]})
        point, lo, hi = clustered_ci(frame, "value")
        assert np.isfinite([point, lo, hi]).all()

    def test_one_patient_gives_an_interval_of_that_patient_only(self):
        frame = pd.DataFrame({"patient_id": ["P1"] * 10, "value": np.arange(10.0)})
        point, lo, hi = clustered_ci(frame, "value")
        assert lo == hi == point, (
            "with a single cluster every resample is that cluster, so the "
            "interval is degenerate -- which is the honest answer, not a bug"
        )


class TestCiTable:
    def test_it_reports_one_row_per_method_with_counts(self):
        frames = []
        for i, method in enumerate(["gradcam", "integrated_gradients", "attention_rollout"]):
            f = sites(n_patients=12, seed=i)
            f["method"] = method
            frames.append(f)
        table = ci_table(pd.concat(frames), "value")

        assert list(table.index) == sorted(table.index, key=lambda m: table.loc[m, "value"])
        assert set(table.columns) == {"value", "ci_lo", "ci_hi", "patients", "n"}
        assert (table["patients"] == 12).all()
        assert (table["n"] == 12 * 14).all()
        assert (table["ci_lo"] <= table["value"]).all()
        assert (table["value"] <= table["ci_hi"]).all()


class TestACaseIdIsNotAPatientId:
    """The bootstrap was defeated once by a column NAME, not by its maths.

    `run_faithfulness.py` wrote `patient#tooth` into a column called
    `patient_id`. Every group then held one row, so the clustered bootstrap was
    a row bootstrap, and nothing in the output said so -- the tables were
    printed under the heading "patient-clustered" for two releases. Recomputing
    the published intervals from the CSVs is what found it: 30 randomisation
    cases came from 14 patients.
    """

    def frame(self, ids):
        return pd.DataFrame({
            "patient_id": ids,
            "method": ["gradcam"] * len(ids),
            "value": np.linspace(0.0, 1.0, len(ids)),
        })

    def test_case_ids_are_refused(self):
        frame = self.frame([f"P{i // 3:03d}#{30 + i % 3}" for i in range(12)])
        with pytest.raises(ValueError, match="case ids") as caught:
            clustered_ci(frame, "value")
        assert "patients_of" in str(caught.value)

    def test_patients_of_makes_the_same_frame_acceptable(self):
        ids = [f"P{i // 3:03d}#{30 + i % 3}" for i in range(12)]
        frame = self.frame(ids)
        frame["patient_id"] = patients_of(ids)
        point, lo, hi = clustered_ci(frame, "value")
        assert np.isfinite([point, lo, hi]).all()
        assert lo <= point <= hi

    def test_row_resampling_would_have_been_narrower(self):
        """The size of what was understated, measured rather than asserted."""
        ids = [f"P{i // 4:03d}#{30 + i % 4}" for i in range(40)]
        rng = np.random.default_rng(0)
        # Sites within a patient agree with each other -- that is the whole
        # reason the rows are not independent draws.
        per_patient = {p: rng.normal() for p in set(patients_of(ids))}
        value = [per_patient[p] + 0.05 * rng.normal() for p in patients_of(ids)]

        by_patient = pd.DataFrame({"patient_id": patients_of(ids), "value": value})
        # What the broken column produced: one group per row, under a name that
        # said otherwise.
        by_row = pd.DataFrame({"patient_id": [f"row{i}" for i in range(len(ids))],
                               "value": value})

        _, lo_p, hi_p = clustered_ci(by_patient, "value")
        _, lo_r, hi_r = clustered_ci(by_row, "value")
        assert hi_p - lo_p > hi_r - lo_r, "resampling rows must understate the interval"


class TestWhatATableCanBeAskedAbout:
    """`has_an_interval` and `unordered_pairs`: the two questions the run
    scripts put to a `ci_table`, and the case where neither can be put.

    The scripts used to compare bounds directly. A method measured on ONE
    patient has an interval of zero width, so it "did not overlap" any other
    and the run printed that the ordering was supported -- on a resample that
    resampled nothing.
    """

    @staticmethod
    def table(n_patients, gap=1.0, noise=0.02):
        rng = np.random.default_rng(4)
        rows = [{"patient_id": f"P{p:02d}", "method": method, "value": gap * i + rng.normal(0.0, noise)}
                for p in range(n_patients) for _ in range(3) for i, method in enumerate(("a", "b", "c"))]
        return ci_table(pd.DataFrame(rows), "value")

    def test_methods_far_apart_have_no_unordered_pairs(self):
        table = self.table(8)
        assert has_an_interval(table)
        assert unordered_pairs(table) == []

    def test_methods_on_top_of_each_other_are_all_unordered(self):
        pairs = unordered_pairs(self.table(8, gap=0.0, noise=0.5))
        assert sorted(tuple(sorted(pair)) for pair in pairs) == [("a", "b"), ("a", "c"), ("b", "c")]

    def test_one_patient_is_none_and_not_an_empty_list(self):
        table = self.table(1)
        assert (table.ci_lo == table.ci_hi).all(), "clustered_ci's answer for one patient: zero width"
        assert not has_an_interval(table)
        assert unordered_pairs(table) is None, "None: the question cannot be put. [] would say 'all separated'"

    def test_a_method_with_nothing_defined_is_none_too(self):
        table = self.table(8)
        table.loc["b", ["value", "ci_lo", "ci_hi"]] = np.nan
        assert not has_an_interval(table)
        assert unordered_pairs(table) is None


class TestAHitRateIsAMean:
    """`pointing_hit` is 0 or 1, and for three releases it went through a median.

    The August localisation run printed 0.0106 for attention rollout in one
    table and "0.0 [0.0, 0.0]" in the next, and the second was quoted in every
    document as "0.000 for every method: not one ever places its peak inside the
    canal". Two of 189 did.
    """

    @staticmethod
    def rows(hits: dict[str, int], n_patients: int = 30, per_patient: int = 4, fraction: float = 0.005):
        out = []
        for method, k in hits.items():
            for i in range(n_patients * per_patient):
                out.append({"case_id": f"P{i // per_patient:02d}#{30 + i % per_patient}",
                            "patient_id": f"P{i // per_patient:02d}", "method": method,
                            "pointing_hit": i < k, "mask_fraction": fraction})
        return pd.DataFrame(out)

    def test_two_hits_in_120_is_a_rate_and_not_zero(self):
        frame = self.rows({"rollout": 2, "gradcam": 0})
        assert ci_table(frame, "pointing_hit").loc["rollout", "pointing_hit"] == 0.0, "the median: what was printed"
        table, chance = pointing_rate_table(frame)
        assert table.loc["rollout", "pointing_rate"] == pytest.approx(2 / 120)
        assert table.loc["rollout", "hits"] == 2 and table.loc["gradcam", "hits"] == 0
        assert chance == pytest.approx(0.005), "a random peak hits as often as the structure fills the patch"

    def test_chance_is_over_cases_and_not_over_rows(self):
        frame = self.rows({"a": 1, "b": 1})
        frame.loc[frame.case_id == "P00#30", "mask_fraction"] = 0.5
        _, chance = pointing_rate_table(pd.concat([frame, frame[frame.method == "a"]]))
        assert chance == pytest.approx((0.5 + 119 * 0.005) / 120)

    def test_no_hits_is_not_reported_as_below_chance(self):
        table, chance = pointing_rate_table(self.rows({"rollout": 2, "gradcam": 0}))
        assert table.loc["gradcam", "ci_hi"] == 0.0 < chance, "the trap: [0, 0] sits under chance"
        reading = " | ".join(pointing_rate_reading(table, chance))
        assert "gradcam: no hit in 120 cases" in reading and "not below chance" in reading
        assert f"{(1 - 0.005) ** 120:.0%}" in reading, "how often a random peak also scores nothing"
        assert "['rollout']" in reading and "none is ranked" in reading

    def test_a_method_that_usually_hits_is_above_chance(self):
        table, chance = pointing_rate_table(self.rows({"good": 100, "bad": 1}))
        reading = " | ".join(pointing_rate_reading(table, chance))
        assert "above chance" in reading and "['good']" in reading
        assert "none is ranked" not in reading

    def test_rows_without_the_mask_fraction_claim_nothing_about_chance(self):
        frame = self.rows({"a": 3, "b": 5}).drop(columns="mask_fraction")
        table, chance = pointing_rate_table(frame)
        assert np.isnan(chance)
        assert pointing_rate_reading(table, chance) == [
            "the rows do not carry the structure's share of the patch, so nothing is claimed about chance"]


class TestMethodsAreComparedOnTheSameCases:
    """`paired_table`: overlapping intervals are not a tie.

    Two methods scored on the same cases share the variation between cases. A
    method that is better by a small, steady amount on every case has an
    interval almost on top of the other's -- and a per-case difference that
    never changes sign.
    """

    @staticmethod
    def frame(shift: float, n_patients: int = 12, per_patient: int = 3, noise: float = 0.01, methods=("a", "b")):
        rng = np.random.default_rng(7)
        rows = []
        for p in range(n_patients):
            for c in range(per_patient):
                hard = rng.normal(0.0, 1.0)            # the case, shared by every method
                for i, method in enumerate(methods):
                    rows.append({"case_id": f"P{p:02d}#{c}", "patient_id": f"P{p:02d}", "method": method,
                                 "value": hard + shift * i + rng.normal(0.0, noise)})
        return pd.DataFrame(rows)

    def test_a_steady_small_difference_is_found_where_the_intervals_overlap(self):
        frame = self.frame(shift=0.1)
        assert unordered_pairs(ci_table(frame, "value")) == [("a", "b")], "by overlap: not ordered"
        row = paired_table(frame, "value").loc["a - b"]
        assert row["difference"] == pytest.approx(-0.1, abs=0.02)
        assert row["separated"] and row["separated_all"]
        assert row["cases"] == 36 and row["patients"] == 12

    def test_no_difference_is_not_separated(self):
        """Built, not drawn: each patient has one case where `a` leads by 0.3 and one where `b` does.

        A random null would do for most seeds and fail for some -- measured, the
        percentile interval separates two identical methods in about 6% of
        datasets at 88 patients and 9-10% at 12, against a nominal 5%. That is
        what `FEW_PATIENTS` is for, and why this test does not roll dice.
        """
        rows = [{"case_id": f"P{p:02d}#{c}", "patient_id": f"P{p:02d}", "method": method,
                 "value": 1.0 if (method == "a") == (c == 0) else 0.7}
                for p in range(12) for c in range(2) for method in ("a", "b")]
        row = paired_table(pd.DataFrame(rows), "value", stat=np.mean).loc["a - b"]
        assert row["difference"] == pytest.approx(0.0)
        assert not row["separated"] and row["ci_lo"] <= 0 <= row["ci_hi"]

    def test_the_family_interval_is_wider_and_can_withdraw_a_separation(self):
        table = paired_table(self.frame(shift=0.02, noise=0.08, methods=("a", "b", "c", "d")), "value")
        assert len(table) == 6
        assert (table["all_lo"] <= table["ci_lo"]).all() and (table["all_hi"] >= table["ci_hi"]).all()
        assert not (table["separated_all"] & ~table["separated"]).any(), "the wider interval cannot separate more"

    def test_only_cases_every_method_scored_are_compared(self):
        frame = self.frame(shift=0.5)
        frame.loc[(frame.case_id == "P00#0") & (frame.method == "b"), "value"] = np.nan
        frame = frame[~((frame.case_id == "P01#1") & (frame.method == "a"))]
        assert paired_table(frame, "value").loc["a - b", "cases"] == 34

    def test_one_patient_separates_nothing(self):
        row = paired_table(self.frame(shift=5.0, n_patients=1), "value").loc["a - b"]
        assert np.isnan(row["ci_lo"]) and not row["separated"] and not row["separated_all"]

    def test_case_ids_in_the_patient_column_are_refused(self):
        frame = self.frame(shift=0.1)
        frame["patient_id"] = frame["case_id"]
        with pytest.raises(ValueError, match="case ids"):
            paired_table(frame, "value")

