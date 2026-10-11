"""A training run does not start workers its shared memory cannot feed.

Twice a rented box with a 64 MB `/dev/shm` killed a run in its first epoch: in
August, and in October with the remedy written in the RUNBOOK above the command
that crashed. The scripts now measure the mount against what the workers would
queue and fall back to loading in the training process.
"""
from __future__ import annotations

import importlib.util
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
import torch

from src.utils import workers
from src.utils.workers import PREFETCH, sample_bytes, workers_that_fit

ROOT = Path(__file__).resolve().parents[1]
Usage = namedtuple("Usage", "total used free")
PATCH = torch.zeros(1, 96, 96, 96)                       # one site patch: 3.375 MB as float32


@pytest.fixture
def shm(monkeypatch):
    """A `/dev/shm` of a chosen size, on any operating system."""
    def mount(megabytes: float):
        monkeypatch.setattr(workers.shutil, "disk_usage", lambda _: Usage(int(megabytes * 2**20), 0, 0))
    return mount


class TestWhatASampleWeighs:
    def test_tensors_arrays_and_whatever_holds_them(self):
        assert sample_bytes(PATCH) == 96**3 * 4
        assert sample_bytes(np.zeros((2, 3), dtype=np.float16)) == 12
        assert sample_bytes((PATCH, torch.zeros(3))) == 96**3 * 4 + 12
        assert sample_bytes({"image": PATCH, "heat": [np.zeros(8, dtype=np.float32)], "id": "P01#36"}) == 96**3 * 4 + 32

    def test_things_that_are_not_arrays_weigh_nothing(self):
        assert sample_bytes(("P01", 36, None, 1.5)) == 0


class TestTheMountDecides:
    def test_the_box_that_crashed_gets_no_workers_and_is_told_why(self, shm):
        shm(64)
        got, why = workers_that_fit(4, (PATCH, torch.zeros(3)), batch_size=64)
        assert got == 0
        assert "holds 64 MB" in why and "0 workers" in why
        need = 4 * PREFETCH * 64 * (96**3 * 4 + 12) / 2**20
        assert f"{need:.0f} MB" in why, "the figure a reader can check: workers x 2 batches x 216 MB"

    def test_an_ordinary_mount_keeps_the_request(self, shm):
        shm(16 * 1024)
        assert workers_that_fit(4, (PATCH,), batch_size=64) == (4, None)

    def test_a_mount_too_small_for_four_does_not_get_one(self, shm):
        """Enough for one worker's queue, not for four: 0, not a number that starts and then dies."""
        shm(1000)
        assert workers_that_fit(1, (PATCH,), batch_size=64)[0] == 1
        assert workers_that_fit(4, (PATCH,), batch_size=64)[0] == 0

    def test_no_workers_asked_for_is_not_a_finding(self, shm):
        shm(1)
        assert workers_that_fit(0, (PATCH,), batch_size=64) == (0, None)

    def test_no_such_mount_means_no_such_limit(self, monkeypatch):
        def missing(_):
            raise FileNotFoundError("/dev/shm")
        monkeypatch.setattr(workers.shutil, "disk_usage", missing)
        assert workers_that_fit(4, (PATCH,), batch_size=64) == (4, None)


class TestTheScriptsAsk:
    def test_the_site_trainer_lowers_its_own_argument(self, shm):
        spec = importlib.util.spec_from_file_location("train_under_test", ROOT / "scripts" / "train.py")
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        shm(64)
        args = type("Args", (), {"num_workers": 4})()
        train.fit_workers(args, [(PATCH, torch.zeros(3))], 64)
        assert args.num_workers == 0
        shm(64 * 1024)
        args.num_workers = 4
        train.fit_workers(args, [(PATCH, torch.zeros(3))], 64)
        assert args.num_workers == 4

    def test_the_localiser_trainer_has_the_flag_and_makes_the_check(self):
        source = (ROOT / "scripts" / "train_localiser.py").read_text(encoding="utf-8")
        assert '"--num-workers"' in source and "workers_that_fit(" in source
