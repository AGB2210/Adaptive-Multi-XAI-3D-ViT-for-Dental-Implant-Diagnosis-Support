"""How many DataLoader workers a machine can actually run.

Worker processes hand each batch to the training process through shared memory,
which on Linux is the `/dev/shm` mount. A rented container often gives that
mount 64 MB and no way to enlarge it, and one batch of the site task -- 64
patches of 96^3 float32 -- is 226 MB. The run then dies in its first epoch with
`unable to allocate shared memory`, and PyTorch's `file_system` sharing strategy
does not help: it goes through the same mount.

That happened on the August machine and again on the October one, the second
time with the remedy written in the RUNBOOK three paragraphs above the command
that crashed. So the check is made here, by the scripts, before the first batch.
"""
from __future__ import annotations

import shutil
from pathlib import Path

# DataLoader's default: each worker keeps this many batches queued.
PREFETCH = 2


def sample_bytes(sample) -> int:
    """Bytes one dataset item occupies once collated: every tensor or array in it, nested or not."""
    if isinstance(sample, dict):
        return sum(sample_bytes(v) for v in sample.values())
    if isinstance(sample, (list, tuple)):
        return sum(sample_bytes(v) for v in sample)
    nbytes = getattr(sample, "nbytes", None)            # numpy, and torch >= 2.1
    if nbytes is not None:
        return int(nbytes)
    if hasattr(sample, "numel") and hasattr(sample, "element_size"):
        return int(sample.numel() * sample.element_size())
    return 0


def workers_that_fit(requested: int, sample, batch_size: int,
                     shm: str | Path = "/dev/shm") -> tuple[int, str | None]:
    """(`requested`, None) -- or (0, why) when shared memory cannot hold what the workers queue.

    The need is `requested` workers x `PREFETCH` batches each. Anything short of
    that gives 0 workers, not fewer: a mount too small for four is, on every box
    this has been seen on, too small for one, and a run that starts and then
    dies at a larger batch is worse than one that is slower from the start.

    No such mount -- Windows, macOS -- means no such limit, and the request
    stands.
    """
    if requested <= 0:
        return 0, None
    try:
        total = shutil.disk_usage(shm).total
    except OSError:
        return requested, None
    need = requested * PREFETCH * batch_size * sample_bytes(sample)
    if total >= need:
        return requested, None
    return 0, (f"{shm} holds {total / 2**20:.0f} MB and {requested} workers would queue "
               f"{need / 2**20:.0f} MB of batches through it ({batch_size} samples of "
               f"{sample_bytes(sample) / 2**20:.1f} MB, {PREFETCH} batches per worker), so the data "
               f"is loaded in the training process instead: 0 workers")
