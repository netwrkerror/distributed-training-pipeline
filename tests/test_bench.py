"""B1: the measurement harness itself must be trustworthy.

A benchmark with a bug produces numbers rather than errors, and numbers get quoted.
These tests check the properties the methodology depends on: that warmup batches are
genuinely excluded from the clock, that the reported rate is records and not batches
per second, and that the summary reports a spread so a difference can be judged
against the noise floor rather than asserted.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from dtp.bench import Measurement, iterate_loader, summarise


class SlowDataset(Dataset):
    """Each record costs a known amount of time, so throughput has a right answer."""

    def __init__(self, n: int = 64, seconds_per_record: float = 0.0) -> None:
        self.n = n
        self.seconds_per_record = seconds_per_record

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int):
        if self.seconds_per_record:
            time.sleep(self.seconds_per_record)
        return torch.zeros(3, 8, 8), index % 4


def _loader(n: int = 64, batch_size: int = 8, **kwargs) -> DataLoader:
    return DataLoader(SlowDataset(n, **kwargs), batch_size=batch_size, drop_last=True)


def test_counts_records_not_batches() -> None:
    batches, records, _ = iterate_loader(
        _loader(n=64, batch_size=8), warmup_batches=0, max_batches=None
    )
    assert batches == 8
    assert records == 64, "throughput must be in records/sec, not batches/sec"


def test_warmup_batches_are_excluded_from_both_clock_and_count() -> None:
    """The property the whole methodology rests on.

    If warmup batches were merely skipped in the timing but still counted as records,
    the reported rate would be inflated by exactly the warmup fraction.
    """
    batches, records, _ = iterate_loader(
        _loader(n=64, batch_size=8), warmup_batches=3, max_batches=None
    )
    assert batches == 5
    assert records == 40


def test_the_clock_starts_after_the_warmup() -> None:
    """A slow warmup must not be charged to the measured section."""
    loader = _loader(n=32, batch_size=4, seconds_per_record=0.01)
    # 4 warmup batches = 16 records = ~0.16s that must not appear in `seconds`
    _, records, seconds = iterate_loader(loader, warmup_batches=4, max_batches=None)
    assert records == 16
    # the timed half should cost about 0.16s, not 0.32s
    assert 0.10 < seconds < 0.28, f"warmup appears to be inside the clock: {seconds:.3f}s"


def test_max_batches_bounds_the_measurement() -> None:
    batches, records, _ = iterate_loader(
        _loader(n=256, batch_size=8), warmup_batches=2, max_batches=5
    )
    assert batches == 5
    assert records == 40


def test_too_few_batches_raises_rather_than_reporting_nonsense() -> None:
    with pytest.raises(RuntimeError, match="not enough to time"):
        iterate_loader(_loader(n=16, batch_size=8), warmup_batches=10, max_batches=None)


def _measurement(workers: int, repeat: int, rate: float) -> Measurement:
    return Measurement(
        num_workers=workers,
        repeat=repeat,
        batch_size=8,
        batches_timed=5,
        records=40,
        seconds=40 / rate,
        records_per_second=rate,
        persistent_workers=False,
    )


def test_summary_uses_the_median_not_the_mean() -> None:
    """One bad repeat must not move the headline number."""
    rows = [_measurement(0, 0, 100.0), _measurement(0, 1, 102.0), _measurement(0, 2, 10.0)]
    summary = summarise(rows)
    assert summary[0]["median_rec_per_s"] == 100.0  # mean would be 70.7


def test_summary_reports_the_spread() -> None:
    """Without a spread there is no way to tell a real difference from noise."""
    rows = [_measurement(2, 0, 90.0), _measurement(2, 1, 100.0), _measurement(2, 2, 110.0)]
    summary = summarise(rows)
    assert summary[0]["spread_pct"] == pytest.approx(20.0, abs=0.1)
    assert summary[0]["min_rec_per_s"] == 90.0
    assert summary[0]["max_rec_per_s"] == 110.0


def test_speedup_is_relative_to_the_lowest_worker_count() -> None:
    rows = [_measurement(0, 0, 100.0), _measurement(4, 0, 250.0)]
    summary = summarise(rows)
    assert summary[0]["speedup_vs_0"] == 1.0
    assert summary[1]["speedup_vs_0"] == 2.5


@pytest.mark.slow
def test_cli_emits_a_csv_and_a_metadata_sidecar(tmp_path: Path) -> None:
    """One reproducible command produces the table - the B1 done-when.

    Also checks the sidecar, because a throughput number without the machine and the
    settings that produced it cannot be reproduced and should not be quoted.
    """
    manifest = Path("data/crops.jsonl")
    if not manifest.exists():
        pytest.skip("run `make crops` first")

    out = tmp_path / "loader.csv"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dtp.bench",
            "--workers",
            "0,2",
            "--repeats",
            "2",
            "--warmup-batches",
            "2",
            "--max-batches",
            "5",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with open(out) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4, rows
    assert {int(r["num_workers"]) for r in rows} == {0, 2}
    assert all(float(r["records_per_second"]) > 0 for r in rows)

    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["logical_cpus"] and meta["torch"]
    assert meta["noise_floor_pct"] >= 0
    assert "noise floor" in result.stdout
