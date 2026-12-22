"""B1: how fast can the input pipeline go, with no model at all.

    python -m dtp.bench --workers 0,1,2,4,8 --out data/benchmarks/loader.csv

The model is deliberately absent. A training step costs roughly
`max(loader_time, model_time)` once workers overlap with compute, so measuring the
loader *through* a model tells you only which one is larger. If the model dominates,
an input pipeline that got three times faster shows up as no change at all, and the
conclusion "data loading is not the bottleneck" is an artifact of the measurement
rather than a fact about the system.

Iterating the loader alone measures the ceiling the pipeline can sustain. That is the
number B2 has to explain and B6 has to improve.

Methodology, which matters more than the code:

  * **Warm up and discard.** The first batches pay for worker process spawn (macOS
    uses spawn, so each worker re-imports torch), a cold page cache, and lazy imports.
    Including them measures startup, not throughput.
  * **Median across repeats**, not a single run and not a mean. One unlucky repeat -
    a background process, a scheduler hiccup - moves a mean and barely moves a median.
  * **Report the spread.** A configuration that is 3% faster than another means
    nothing until you know whether repeats of the *same* configuration vary by more
    than 3%. The harness prints that noise floor, so a difference can be judged rather
    than asserted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dtp.dataset import CropDataset


@dataclass
class Measurement:
    num_workers: int
    repeat: int
    batch_size: int
    batches_timed: int
    records: int
    seconds: float
    records_per_second: float
    persistent_workers: bool


def iterate_loader(
    loader: DataLoader, warmup_batches: int, max_batches: int | None
) -> tuple[int, int, float]:
    """Consume the loader; return (batches_timed, records, seconds).

    Timing starts *after* the warmup batches have been consumed, so the clock never
    covers worker startup. The tensors are touched with `.shape` rather than left
    alone - collation has already materialised them, but reading an attribute makes it
    explicit that nothing here is lazy and no work is being skipped.
    """
    batches = 0
    records = 0
    start = None

    for images, labels in loader:
        batches += 1
        if batches <= warmup_batches:
            continue
        if start is None:
            start = time.perf_counter()
        records += images.shape[0]
        assert labels.shape[0] == images.shape[0]
        if max_batches is not None and batches - warmup_batches >= max_batches:
            break

    if start is None:
        raise RuntimeError(
            f"loader produced {batches} batches, not enough to time after "
            f"{warmup_batches} warmup batches"
        )
    return batches - warmup_batches, records, time.perf_counter() - start


def run_sweep(args: argparse.Namespace) -> list[Measurement]:
    dataset = CropDataset(args.manifest, crop_size=args.crop_size)
    results: list[Measurement] = []

    for num_workers in args.workers:
        for repeat in range(args.repeats):
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=num_workers,
                persistent_workers=args.persistent_workers and num_workers > 0,
                drop_last=True,
            )
            batches, records, seconds = iterate_loader(
                loader, args.warmup_batches, args.max_batches
            )
            results.append(
                Measurement(
                    num_workers=num_workers,
                    repeat=repeat,
                    batch_size=args.batch_size,
                    batches_timed=batches,
                    records=records,
                    seconds=round(seconds, 4),
                    records_per_second=round(records / seconds, 1),
                    persistent_workers=bool(args.persistent_workers and num_workers > 0),
                )
            )
            del loader
    return results


def summarise(results: list[Measurement]) -> list[dict]:
    by_workers: dict[int, list[float]] = {}
    for row in results:
        by_workers.setdefault(row.num_workers, []).append(row.records_per_second)

    baseline = statistics.median(by_workers[min(by_workers)]) if by_workers else 0.0
    summary = []
    for workers in sorted(by_workers):
        rates = sorted(by_workers[workers])
        median = statistics.median(rates)
        spread = (max(rates) - min(rates)) / median * 100 if median else 0.0
        summary.append(
            {
                "num_workers": workers,
                "repeats": len(rates),
                "median_rec_per_s": round(median, 1),
                "min_rec_per_s": round(min(rates), 1),
                "max_rec_per_s": round(max(rates), 1),
                "spread_pct": round(spread, 1),
                "speedup_vs_0": round(median / baseline, 2) if baseline else 0.0,
            }
        )
    return summary


def print_table(summary: list[dict], noise_floor: float) -> None:
    print(f"\n{'workers':>7} {'rec/s':>9} {'min':>9} {'max':>9} {'spread':>7} {'speedup':>8}")
    print("-" * 54)
    for row in summary:
        print(
            f"{row['num_workers']:>7} {row['median_rec_per_s']:>9.1f} "
            f"{row['min_rec_per_s']:>9.1f} {row['max_rec_per_s']:>9.1f} "
            f"{row['spread_pct']:>6.1f}% {row['speedup_vs_0']:>7.2f}x"
        )
    print(
        f"\nnoise floor: worst within-configuration spread is {noise_floor:.1f}%. "
        f"Differences smaller than that are not differences."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/crops.jsonl")
    ap.add_argument("--crop-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--workers",
        type=lambda s: [int(x) for x in s.split(",")],
        default=[0, 1, 2, 4, 8],
        help="comma-separated num_workers values to sweep",
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--warmup-batches",
        type=int,
        default=5,
        help="batches consumed before the clock starts; covers worker spawn and a cold cache",
    )
    ap.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="batches to time after warmup; 0 means the whole epoch. Short windows "
        "understate high worker counts, because worker startup is still finishing "
        "inside the measurement: 40 timed batches reported 61.8 rec/s at 8 workers "
        "where a full epoch reports 83.7",
    )
    ap.add_argument("--persistent-workers", action="store_true")
    ap.add_argument("--out", default="data/benchmarks/loader.csv")
    args = ap.parse_args()
    args.max_batches = args.max_batches or None

    results = run_sweep(args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))

    summary = summarise(results)
    noise_floor = max((row["spread_pct"] for row in summary), default=0.0)

    # Provenance next to the numbers: a throughput figure without the machine and the
    # settings that produced it is not reproducible and should not be quoted.
    meta = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "batch_size": args.batch_size,
        "crop_size": args.crop_size,
        "warmup_batches": args.warmup_batches,
        "max_batches": args.max_batches,
        "repeats": args.repeats,
        "persistent_workers": args.persistent_workers,
        "dataset_records": len(CropDataset(args.manifest, crop_size=args.crop_size)),
        "summary": summary,
        "noise_floor_pct": noise_floor,
    }
    with open(out.with_suffix(".json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print_table(summary, noise_floor)
    print(f"\nwrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
