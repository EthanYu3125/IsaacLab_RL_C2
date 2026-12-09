"""Export TensorBoard scalar trends and checkpoint identity as a small JSON report."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import mean


def checkpoint_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="One TensorBoard run directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True, help="Git SHA captured before training")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--max-iterations", type=int, required=True)
    parser.add_argument("--level", choices=["LEVEL1", "LEVEL2", "LEVEL3"], required=True)
    parser.add_argument("--override", action="append", default=[], help="Repeat for each reward override")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path)
    args = parser.parse_args()

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    commit = subprocess.check_output(["git", "rev-parse", "--verify", f"{args.commit}^{{commit}}"], text=True).strip()
    if not args.run_dir.is_dir():
        parser.error("run_dir must be a directory containing TensorBoard events")
    events = EventAccumulator(str(args.run_dir), size_guidance={"scalars": 0, "tensors": 0}).Reload()
    metrics = {}
    for tag in sorted(events.Tags()["scalars"]):
        samples = events.Scalars(tag)
        finite_values = [sample.value for sample in samples[-20:] if math.isfinite(sample.value)]
        last_sample = samples[-1]
        metrics[tag] = {
            "samples": len(samples),
            "last_step": last_sample.step,
            "last_value": last_sample.value if math.isfinite(last_sample.value) else None,
            "last_20_finite_mean": mean(finite_values) if finite_values else None,
            "nonfinite_samples": sum(not math.isfinite(sample.value) for sample in samples),
        }
    if not metrics:
        parser.error("No TensorBoard scalar series found in this run directory")
    report = {
        "schema_version": 1,
        "commit": commit,
        "variant": args.variant,
        "level": args.level,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "overrides": args.override,
        "checkpoint_sha256": checkpoint_digest(args.checkpoint) if args.checkpoint else None,
        "initial_checkpoint_sha256": checkpoint_digest(args.initial_checkpoint) if args.initial_checkpoint else None,
        "tensorboard_scalars": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
