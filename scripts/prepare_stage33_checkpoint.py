"""Prepare a G1 PPO checkpoint with a fresh optimizer and capped exploration."""

import argparse
import io
import math
from pathlib import Path

import torch

STD_CAP = 0.45


def prepare_checkpoint(source: Path, output: Path) -> None:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    prepared = {}
    for name in ("policy", "value"):
        state = checkpoint[name].copy()
        log_std = state["log_std_parameter"]
        if log_std.shape != (37,) or not torch.isfinite(log_std).all():
            raise ValueError(f"Expected 37 finite exploration parameters in the {name} state")
        state["log_std_parameter"] = log_std.clamp_max(math.log(STD_CAP))
        prepared[name] = state

    # Serialize before creating the file. Exclusive creation protects existing checkpoints.
    payload = io.BytesIO()
    torch.save(prepared, payload)
    with output.open("xb") as stream:
        stream.write(payload.getbuffer())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_stem(args.checkpoint.stem + "_stage33_std045_fresh")
    prepare_checkpoint(args.checkpoint, output)
    print(output.resolve())
    print(f"Training override  agent.models.policy.max_log_std={math.log(STD_CAP):.12f}")


if __name__ == "__main__":
    main()
