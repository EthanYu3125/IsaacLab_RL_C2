"""Create G1 skrl PPO checkpoint variants for a steering sensitivity experiment."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn

YAW = 11
OBSERVATIONS = 310
ACTIONS = 37
GAINS = (1.0, 1.25, 1.5, 2.0)
FIRST_WEIGHT = "net_container.0.weight"


class G1Model(nn.Module):
    """Match the shared skrl model and its deterministic Play action."""

    def __init__(self):
        super().__init__()
        self.log_std_parameter = nn.Parameter(torch.zeros(ACTIONS))
        self.net_container = nn.Sequential(
            nn.Linear(OBSERVATIONS, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU()
        )
        self.policy_layer = nn.Linear(128, ACTIONS)
        self.value_layer = nn.Linear(128, 1)

    def forward(self, observations):
        return self.policy_layer(self.net_container(observations))


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy, value = checkpoint["policy"], checkpoint["value"]
    if policy.keys() != value.keys() or any(not torch.equal(tensor, value[key]) for key, tensor in policy.items()):
        raise ValueError("Expected the same shared-model state in policy and value")
    model_from(checkpoint)
    return checkpoint


def model_from(checkpoint):
    model = G1Model().eval()
    model.load_state_dict(checkpoint["policy"])
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Checkpoint contains non-finite model parameters")
    return model


def source_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def variant_path(source, gain, fresh=False):
    if gain == 1 and not fresh:
        return source
    yaw = "" if gain == 1 else f"_yaw{round(gain * 100)}"
    reset = "_fresh" if fresh else ""
    return source.parent / "yaw_variants" / f"{source.stem}{yaw}{reset}.pt"


def check_equal(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Checkpoint keys differ")
        for key in expected:
            check_equal(actual[key], expected[key])
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif actual != expected:
        raise ValueError("Checkpoint metadata differ")


@torch.no_grad()
def create_variants(source):
    original_hash = source_hash(source)
    original = load_checkpoint(source)
    if set(original) != {"policy", "value", "optimizer"} or not original["optimizer"]["state"]:
        raise ValueError("Expected a G1 PPO checkpoint with saved Adam state")
    probe = 0.3 * torch.randn(128, OBSERVATIONS, generator=torch.Generator().manual_seed(42))
    baseline = model_from(original)
    for gain in GAINS:
        state = dict(original["policy"])
        state[FIRST_WEIGHT] = state[FIRST_WEIGHT].clone()
        state[FIRST_WEIGHT][:, YAW] *= gain
        for fresh in (False, True):
            target = variant_path(source, gain, fresh)
            if target == source:
                continue
            candidate = {"policy": state, "value": state}
            if not fresh:
                candidate["optimizer"] = original["optimizer"]
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                with target.open("xb") as stream:
                    torch.save(candidate, stream)
            restored = load_checkpoint(target)
            check_equal(restored, candidate)
            model = model_from(restored)
            scaled = probe.clone()
            scaled[:, YAW] *= gain
            torch.testing.assert_close(model(probe), baseline(scaled), atol=5e-6, rtol=1e-5)
            scaled[:, YAW] = 0
            torch.testing.assert_close(model(scaled), baseline(scaled), atol=0, rtol=0)
            print(f"Verified {target.name}", flush=True)
    if source_hash(source) != original_hash:
        raise RuntimeError("The source checkpoint changed during the experiment")
    print(f"Source SHA-256 {original_hash}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    create_variants(args.checkpoint.resolve(strict=True))


if __name__ == "__main__":
    main()
