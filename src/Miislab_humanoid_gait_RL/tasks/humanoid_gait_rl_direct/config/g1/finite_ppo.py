"""Numerical isolation for G1's skrl Torch PPO runner."""

import math
from functools import wraps

import torch
from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.utils.runner.torch import Runner

MAX_TENSORBOARD_SCALAR = torch.finfo(torch.float32).max


class InvalidUpdate(FloatingPointError):
    """Abort before the optimizer mutates its parameters or moments."""


def check_gradients(optimizer, args, kwargs):
    gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if gradients and not torch.isfinite(torch.nn.utils.get_total_norm(gradients)):
        raise InvalidUpdate("Non-finite PPO gradients")


class FiniteMemory(RandomMemory):
    """Check derived targets before skrl stores them or starts a mini-batch."""

    def add_samples(self, **samples):
        # PPO can reshape rewards or bootstrap timeouts after record_transition.
        rewards = samples["rewards"]
        invalid = ~torch.isfinite(rewards)
        self.invalid_worlds |= invalid.flatten(1).any(dim=1)
        samples["rewards"] = rewards.masked_fill(invalid, 0.0)
        super().add_samples(**samples)

    def set_tensor_by_name(self, name, tensor):
        if name in ("returns", "advantages", "values") and not torch.isfinite(tensor).all():
            raise InvalidUpdate(f"Non-finite PPO {name}")
        super().set_tensor_by_name(name, tensor)

    def select_worlds(self, ids):
        # Preserve complete time series for GAE. Only allocate on a faulty rollout.
        subset = FiniteMemory(memory_size=self.memory_size, num_envs=len(ids), device=self.device)
        for name, tensor in self.tensors.items():
            subset.create_tensor(name=name, size=tensor.shape[2:], dtype=tensor.dtype, keep_dimensions=True)
            subset.tensors[name].copy_(tensor.index_select(1, ids))
        subset.filled = True
        return subset


class FinitePPO(PPO):
    def init(self, **kwargs):
        super().init(**kwargs)
        self.optimizer.register_step_pre_hook(check_gradients)
        self.invalid_worlds = torch.zeros(self.memory.num_envs, dtype=torch.bool, device=self.device)
        self.memory.invalid_worlds = self.invalid_worlds
        self._numeric_window = {}

    def record_transition(self, **transition):
        if not self.training:
            return super().record_transition(**transition)
        if self.write_interval > 0:
            for name, sample in transition["infos"].get("numerics", {}).items():
                previous = self._numeric_window.get(name)
                if previous is None:
                    self._numeric_window[name] = sample.clone()
                elif name.endswith(" (min)"):
                    torch.minimum(previous, sample, out=previous)
                elif name.endswith(" (max)"):
                    torch.maximum(previous, sample, out=previous)
                else:
                    previous.add_(sample)
        # skrl retains the original sampled action, even if the simulator replaced it.
        bad = torch.zeros_like(self.invalid_worlds)
        if "invalid_transition" in transition["infos"]:
            bad |= transition["infos"]["invalid_transition"]
        fields = ("observations", "states", "actions", "rewards", "next_observations", "next_states")
        samples = [transition[name] for name in fields if transition[name] is not None]
        samples.extend((self._current_log_prob, self._current_values))
        bad |= ~torch.isfinite(torch.cat(samples, dim=1)).all(dim=1)
        self.invalid_worlds |= bad
        for name in fields:
            if transition[name] is not None:
                transition[name] = transition[name].masked_fill(bad[:, None], 0.0)
        self._current_log_prob = self._current_log_prob.masked_fill(bad[:, None], 0.0)
        self._current_values = self._current_values.masked_fill(bad[:, None], 0.0)
        transition["terminated"] = transition["terminated"] | bad[:, None]
        transition["truncated"] = transition["truncated"] & ~bad[:, None]
        super().record_transition(**transition)

    def write_tracking_data(self, *, timestep, timesteps):
        for name, value in self._numeric_window.items():
            tag = name if name.endswith((" (min)", " (max)")) else name + " (count)"
            scalar = value.item()
            if not math.isfinite(scalar):
                scalar = 0.0
            self.track_data(f"Numerics / {tag}", max(-MAX_TENSORBOARD_SCALAR, min(scalar, MAX_TENSORBOARD_SCALAR)))
        self._numeric_window.clear()
        super().write_tracking_data(timestep=timestep, timesteps=timesteps)

    def update(self, **kwargs):
        memory = self.memory
        observations = self._current_next_observations
        states = self._current_next_states
        skipped = False
        try:
            ids = (~self.invalid_worlds).nonzero(as_tuple=True)[0]
            self.track_data("Numerics / Excluded environments", memory.num_envs - len(ids))
            if len(ids) * memory.memory_size < max(2, self.cfg.mini_batches):
                raise InvalidUpdate("Insufficient valid PPO samples")
            if len(ids) != memory.num_envs:
                self.memory = memory.select_worlds(ids)
                self._current_next_observations = observations[ids]
                if states is not None:
                    self._current_next_states = states[ids]
            super().update(**kwargs)
        except InvalidUpdate:
            self.optimizer.zero_grad(set_to_none=True)
            skipped = True
        finally:
            self.memory = memory
            self._current_next_observations = observations
            self._current_next_states = states
            self.invalid_worlds.zero_()
            self.track_data("Numerics / Aborted updates", int(skipped))


def install_gait_ppo(env_type):
    """skrl resolves built-in class names internally. Scope replacements to G1 Torch PPO."""
    original = Runner._component
    if getattr(original, "_gait_guard", False):
        return

    @wraps(original)
    def component(runner, name):
        if (
            isinstance(getattr(runner._env, "_unwrapped", None), env_type)
            and runner._cfg["agent"]["class"].lower() == "ppo"
        ):
            if name.lower() == "ppo":
                return FinitePPO
            if name.lower() == "randommemory":
                return FiniteMemory
        return original(runner, name)

    component._gait_guard = True
    Runner._component = component
