# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import Miislab_humanoid_gait_RL.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Miislab-Humanoid-Gait-Rl-G1-Direct-v1": {
            "entry_point": "Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env:HumanoidGaitRlEnv",
            "env_cfg_entry_point": (
                "Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg:HumanoidGaitRlEnvCfg"
            ),
            "default_agent": "skrl",
        },
        "Miislab-G1-C1-Direct-v1": {
            "entry_point": "Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env:HumanoidGaitRlEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg:c1_env_cfg",
            "skrl_cfg_entry_point": "Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg:c1_skrl_cfg",
            "default_agent": "skrl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
        if "skrl_cfg_entry_point" in expected_values:
            assert spec.kwargs["skrl_cfg_entry_point"] == expected_values["skrl_cfg_entry_point"]


def test_c1_training_defaults():
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import C1Training

    task = "Miislab-G1-C1-Direct-v1"
    env = load_cfg_from_registry(task, "env_cfg_entry_point")
    ppo = load_cfg_from_registry(task, "skrl_cfg_entry_point")
    assert env.race_level.name == "LEVEL3"
    assert env.scene.num_envs == C1Training.num_envs
    assert env.forward_speed == C1Training.forward_speed
    assert env.seed == ppo["seed"] == C1Training.seed
    assert ppo["agent"]["learning_rate"] == C1Training.learning_rate
    assert ppo["trainer"]["timesteps"] == C1Training.iterations * ppo["agent"]["rollouts"]
    assert ppo["agent"]["experiment"]["checkpoint_interval"] == C1Training.checkpoint_interval
    assert ppo["agent"]["experiment"]["write_interval"] == C1Training.write_interval
    for name in ("policy", "value"):
        assert ppo["models"][name]["network"][0]["layers"] == [512, 256, 128]


def test_level4_runtime_settings():
    from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel
    from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import c1_env_cfg
    from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import build_race_track
    from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import (
        level3_drill_mask, level3_reset_mask,
    )

    cfg = c1_env_cfg()
    cfg.race_level = RaceLevel.LEVEL4
    cfg.rewards.c_variant = "d0"
    cfg.configure_race(build_race_track(cfg))
    assert cfg.forward_speed == 1.0 and cfg.track_width == 3.5 and cfg.episode_length_s == 140.0
    assert not cfg.rewards.level3_reset_on_fall and cfg.rewards.level3_gait_fraction == 0
    for count in (1, 512):
        assert not level3_reset_mask(count, "cpu", cfg.rewards).any()
    assert not level3_drill_mask(1, "cpu", cfg.rewards).any()
    assert level3_drill_mask(512, "cpu", cfg.rewards).sum() == 128
    assert level3_reset_mask(512, "cpu", c1_env_cfg().rewards).sum() == 307
