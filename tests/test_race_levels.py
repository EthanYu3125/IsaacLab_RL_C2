from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab.envs import DirectRLEnv

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import HumanoidGaitRlEnvCfg
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress


@pytest.mark.parametrize(
    ("level", "length", "timeout"),
    [(RaceLevel.LEVEL1, 12.0, 10), (RaceLevel.LEVEL2, 63.0, 25), (RaceLevel.LEVEL3, 110.655, 180)],
)
def test_track_geometry_and_speed_budget(level, length, timeout):
    track = RaceTrack(level, sprint_length=12, oval_length=63)
    assert track.length == pytest.approx(length, abs=0.001)
    assert track.timeout == timeout
    race = RaceProgress(track, 2, "cpu")
    assert float((race.ds / race.speed).sum()) < timeout
    commands = race.commands(torch.zeros(2, 2), torch.zeros(2))
    assert torch.all(commands[:, 0] > 0) and torch.all(commands[:, 1] == 0)
    if level == RaceLevel.LEVEL1:
        assert commands[:, 2].abs().sum() == 0
    else:
        assert race.commands(torch.zeros(2, 2), torch.full((2,), 3.14))[:, 0].sum() == 0


@pytest.mark.unit
def test_level3_uses_stage3_speed_commands_on_main_geometry():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 1, "cpu")

    def command(station, offset=0.0):
        point, normal = track.frame(station)
        race.gate.fill_(int(station / track.length * len(race.gates)))
        xy = torch.as_tensor((point + normal * offset)[None], dtype=torch.float32)
        yaw = torch.tensor([np.arctan2(-normal[0], normal[1])], dtype=torch.float32)
        return race.commands(xy, yaw)[0]

    for station, expected_speed in (
        (5.0, 1.8),
        (np.mean(track.pillar_bounds), 0.7),
        (np.mean(track.bend_speed_bounds[0]), 0.8),
        (np.mean(track.bend_speed_bounds[1]), 1.2),
    ):
        assert command(station)[0].item() == pytest.approx(expected_speed)

    pillar_entry, _ = track.pillar_bounds
    assert command(pillar_entry - 1.51)[0].item() == pytest.approx(1.8)
    assert command(pillar_entry - 0.75)[0].item() == pytest.approx(1.25, abs=0.01)
    torch.testing.assert_close(command(5.0, 0.49), command(5.0), atol=1e-4, rtol=0.0)
    assert command(5.0, 0.8)[1].item() == pytest.approx(-0.24, abs=0.01)
    assert command(5.0, 0.8)[2] < command(5.0)[2]

    sampled = RaceProgress(track, 2, "cpu", randomize_speed=True)
    sampled.reset(torch.arange(2))
    assert ((sampled.speed_scale >= 0.6) & (sampled.speed_scale <= 1.4)).all()
    torch.testing.assert_close(sampled.commands(torch.zeros(2, 2), torch.zeros(2))[:, 0], 1.8 * sampled.speed_scale)


@pytest.mark.unit
def test_play_reports_outcomes_once_and_exits_when_visualizer_closes(monkeypatch, capsys):
    cfg = HumanoidGaitRlEnvCfg()
    assert not cfg.report_play_outcomes and cfg.level3_speed_randomization
    cfg.play_mode()
    assert cfg.report_play_outcomes and not cfg.level3_speed_randomization

    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    env.cfg = cfg
    env.track = RaceTrack(RaceLevel.LEVEL3)
    cfg.episode_length_s = env.track.timeout
    env._position = lambda: torch.zeros(4, 2)
    env._finished = torch.zeros(4, dtype=torch.bool)
    env._failed = torch.tensor([False, True, False, False])
    env._play_outcomes = torch.zeros(4, dtype=torch.long)
    env.race = SimpleNamespace(update=lambda _: torch.tensor([True, False, False, True]))
    env.episode_length_buf = torch.tensor([300, 500, 9000, 9000])
    terminated, truncated = env._get_dones()
    assert terminated.tolist() == [True, True, False, True]
    assert truncated.tolist() == [False, False, True, False]
    assert env._play_outcomes.tolist() == [2, 1, 1, 9300]

    monkeypatch.setattr(DirectRLEnv, "step", lambda self, action: "step result")
    monkeypatch.setattr(DirectRLEnv, "close", lambda self: None)
    env.sim = SimpleNamespace(is_running=lambda: True)
    assert env.step(None) == "step result"
    env.sim.is_running = lambda: False
    with pytest.raises(KeyboardInterrupt):
        env.step(None)

    env.close()
    env.close()
    report = capsys.readouterr().out
    assert report.count("[G1 Play]") == 1
    assert "成功完賽  2 回合（50.00%）" in report
    assert "失敗  1 回合（25.00%）" in report
    assert "超時 (timeout)  1 回合（25.00%）" in report
    assert "平均完賽時間  93.00 秒" in report


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_ordered_lap_and_independent_reset(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu")
    assert not race.update(torch.zeros(2, 2)).any()
    # World 1 remains at start as world 0 completes a full lap.
    results = []
    for s in np.arange(0.10, track.length + 0.2, 0.1):
        xy = np.stack([track.frame(s)[0], np.zeros(2)])
        results.append(race.update(torch.tensor(xy, dtype=torch.float32)).clone())
    result = torch.stack(results)
    assert result[:, 0].sum() == 1 and result[:, 1].sum() == 0
    race.reset(torch.tensor([0]))
    assert race.gate.tolist() == [0, 0]
    # Crossing the start stripe backwards or jumping to the last gate cannot finish.
    for s in (-0.1, -1.0, 0.1, track.length - 2.0, 0.1):
        assert not race.update(torch.tensor([track.frame(s)[0].tolist()] * 2)).any()


def test_obstacles_and_friction_are_in_collision_asset():
    track = RaceTrack(RaceLevel.LEVEL3)
    stage = Usd.Stage.Open(track.usd_path())
    parts = {p.name.split("_")[0] for p in track.pieces if p.collision}
    assert {"Pillar", "Box", "Stair", "Rough", "Wave", "Hill", "Fence"} <= parts
    assert sum(p.name.startswith("Pillar") for p in track.pieces) == 5
    for material, friction in (("mud", 0.24), ("road", 1.0)):
        part = next(p for p in track.pieces if p.material == material and p.collision)
        prim = stage.GetPrimAtPath("/RaceTrack/" + part.name)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) == 8
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == pytest.approx(friction)
