# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL3 柱林避障對照

用 `2026-12-11_12-19-05_ppo_torch` 實際回放的同一份 checkpoint。兩組各續訓 2,000 次，只比較 `pillar_proximity` 的 0.0 與 −2.0。先記 Git SHA 和起始模型 SHA-256。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/level3-baseline.pt
for pillar_weight in 0.0 -2.0; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 2000 \
    env.race_level=LEVEL3 env.rewards.pillar_proximity="$pillar_weight" || break
done
```

核對 `params/env.yaml` 的權重，並確認候選的 `Episode_Reward/pillar_proximity` 有出現負值。各回放 20 回合，記下到達柱林、通過柱林及完賽數，另記撞柱和停住的回合數。若撞柱減少但機器人停在柱前，這組權重尚未達標。
