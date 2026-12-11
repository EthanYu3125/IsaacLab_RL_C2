# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL3 延長學習回合

從避障 −2.0 組實際回放的 checkpoint 開始，保留柱林 reward，將訓練回合由 40 秒延長到 60 秒，先續訓 6,000 次。延長只用於訓練，正式回放維持 40 秒。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/pillar-minus2-checkpoint.pt
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 6000 \
  env.race_level=LEVEL3 env.level3_training_timeout_s=60.0 \
  env.rewards.pillar_proximity=-2.0
```

核對 `params/env.yaml` 的 `level3_training_timeout_s: 60.0`。以省略此覆寫的指令回放 20 回合，記通過第二排、通過全部柱林、跌倒、站起並重新前進和完賽的回合數。第二排通過與完整柱林通過分開記。

若仍常跌倒後趴住，下一輪再從同一份模型做手臂權重對照。固定其他設定，比較 `joint_deviation_arms=-0.1` 與 `0.0`。記下手部是否撐地、軀幹是否離地、站起後是否重新前進，以區分手臂活動增加與實際復原。
