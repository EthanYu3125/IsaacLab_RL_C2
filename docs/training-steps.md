# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜驗證 LEVEL2 權重預設

同步 `Yu_stage2` 並記下 Git SHA。此分支的共用 yaw 預設為 3.0，LEVEL1 驗收請使用 `Yu_stage1`。用同一份 LEVEL1 checkpoint 跑 10 次更新，訓練指令省略所有 reward 覆寫。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/Yu_L1_agent_1.0/checkpoints/best_agent.pt
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --checkpoint "$checkpoint" --num_envs 64 --seed 42 --max_iterations 10 \
  env.race_level=LEVEL2
```

確認訓練正常寫出 checkpoint，並檢查該次 `params/env.yaml`：`race_level: LEVEL2`、`flat_orientation_l2: -1.0`、`track_ang_vel_z_exp: 3.0`、`track_lin_vel_xy_exp: 1.0`。確認後再開始線速度對照。

## 短測通過後｜LEVEL2 線速度追蹤

Yaw 兩組各續訓 2,000 次後都能轉彎，完賽皆 0/20。這輪採用走得較遠的 yaw 3.0 設定。第二階段各組統一從 `Yu_L1_agent_1.0/checkpoints/best_agent.pt` 起跑，固定起始檔的 SHA-256、訓練種子與預算。本輪各跑 2,000 次，只比較線速度追蹤權重 1.0、2.0。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/Yu_L1_agent_1.0/checkpoints/best_agent.pt
for linear_weight in 1.0 2.0; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 2000 \
    env.race_level=LEVEL2 \
    env.rewards.track_lin_vel_xy_exp="$linear_weight" || break
done
```

各回放 20 回合，記完賽數、未完賽時通過的檢查點數及碰欄或跌倒。順手記一句「直道走得慢」或「主要時間花在停下轉向」。候選應增加有效進度，同時維持可過彎的步態。

實驗期間用 CLI 覆寫測試權重。線速度權重定案後，將 LEVEL2 入選值寫入 `rewards.py` 的分支預設，並用省略 reward 覆寫的命令核對 `params/env.yaml`。

每次手動下載 run 至本地 `logs/`，附訓練 SHA、起始 checkpoint 與回放結果。事件檔、`params/` 及 checkpoint 放在 Git 之外。
