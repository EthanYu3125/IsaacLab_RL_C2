# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL2 線速度追蹤

Yaw 兩組各續訓 2,000 次後都能轉彎，完賽皆 0/20。先用約走到 2/5 圈的 yaw 3.0 組作為起點。兩組從 B 組同一份回放 checkpoint 各續訓 2,000 次，固定 yaw 3.0，只比較線速度追蹤權重 1.0、2.0。把路徑換成實際檔案。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/yaw-B-checkpoint.pt
for linear_weight in 1.0 2.0; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 2000 \
    env.race_level=LEVEL2 env.rewards.track_ang_vel_z_exp=3.0 \
    env.rewards.track_lin_vel_xy_exp="$linear_weight" || break
done
```

各回放 20 回合，記完賽數、未完賽時通過的檢查點數及碰欄或跌倒。順手記一句「直道走得慢」或「主要時間花在停下轉向」。候選應增加有效進度，同時維持可過彎的步態。

每次手動下載 run 至本地 `logs/`，附訓練 SHA、起始 checkpoint 與回放結果。事件檔、`params/` 及 checkpoint 放在 Git 之外。
