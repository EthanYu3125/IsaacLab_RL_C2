# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL2 轉向續訓

`Yu_L1_agent_1.0` 直接回放 LEVEL2 為 0/20 完賽，觀察到轉彎困難與跌倒後未能恢復。切至 `Yu_stage2`，或從已驗收的第一階段提交建立該分支。兩組從同一份直線 checkpoint 各續訓 1,000 次更新，只比較 yaw 追蹤權重 2.0 與 3.0。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/Yu_L1_agent_1.0.pt
for yaw_weight in 2.0 3.0; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 1000 \
    env.race_level=LEVEL2 env.rewards.track_ang_vel_z_exp="$yaw_weight" || break
done
```

各回放 20 回合，記錄完賽數、第一個彎道通過數，以及未完賽時最遠到哪個檢查點。記下跌倒多發在入彎、彎中或出彎，並留意是否轉過頭、原地轉不停，或轉正後仍無法前進。

每次手動下載 run 至本地 `logs/`，附訓練 SHA、起始 checkpoint 與回放結果。事件檔、`params/` 及 checkpoint 放在 Git 之外。
