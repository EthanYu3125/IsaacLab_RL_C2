# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜第一階段姿態對照

`agent_720000.pt` 人工記錄 20/20 完賽，常見後仰、左腳橫向支撐、右腳點地推進。記錄的約 14 秒與 LEVEL1 的 10 秒模擬時限有差異。先確認回放關卡、Git SHA、合法完賽旗標，以及時間是否用 `控制步數 × step_dt` 計算。

兩組從同一份 `agent_720000.pt` 各續訓 1,000 次更新，唯一 reward 差異是姿態權重。將路徑改為實際 checkpoint；分開保存兩組輸出。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/absolute/path/to/agent_720000.pt
for posture_weight in -1.0 -1.5; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 1000 \
    env.race_level=LEVEL1 env.rewards.sprint_progress=0.5 \
    env.rewards.sprint_finish=1.0 env.rewards.flat_orientation_l2="$posture_weight" || break
done
```

核對兩組啟動時載入同一 checkpoint，並從 `params/env.yaml` 確認權重。各回放 20 回合，記錄完賽數、模擬時間中位數及後仰程度。順手記下左右腳是否輪流承重。候選須減少持續後仰，並維持完賽率及相近的完賽時間。

每次手動下載 run 資料夾至本地 `logs/`，附訓練 SHA、啟動命令、起始 checkpoint 來源和逐回合結果。保留事件檔、`params/` 及待評估 checkpoint 在 Git 之外。第二、三階段各先回放上一階段入選模型，再依卡關位置安排續訓。
