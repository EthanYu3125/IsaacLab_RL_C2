# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL2 約六小時長訓

線速度權重 1.0 與 2.0 各跑 2,000 次更新，均為 0/20 完賽，回放未見明顯速度差異。長訓採用 Git 已有的預設權重：線速度 1.0、yaw 3.0、姿態 −1.0。從 `Yu_L1_agent_1.0/checkpoints/best_agent.pt` 開始。

512 個環境的兩次短訓，TensorBoard 首末事件相差約 557–563 秒。75,000 次更新估計約 5 小時 48–52 分鐘，預留其餘時間給啟動與存檔。共享 GPU 的使用情況會影響實際時長。

在自己的伺服器 clone 和 `tmux` 工作階段內執行。將 checkpoint 路徑改成實際檔案。

```bash
git rev-parse HEAD
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/Yu_L1_agent_1.0/checkpoints/best_agent.pt
sha256sum "$checkpoint" &&
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 75000 \
  env.race_level=LEVEL2
```

啟動後確認新 run 的 `params/env.yaml` 為 LEVEL2，且線速度、yaw、姿態權重分別為 1.0、3.0、−1.0。第一小時看實際速度、完賽訊號與 checkpoint 寫入。結束後各回放最後的週期 checkpoint 和 `best_agent.pt` 20 回合，記完賽數、模擬秒數或通過的檢查點數，以及跌倒或卡住位置。距離請標明公尺或圈數。

把 run 下載至本地 `logs/`，附 Git SHA、起始 checkpoint 雜湊與回放結果。事件檔及模型留在 Git 之外。
