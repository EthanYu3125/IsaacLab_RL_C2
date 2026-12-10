# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜先驗收第一階段候選

從已下載的 run 對應的伺服器目錄，先回放 `agent_720000.pt` 和 `best_agent.pt`。在 repo 根目錄執行，將路徑換成實際檔案。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 --seed 42 \
  --visualizer newton_gl --checkpoint /path/to/agent_720000.pt env.race_level=LEVEL1
```

每個 checkpoint 至少記 20 回合，提供完賽數／總回合、完賽秒數、未完賽距離、碰欄、跌倒、逾時及 NaN。留一段成功和失敗回放，尤其觀察軀幹傾斜。優先選完賽率高的模型，再比完賽時間。

若要量化 reward 貢獻，用同一訓練 SHA、初始化方式和預算跑基準，兩個 sprint 權重設為零。若原候選有載入起始模型，基準須用同一份起始模型。先確認候選的原始啟動命令。

```bash
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --num_envs 512 --seed 42 --max_iterations 30000 env.race_level=LEVEL1 \
  env.rewards.sprint_progress=0.0 env.rewards.sprint_finish=0.0
```

每次手動下載 run 資料夾至本地 `logs/`，附訓練 SHA、啟動命令、起始 checkpoint 來源和逐回合結果。保留事件檔、`params/` 及待評估 checkpoint 在 Git 之外。第二、三階段各先回放上一階段入選模型，再依卡關位置安排續訓。
