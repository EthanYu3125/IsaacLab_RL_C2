# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜檢視第二排柱的既有掃描

回放會穿過第一排空隙，接著撞上第二排正前方的柱子。固定競賽的掃描器與觀測定義，回放時只開啟紀錄。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --seed 42 --num_envs 1 --visualizer newton_gl --checkpoint /path/to/level3-model.pt \
  env.race_level=LEVEL3 env.log_height_scan=true
```

保留碰撞前一秒的 `height_scan` 輸出。用 `ahead_reach` 判斷正前方覆蓋距離，並記下 `ahead_rise` 與 `policy_range` 開始變化的步數。下一輪的 reward 設計需沿用現有觀測。
