# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜定位 LEVEL3 柱林撞擊

`2026-12-11_12-19-05_ppo_torch` 的回放在 LEVEL2 為 20/20，在 LEVEL3 為 0/20，仍在柱林撞柱翻倒。保留該次回放的 checkpoint 檔名、雜湊與 Git SHA。

穿過第一排空隙後會撞上正前方的第二排柱。用同一模型回放，錄下碰撞前約一秒的畫面與終端 `height_scan` 行。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --num_envs 1 --visualizer newton_gl --checkpoint /path/to/level3-model.pt \
  env.race_level=LEVEL3 env.log_height_scan=true
```

每五步輸出一次。看第二排碰撞前 `ahead_rise` 是否升高、`peak_range` 還剩多少公尺，以及 `policy_range` 是否有起伏。原始高度升高但策略值一直貼在同一個裁切上限或下限時，先檢查觀測縮放。若足夠早就有起伏但仍直撞，再做避障 reward 對照。
