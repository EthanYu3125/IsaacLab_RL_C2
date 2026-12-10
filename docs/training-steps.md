# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜先做 LEVEL2 基準回放

最新 LEVEL1 回放兩組各 20/20 完賽、約 7 秒，先選 −1.0 組。用該組實際完成驗收的 checkpoint 直接回放 LEVEL2，檢查直線步態能否轉移到環線。將路徑換成實際檔案。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 --seed 42 \
  --visualizer newton_gl --checkpoint /path/to/level1-checkpoint.pt env.race_level=LEVEL2
```

記下 checkpoint 檔名、完賽數／總回合，以及最常出問題的位置與現象，例如第一個彎道轉不過去、出彎後起步慢、跌倒後無法繼續。先完成回放，再依結果在 `Yu_stage2` 決定是否續訓及要改哪一項 reward。

每次手動下載 run 至本地 `logs/`，附訓練 SHA、起始 checkpoint 與回放結果。事件檔、`params/` 及 checkpoint 放在 Git 之外。
