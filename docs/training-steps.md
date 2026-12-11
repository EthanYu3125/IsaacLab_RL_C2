# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜比較第二排柱的掃描預警

目前第二排柱直到撞擊才出現明顯的高度及策略輸入變化。以同一模型、同一種子各回放一次，把高度掃描網格向前移 0.5 m 作為診斷對照。網格仍為 187 維，平常使用的預設偏移為 0.0。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/level3-model.pt
for offset in 0.0 0.5; do
  uv run isaaclab play --rl_library skrl --task "$task" --seed 42 \
    --num_envs 1 --visualizer newton_gl --checkpoint "$checkpoint" \
    env.race_level=LEVEL3 env.log_height_scan=true env.height_scan_forward_offset="$offset"
done
```

每次撞到第二排後可結束該次回放。比較撞前一秒的 `ahead_reach`（當下正前方覆蓋距離），以及 `ahead_rise` 和 `policy_range` 第一次明顯變化的步數。地面平坦時多個點高度相同，這時 `peak_range` 的起伏無法判定柱距。網格位移也會改變各觀測索引對應的位置，這輪以預警時間為主。
