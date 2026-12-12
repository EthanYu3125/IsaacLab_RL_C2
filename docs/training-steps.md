# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜先提高 LEVEL3 到達柱林率

兩組從避障 −2.0 短訓的同一份回放 checkpoint 開始，各續訓 2,000 次。固定避障 −2.0、手臂 −0.1、原速度命令與 140 秒回合。只比較直立前進項 0.0 與 0.5。

LEVEL3 訓練與回放固定在 140 秒時自動重設。跌倒、碰撞、卡住、越線均繼續當前回合；合法越線保留為紀錄。競賽比較仍另外統計 40 秒內的表現。回合時限在建立環境時套用，若保存的 YAML 仍顯示初始值，以實際回放步數核對，140 秒約為 7,000 個控制步。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/pillar-minus2-short-checkpoint.pt
for speed_weight in 0.0 0.5; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 2000 \
    env.race_level=LEVEL3 env.rewards.pillar_proximity=-2.0 \
    env.rewards.joint_deviation_arms=-0.1 env.rewards.level3_forward_speed="$speed_weight" || break
done
```

核對 `params/env.yaml`，並確認候選的 `Episode_Reward/level3_forward_speed` 有正值。每組回放 20 回合，記下到達柱林數、抵達的模擬時間、柱林前跌倒數與通過第二排數。候選要更早或更常抵達，且維持柱林前穩定性。若 TensorBoard 出現 NaN 或 Inf，保留首次異常的步數與終端紀錄。
