# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL3 手臂偏移短對照

長訓的模型在柱林前就出現跌倒，事件檔也有非有限值。從避障 −2.0 的短訓回放 checkpoint 重開，沿用避障權重及正式 40 秒回合。兩組各續訓 2,000 次，只改手臂偏移懲罰。記下 Git SHA 和起始 checkpoint SHA-256。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/pillar-minus2-short-checkpoint.pt
for arm_weight in -0.1 0.0; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations 2000 \
    env.race_level=LEVEL3 env.rewards.pillar_proximity=-2.0 \
    env.rewards.joint_deviation_arms="$arm_weight" || break
done
```

訓練時查看 reward、policy loss、policy standard deviation，若出現 NaN 或 Inf，保留第一筆異常的步數與完整終端紀錄，停止該組並檢查。各回放 20 回合，記到達柱林、通過第二排、通過整段柱林數。跌倒時再記有無撐地、站起及恢復前進。
