# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL3 約 5–6 小時長訓

用避障 −2.0 組實際回放的 checkpoint，保留避障權重，訓練回合 60 秒，正式回放 40 秒。先前有避障 reward 的 2,000 次更新約 31 分鐘，6,000 次約 1 小時 34 分鐘。依該速度，約 20,000 次正式更新可接近目標。因回合時限和共用 GPU 負載會影響速度，先以相同設定跑 500 次測速，再從同一份起始模型啟動正式長訓。

在個人 clone 的 Bash 或 tmux 執行，總預算含測速，目標約 5 小時 30 分鐘。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/pillar-minus2-checkpoint.pt
budget_seconds=19800
reserve_seconds=300
calibration_updates=500

train_level3() {
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations "$1" \
    env.race_level=LEVEL3 env.level3_training_timeout_s=60.0 \
    env.rewards.pillar_proximity=-2.0
}

if [ "$(git branch --show-current)" = Yu_stage3 ] &&
   git rev-parse HEAD && sha256sum "$checkpoint"; then
  start=$SECONDS
  if train_level3 "$calibration_updates"; then
    elapsed=$((SECONDS - start))
    remaining=$((budget_seconds - reserve_seconds - elapsed))
    if (( elapsed > 0 && remaining > 0 )); then
      iterations=$((remaining * calibration_updates / elapsed))
      if (( iterations > 0 )); then
        printf 'Calibration: %s seconds, main run: %s updates\n' "$elapsed" "$iterations"
        train_level3 "$iterations"
      fi
    fi
  fi
fi
```

核對 `params/env.yaml` 的 `level3_training_timeout_s: 60.0`。以省略此覆寫的指令回放 20 回合，記通過第二排、通過全部柱林、跌倒、站起並重新前進和完賽的回合數。第二排通過與完整柱林通過分開記。

若仍常跌倒後趴住，下一輪再從同一份模型做手臂權重對照。固定其他設定，比較 `joint_deviation_arms=-0.1` 與 `0.0`。記下手部是否撐地、軀幹是否離地、站起後是否重新前進，以區分手臂活動增加與實際復原。
