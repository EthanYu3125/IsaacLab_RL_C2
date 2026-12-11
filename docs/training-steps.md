# G1 訓練操作

| 階段 | Git 分支 | 截止（台北時間） | 任務 |
|---|---|---|---|
| 1 | `Yu_stage1` | 12/12 中午 | LEVEL1，10 m 直線 |
| 2 | `Yu_stage2` | 12/15 下午 | LEVEL2，50 m 環線 |
| 3 | `Yu_stage3` | 12/18 下午 | LEVEL3，混合地形 |

在共用伺服器使用自己的 clone 或 worktree。每輪先確認分支乾淨，再用 `git pull --ff-only` 同步並記錄 `git rev-parse HEAD`。推送只用該階段分支，遇分歧先整合隊友提交。

## 本輪｜LEVEL3 約兩小時基準續訓

用實際在 LEVEL2 通過 20/20 回放的長訓 checkpoint。原紀錄的雜湊是 LEVEL1 起始模型；若未記回放檔名，先在 LEVEL2 驗收 `agent_1800000.pt` 或 `best_agent.pt`，再填入下方路徑。

在共用伺服器的個人 clone 內切到 `Yu_stage3` 並同步，於 `tmux` 執行。先跑 500 次校速，再從同一份 LEVEL2 checkpoint 啟動正式續訓。總預算含校速，另留 5 分鐘給第二次啟動和存檔。沿用線速度 1.0、yaw 3.0、姿態 −1.0，建立比較柱林避障的基準。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
checkpoint=/path/to/verified-level2-model.pt

train_level3() {
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$checkpoint" --num_envs 512 --seed 42 --max_iterations "$1" \
    env.race_level=LEVEL3
}

if [ "$(git branch --show-current)" = Yu_stage3 ] && git rev-parse HEAD && sha256sum "$checkpoint"; then
  start=$SECONDS
  if train_level3 500; then
    elapsed=$((SECONDS - start))
    if (( elapsed > 0 && elapsed < 6900 )); then
      iterations=$(((6900 - elapsed) * 500 / elapsed))
      if (( iterations > 0 )); then
        printf 'Calibration: %s seconds, main run: %s updates\n' "$elapsed" "$iterations"
        train_level3 "$iterations"
      fi
    fi
  fi
fi
```

實際時長會受共享 GPU 負載影響。核對新 run 的關卡與權重，再回放正式訓練的 checkpoint 20 回合，記錄完賽數、到達與通過柱林數、首次碰撞位置、跌倒後能否站起。把結果和訓練紀錄下載到 `logs/`。
