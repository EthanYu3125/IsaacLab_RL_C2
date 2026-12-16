# G1 LEVEL3 訓練計畫

以 12/15 22:39 的 `best_agent.pt` 為基準。這組模型曾通過柱林並完跑一次。每階段回放 20 回合，暫以 16 回合成功為晉級門檻，保留各階段最佳模型供下一階段續訓。

| 階段 | 訓練方式 | 成功條件 |
|---|---|---|
| A.1 跌倒重設 | 從 22:39 續訓，跌倒立即重設，不推擠 | 保留交替踩踏，站立穿過柱林並繼續前進 |
| A.2 跌倒不重設 | 從通過 A.1 的模型續訓，倒地按秒扣分，不推擠 | 保留柱林通過率，另記倒地秒數、起身及續行次數 |
| B 完成 LEVEL3 | 從 A 續訓，保留柱林，練習完整賽道，不加推擠 | 在回合時限內依序通過檢查點並觸發完賽判定 |
| C 受推後恢復 | 從 B 續訓，規劃在 LEVEL3 每隔固定時間施加方向和力道隨機的水平推擠 | 受推後保持平衡或跌倒後自行站起，恢復沿賽道前進並完賽 |

C 階段分開記錄受推未倒、跌倒後成功續跑及跌倒後未恢復的次數。若沒有跌倒樣本，另提高推擠強度測試起身能力。定時推擠尚待實作。

## A｜保留 22:39 步態並穿過柱林

### A.1｜跌倒立即重設（預設）

在伺服器專案根目錄依序執行以下 Bash 指令。獎勵與模式集中在 `config/g1/rewards.py`。LEVEL3 啟用 B2、骨盆高度及直立獎勵，巡航速度設為 1.2 m/s，彎道和柱林仍會降速。骨盆距地低於 0.45 m 或直立投影低於 0.5 即判跌倒。每次跌倒扣 4 分（權重 −200 × 0.02 秒），當步重設。

**1. 核對原模型並回放基準。** 記錄 Git SHA，確認下方輸出為 OK。若使用本機紀錄，把路徑前綴改成 `logs/`。關閉回放後在同一個終端繼續。

```bash
git rev-parse HEAD
base=logs/skrl/humanoid_gait_rl_g1/2026-12-15_22-39-09_ppo_torch/checkpoints/best_agent.pt
sha=06c814070684600770b6fa1fe4a5e54d176e86a496c567ec3c688f0ef621646c
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

**2. 短訓 300 次更新。** 共 7,200 步，足以涵蓋一個 140 秒的完整回合。確認載入 22:39，跌倒會立即重設，獎勵無 NaN。檢查 `Metrics/pedal_left_turns_per_s`、`Metrics/pedal_right_turns_per_s`、`Episode_Termination/failed` 和 `Episode_Reward/upright`。用下方回放指令比較起步前三秒及柱林前的姿態。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 300 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**3. 正式續訓。** 短訓確認能起步且雙腳仍有踩踏後，從同一份 22:39 原模型開始。PPO 設定值為 0.0001，載入 optimizer 和 KLAdaptiveLR 後以 TensorBoard 的實際學習率為準。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**4. 回放驗收。** 分別測試正式訓練的 `agent_12000.pt`、`agent_24000.pt` 和 `best_agent.pt`。每組記錄 20 回合的起步跌倒、首次跌倒位置、雙腳踩踏與柱林通過次數。若踩踏接近零或反覆開局跌倒，先保留 22:39 基準。帶回完整輸出目錄、啟動指令、Git SHA 和回放紀錄。

```bash
read -r -p '回放模型路徑 ' model
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$model" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

### A.2｜跌倒不重設，按倒地時間扣分

通過 A.1 後，在 `RewardsCfg` 將 `level3_reset_on_fall` 改為 `False`，訓練與回放使用同一設定。跌倒時停用單次終止扣分，改用 `fallen_time = -4.0`。每步扣 0.08 分，倒地 2 秒共扣 8 分，恢復站立即停止，重複跌倒按累計時間計算。回合在 140 秒後重設。用 `Metrics/fallen_fraction` 乘以回合秒數估算平均倒地時間。

## B｜從通過 A.2 驗收的模型續訓，完成 LEVEL3

沿用 A.2 的 LEVEL3 設定。B 更換起始模型，驗收範圍延伸到終點。

```bash
read -r -p '通過 A.2 驗收的模型路徑 ' model_a
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 \
  --checkpoint "$model_a" env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

## C｜定時隨機推擠

待環境支援定時隨機推擠後，從通過 B 驗收的模型續訓。目前上述指令均不會觸發推擠。
