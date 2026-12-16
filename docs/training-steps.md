# G1 LEVEL3 訓練計畫

## B.1｜巡航提速，保留柱林與彎道減速

從 12/16 18:06 A.2 的 `best_agent.pt` 續訓。A.2 回報 10 次有 9 次穿過柱林。用下列指令重新測量 1 m/s 巡航提示下的基準，與 B.1 同條件比較。

| 路段 | 前進提示 | 速度追蹤目標 | 額外速度分 |
|---|---|---|---|
| 未降速巡航 | 1.0 m/s | 1.3 m/s | 沿賽道切線計分，最高 1.8 |
| 柱林 | 最高 0.65 m/s | 原提示 | 0 |
| 曲率限速或偏航降速 | 低於 1.0 m/s | 原提示 | 0 |

加速分只在未跌倒、位於賽道內且尚未完賽時生效。維持 A.2 混合訓練、踩踏及恢復權重。訓練紀錄的 `Metrics/first_finish_s` 和 `Metrics/lap_speed_mps` 只統計完賽回合，後者以賽道長度除以首次完賽時間計算。

在伺服器專案根目錄依序執行，所有指令共用同一個 Bash 終端。

**1. 核對原模型並回放基準。** 記錄 Git SHA，確認下方輸出為 OK。若使用本機紀錄，把路徑前綴改成 `logs/`。關閉回放後在同一個終端繼續。

```bash
git rev-parse HEAD
base=logs/skrl/humanoid_gait_rl_g1/2026-12-16_18-06-50_ppo_torch/checkpoints/best_agent.pt
sha=60a0602a0481808cf36e98e9d9a00f76a95814dcbca7305cb235a93147f50a6d
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.0
```

**2. 短訓 300 次更新。** 核對載入 18:06 模型及 `params/env.yaml`，確認巡航提示 1.0、倍率 1.3、速度分權重 1.0、上限 1.8。回放短訓最後一個 checkpoint，確認起步穩定、柱林入口仍會減速，沒有增加撞柱或過彎滑倒。檢查 `Metrics/pedal_pairs_per_s`、`Metrics/lane_speed_mps` 和 `Metrics/target_error_xy`。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 300 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.0 agent.agent.learning_rate=0.0001
```

**3. 正式續訓。** 短訓確認能起步且雙腳仍有踩踏後，從同一份 A.2 原模型開始。PPO 設定值為 0.0001，載入 optimizer 和 KLAdaptiveLR 後以 TensorBoard 的實際學習率為準。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.0 agent.agent.learning_rate=0.0001
```

**4. 回放驗收。** 分別測試 `agent_12000.pt`、`agent_24000.pt` 和 `best_agent.pt`。基準與候選各跑 20 回合，記錄柱林通過、場外、跌倒、合法完賽及首次完賽秒數。通過終點時讀取 `LEVEL3 first_finish_s`。未完賽另計，避免只看成功回合。目標為柱林至少 16/20、完賽率不下降、平均合法完賽時間縮短至少 10%、配對圈速至少 1.7 圈/s。帶回 Git SHA、啟動指令、完整訓練目錄與回放紀錄。

```bash
read -r -p '回放模型路徑 ' model
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$model" \
  env.race_level=LEVEL3 env.forward_speed=1.0
```

## C｜定時隨機推擠

待環境支援定時隨機推擠後，從通過 B 驗收的模型續訓。目前上述指令均不會觸發推擠。

## 附錄 A.2｜保留步態與跌倒恢復（歷史重現）

重現這一輪請使用版本 `24ccf1c`。

17:08 模型末期約 99.73% 的時間倒地。本輪回到 16:15 A.1 的 `best_agent.pt`，以回報的約七成柱林通過率作為對照。維持 B2、1.2 m/s 巡航速度及原 PPO 設定，不加推擠。

- `RewardsCfg` 已設 `level3_reset_on_fall = False`、`level3_gait_fraction = 0.70`。512 個環境中 358 個沿用 A.1，跌倒立即重設。其餘 154 個及單環境回放都保留 140 秒回合。
- 恢復組倒地時每秒扣 4 分，停發直立分。動作變化與關節加速度懲罰降至 20%，有效權重分別為 −0.0006、−2.5×10⁻⁸。站起恢復原權重。
- 每回合首次跌倒後，腳接地且骨盆上升速度超過 0.1 m/s 給 0.5 分，隨後骨盆每抬高 1 m 給 3 分，只計新增高度至 0.72 m。腳支撐、骨盆距地至少 0.60 m、直立投影至少 0.85、垂直速率低於 0.5 m/s 持續 0.5 秒給 6 分，再沿賽道切線前進 1 m 給 8 分。每項事件每回合最多一次。

在伺服器專案根目錄依序執行，所有指令共用同一個 Bash 終端。

**1. 核對原模型並回放基準。** 記錄 Git SHA，確認下方輸出為 OK。若使用本機紀錄，把路徑前綴改成 `logs/`。關閉回放後在同一個終端繼續。

```bash
git rev-parse HEAD
base=logs/skrl/humanoid_gait_rl_g1/2026-12-16_16-15-28_ppo_torch/checkpoints/best_agent.pt
sha=21f55447cdb36e17df628d56725f52d2d28e398018702fc5e4b234d1ae8bba0c
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

**2. 短訓 300 次更新。** 共 7,200 步，涵蓋恢復組一個完整回合。核對 16:15 載入紀錄及 `params/env.yaml`，確認無 NaN。步態組仍會產生 `Episode_Termination/failed`。在恢復組超時時查看 `Metrics/recovery_trials`（有跌倒的回合數）、`Metrics/recovery_down_seconds`（全恢復組平均倒地秒數），以及跌倒回合中 `Metrics/recovery_pushed`、`Metrics/recovery_stood`、`Metrics/recovery_resumed` 的比例。無跌倒樣本時不判斷起身能力。另看 `Metrics/pedal_pairs_per_s` 與回放，確認踩踏仍在。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 300 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**3. 正式續訓。** 短訓確認能起步且雙腳仍有踩踏後，從同一份 A.1 原模型開始。PPO 設定值為 0.0001，載入 optimizer 和 KLAdaptiveLR 後以 TensorBoard 的實際學習率為準。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**4. 回放驗收。** 短訓先回放最後一個 checkpoint。正式訓練後分別測試 `agent_12000.pt`、`agent_24000.pt` 和 `best_agent.pt`。每組記錄 20 回合的起步跌倒、首次跌倒位置、雙腳踩踏與柱林通過次數。若踩踏接近零或反覆開局跌倒，保留 A.1 模型。另記跌倒後自行站起並續行的比例。分組後請使用 `Metrics/recovery_down_seconds`，整體跌倒比例混合了兩種回合。沒有跌倒樣本時，起身能力仍待驗證。帶回完整輸出目錄、啟動指令、Git SHA 和回放紀錄。

```bash
read -r -p '回放模型路徑 ' model
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$model" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

## 附錄 A.1｜跌倒立即重設（歷史重現）

僅在重現 A.1 時使用版本 `0daf612`，確認 `level3_reset_on_fall = True`。以下指令共用同一個 Bash 終端。獎勵與模式集中在 `config/g1/rewards.py`。LEVEL3 啟用 B2、骨盆高度及直立獎勵，巡航速度設為 1.2 m/s，彎道和柱林仍會降速。骨盆距地低於 0.45 m 或直立投影低於 0.5 即判跌倒。每次跌倒扣 4 分（權重 −200 × 0.02 秒），當步重設。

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
