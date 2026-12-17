# G1 C.2.2 平衡優先續訓

## 從 18:16:58 的 best_agent.pt 續訓

同一模型在原柵欄完賽 10/20，直接出界 9 次、卡腿後出界 1 次。1.30 m 實牆重測完賽 9/10，另一次在泥地牆邊蜷腿倒地後未能起身。兩種場地分開比較。續訓先保留實牆、原巡航與 307 個跑步環境，不加推擠。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_18-16-58_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c2_stage=2 env.rewards.c2_balance_first=true
```

確認終端顯示 `[C.2.2] balance_first pause=0.5s ramp=1.0s` 和 `drills=128`。沿用 seed 42、512 個環境及每 1,200 步存檔。參數在 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py)。關閉 `c2_balance_first` 可重現舊版起身規則。

首次重設時核對 `curl_envs`。上述設定應列出 384 至 402，包含上次在第 30,843 步顯示 `seated` 的 388。若不符，請保留啟動訊息與該輪 `params/env.yaml`。

### 失穩隔離

預設啟動訊息為 `invalid_window=400 simultaneous_limit=6 num_envs=512 balance_first=True`。根部線速度與角速度同時超過 15 m/s、80 rad/s，或物理狀態或獎勵出現非有限值時，依下列規則處理。

- 專練與自然跌倒組分環境追蹤。不同環境可在 400 步內各自重設。同一步有 1 至 5 個符合隔離條件的環境時，各扣 4 分後重設。累計數量看 `Metrics/invalid_drill_resets_total` 和 `Metrics/invalid_recovery_resets_total`。
- 同一環境間隔不超過 400 步再次失穩會停止訓練，`stop=repeat` 會列出編號與前次步數。同一步達總環境數的 1% 時觸發 `stop=simultaneous`，門檻由 `level3_abort_invalid_fraction` 向上取整，最少 2 個。
- 單環境回放或保留跑步組失穩仍會停止。動作或觀測出現 NaN／Inf 也會停止。保留完整 `isolated` 與 `stop=` 訊息以追查原因。

### 起身獎勵與分組

- 半秒內保持高度、直立、落腳和軀幹離地，允許原地調整及短暫騰空。動態判定由須前進 0.30 m 改為後退不超過 0.30 m。每次起身先暫停步態分 0.5 秒，再用 1 秒恢復。從暫停結束的位置算續跑 1 m，恢復完整步態分後才發續跑獎勵。
- 平衡分 4 → 6，角速度懲罰 −0.25 → −0.35。起身高位與暫停期水平速度超過 0.8 m/s 才額外扣分，每秒最多 2 分。首次站起後穩定滿 0.5／1／2 秒加 3／5／7 分，兩秒內再跌倒扣 8 分，續跑分 12 → 6。正常跑步速度提示不變。
- 77 個倒地專練中保留 58 個一般姿態，19 個改成泥地左右牆邊仰躺蜷腿，限時 8 秒。實際卡住姿勢與位置未知，這是近似情境。另有 51 個蹲起專練與 77 個自然跌倒環境。

## 對照回放

下方回放原模型。新模型只替換 checkpoint 路徑。兩者都開啟相同判定，各跑 20 回合，記錄完賽、出界、起身後兩秒內再跌倒與卡住地點。另在指令末尾加 `env.rewards.level3_drill_replay=true` 可只測蜷腿，確認終端 `start=curl`。記錄 `stood=0` 的失敗次數，成功時比較首次起身秒數 `first_stand_s`。此專練不計完賽。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_18-16-58_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c2_stage=2 env.rewards.c2_balance_first=true
```

確認終端顯示 `[LEVEL3] boundary=solid walls width=2.50 m`。訓練和回放預設都使用實牆。要還原舊場地，在指令尾端加 `env.level3_solid_walls=false`，應顯示 `boundary=original fences`。此開關只影響 LEVEL3。

先比較自然跌倒組的 `Metrics/recovery_refell_2s`、`stable_2s` 與 `resumed`，兩秒指標只計 `observed_2s` 有完整追蹤的首次起身。蜷腿組另看 `Metrics/curl_stood`、`curl_down_seconds` 和 `curl_resumed`。新舊判定不同，請用相同回放設定選模，並檢查完賽率和時間。

## 與 Yu_stage3 的 L3 差異（平衡優先續訓前）

對照 `Yu_stage3` 的 `32b3a1f`、其訓練文件，以及本輪改牆前 `Yu_stage3_round` 的 `b9cfdf1` 和 18:16:58 訓練參數。

| 項目 | Yu_stage3 | 目前 C.2.2 |
|---|---|---|
| 兩側邊界 | 兩道橫桿和立柱，底部及桿間有空隙 | 本輪才改成落地實牆，每側 111 段。牆厚 12 cm 向外延伸，從牆底量高 1.30 m，比一般路面高 1.26 m |
| 場地與物理 | 全長約 110.66 m、淨寬 2.5 m，五根柱及混合地形 | 路線、關卡、坡丘、波浪、粗糙地、階梯、箱格、泥地摩擦、G1 碰撞與物理求解設定均相同 |
| 觀測與動作 | 310 維觀測含 187 點掃描，37 維動作，比例 0.5 | 定義不變。新牆的可見外形、碰撞與掃描共用幾何，靠牆時的高度讀值可能改變 |
| 速度與導航 | 文件指令沿用自動巡航，L3 最高提示約 3.32 m/s | 18:16:58 巡航提示 1 m/s，直道獎勵目標 1.3 m/s。前視 1.5 m、柱林與彎道降速、偏航限制和檢查點順序不變 |
| 回合與完賽 | 140 秒到時重設，依序通過檢查點即記完賽 | 正常單環境回放仍為 140 秒。首次過終點時須未倒地。訓練另分跌倒重設、自然恢復與 8 秒專練，C.2.2 不推擠 |
| 訓練獎勵 | 該分支文件用柱距權重 −2、直立前進權重 0 或 0.5 | 柱距權重 0、賽道切線前進權重 1。加入踩踏、平衡、起身、續行與再跌倒獎懲，另有數值失穩保護 |

兩版都沒有一出界就終止的 L3 規則。回放的完賽旗標不會自動排除曾出界後回到賽道的案例，請將出界另行記錄。正式賽場若仍使用原柵欄，兩種場地的結果須分開比較。

舊版 C.2.2 的訓練指令及判定詳見 Git 版本 `4b00772`。本輪請保留 Git SHA、指令、事件檔和逐回合回放結果。
