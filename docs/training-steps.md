# G1 C.2.2 起身穩定訓練

## 本輪先重測 L3 實牆

使用 12/17 18:16:58 的 `best_agent.pt`，不需重訓。原柵欄回放 20 回合，完賽 10 次、直接出界 9 次、腿卡柵欄後出界 1 次。重測時沿用相同模型和回放設定，按相同三類記錄 20 回合，另記撞牆後卡住或越牆的地點。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_18-16-58_ppo_torch/checkpoints/best_agent.pt env.rewards.c2_stage=2
```

確認終端顯示 `[LEVEL3] boundary=solid walls width=2.50 m`。訓練和回放預設都使用實牆。要還原舊場地，在指令尾端加 `env.level3_solid_walls=false`，應顯示 `boundary=original fences`。此開關只影響 LEVEL3。

## 與 Yu_stage3 的 L3 差異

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

## C.2.2 續訓設定

在伺服器專案根目錄執行。沿用 C.1 任務入口，`env.rewards.c2_stage=2` 啟用 C.2.2。起始模型選 C.2.1 的 `agent_91200.pt`，同輪的 `agent_97200.pt` 可作對照。兩者尚未獨立回放排名。

### 短訓驗證第 2409 步的中斷

從 C.2.1 原始模型重新短訓。300 次更新共 7,200 步，涵蓋上次中斷點及首批完整自然跌倒回合。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_16-32-12_ppo_torch/checkpoints/agent_91200.pt env.rewards.c2_stage=2
```

觀察是否順利存到 `agent_7200.pt`、回合統計是否有限、Value loss 是否出現持續尖峰。若出現 `isolated recovery reset`，保留整行。單一自然跌倒或專練環境可以提前重設，當步給 −4 分。根部速度同時超過 15 m/s 和 80 rad/s 即提前觸發。這兩個試驗門檻取自本次失穩前的紀錄。若 400 步內再次觸發、多個環境同時觸發、保留步態組或單環境回放觸發，程式會停止。輸入動作或送給策略的觀測含 NaN／Inf 也會停止。

### 正式訓練

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_16-32-12_ppo_torch/checkpoints/agent_91200.pt env.rewards.c2_stage=2
```

確認終端出現 `[C.2.2] drills=128`。LEVEL3、seed 42、5,000 次更新，共 120,000 步。每 1,200 步存檔。

| 512 個環境 | 數量 | 重設方式 |
|---|---:|---|
| 保留跑步 | 307 | 正常起跑，跌倒重設 |
| 自然跌倒 | 77 | 正常起跑，跌倒後繼續，140 秒結算 |
| 蹲起專練 | 51 | 34 深蹲、17 前後傾半蹲，8 秒 |
| 倒地專練 | 77 | 隨機仰躺、俯臥、左右側躺或坐姿，8 秒 |

本輪不推擠。保持巡航提示與柱林、彎道降速。分組、獎勵及門檻在 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py) 的 `RewardsCfg`。環境建立時依序套用 `c2_weights` 和 `c2_stability_weights`。若 `env.yaml` 保留初始化前的數值，以終端的階段、專練數量與生效權重核對。

## 站穩與續跑

骨盆至少 60 cm 且軀幹無明顯接觸力，維持 0.5 秒。任一路徑成功後，用 0.5 秒恢復踩踏與速度獎勵。站起後沿賽道再前進 1 m 且姿態達標、有腳落地，才記續跑。

- 靜態要求直立投影至少 0.85、垂直速度絕對值低於 0.5 m/s，持續有腳承重。
- 動態要求直立投影至少 0.80、沿賽道切線淨前進至少 0.30 m。25 步中至少 5 步腳部承重，連續騰空最多 6 步，最後一步也要落腳。
- 首次站起後連續保持高度、直立、軀幹無明顯接觸且騰空不超時，滿 0.5／1／2 秒各加 2／3／5 分。兩秒內再次跌倒扣 5 分。各事件每回合只計一次。

## 起始模型回放與選模

下方可直接回放起始模型作基準。驗收新模型時，替換成新輸出目錄與檔名。預設正常起跑，專練回放在指令最後加 `env.rewards.level3_drill_replay=true`。兩種回放各 20 回合。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_16-32-12_ppo_torch/checkpoints/agent_91200.pt env.rewards.c2_stage=2
```

| 觀察重點 | 檢查方式 |
|---|---|
| 完賽率 | 終端的 `race_finished` 為自然跌倒組完賽數／結束回合數。異常提前重設計未完賽，可能分批結算。`finished_after_fall` 僅看首次完賽前曾跌倒的回合。跨批加總分子及分母，分母為 0 時不計。單一模型另看回放的 `LEVEL3 finished` |
| 起身穩定 | TensorBoard 的 `Metrics/recovery_*` 看自然跌倒，`floor_*` 看倒地專練，`squat_*`、`lean_*` 看蹲起。比較 `stood`、`resumed`、`dynamic_stands`、`static_stands` |
| 二次跌倒 | 先確認 `observed_2s > 0`。`stable_2s` 和 `refell_2s` 只計首次站起後有完整兩秒紀錄的樣本。短暫失穩但未跌倒可能兩者都未達成 |
| 跑步與數值穩定 | 比較柱林通過率、完賽時間、`Loss / Value loss`、`Metrics/invalid_drill_resets_total` 和 `Metrics/invalid_recovery_resets_total`。保留重設整行與 `pre_physics_oldest_first` 最近四步的動作、關節速度及根部速度 |

保留 Git SHA、指令、參數、訓練終端、事件檔及逐回合回放結果。C.2.1 舊指令見 Git 版本 `35dcecf`。C.2.3 待穩定度驗收後再啟用。
