# G1 LEVEL3｜C.c 柱林減速與 C.d 起身朝向

兩輪**獨立續訓**，各自從 12/17 21:36:03 的 `best_agent.pt` 開始。已核對其策略權重與同輪 `agent_3600.pt` 相同。C.d 不接續 C.c 的輸出。

兩輪均沿用 C.2.2 平衡優先版、seed 42、512 個環境、1.30 m 實牆與 1 m/s 巡航提示，不加推擠。因上一輪後期完賽率下降，先各跑 600 次更新（14,400 步），每 1,200 步存檔。參數與註解見 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py)，權重見[獎勵表](reward-reference.md)。

## C.c｜進入柱林前減速

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 600 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cc
```

確認終端顯示 `[C.c] pillar braking target=0.55 m/s`。記下這輪生成的輸出目錄。

- 骨盆到最近柱體外框的水平距離從 2.0 m 縮至 0.8 m 時，逐步把訓練速度目標上限從 1.3 降至 0.55 m/s，並減少額外前進分。保留更低的彎道與偏航提示。
- 沿賽道超速按平方扣分。再用當前速度預測 0.2、0.4 秒後的柱距，若正在逼近且預測間距小於 0.40 m，額外扣分。保留側移避障空間。
- 核對 `Metrics/cc_zone_mps` 與 `Metrics/cc_risk_fraction`。前者是柱旁有效步的平均正向速度，後者是其中預測距離過近的比例。實際撞柱、停滯和柱林通過次數另由回放記錄。掃描範圍較短，須確認其他直道沒有一起變慢。

## C.d｜調整朝向再起身

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 600 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cd
```

確認終端顯示 `[C.d] pre-lift alignment tolerance=30.0 deg`。沿用原柱林設定。

- 一般倒地專練隨機旋轉開局方向 ±180°，牆邊蜷腿、蹲起與正常起跑沿用原姿態。
- 以賽道中心線前方約 1.5 m 的導航點為目標。骨盆首次升至 55 cm 前，方向誤差須連續 0.12 秒在 ±30° 內，跨越時也要對準。首次站穩仍對準才有額外加分。允許先站起再修正，原本的站穩與續跑判定不變。
- 比較 `Metrics/cd_prepared_rate`（抬升前對準比例）與 `Metrics/cd_stand_error_deg`（首次站穩時的平均角度誤差）。專練另看 `Metrics/drill_cd_prepared_rate` 和 `Metrics/drill_cd_stand_error_deg`。同時檢查 `recovery_down_seconds`、`recovery_refell_2s` 和 `recovery_resumed`，避免為轉向而長時間倒地。

## 同條件回放

先用下列指令測基準，再把 checkpoint 換成對應輪次的輸出。每輪先比較 `agent_3600.pt`、`agent_7200.pt`、`agent_14400.pt` 和 `best_agent.pt`，相同策略可略過。每個入選模型正常起跑 20 回合，記錄合法完賽數、成功回合平均時間、出界及失敗位置。

### C.c 基準回放

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cc
```

### C.d 基準回放

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cd
```

兩輪均保留原始策略輸入與關節控制。回放使用相同的階段選項，方便對照指標。沒有符合條件的步或事件時，不輸出該比例。若要加測原柵欄，兩個對照指令都加 `env.level3_solid_walls=false`，結果分開記錄。

確認啟動時 `balance_first=True`、`drills=128`、`curl_envs` 為 384 至 402。失穩仍依環境分開追蹤，400 步內同一環境重複失穩或同一步達 6 個環境時停止。保留 Git SHA、輸出目錄、終端、事件檔與回放紀錄。舊版平衡優先指令見 Git 版本 `fb1008f`。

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
