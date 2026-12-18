# G1 LEVEL4｜回放 stage3.3_huang 的 Level3 場地

在目前的 G1 任務加上 `env.race_level=LEVEL4` 即可切換，省略時 C1 任務仍使用 Level3。以下以 D0 的 `best_agent.pt` 為例，比較其他模型只需更換 `--checkpoint`。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.race_level=LEVEL4 env.rewards.c_variant=d0
```

- 啟動時確認 `[LEVEL4]`、`cruise=1.00 m/s`、`fall_resets=0/1`、`timeout=140.0s`。訓練用 512 個環境時應顯示 `fall_resets=0/512`。以啟動訊息確認實際套用的設定。
- 場地取自 `stage3.3_huang@9b87cb1`。寬 3.5 m，柱林共 5 排 9 根，柵欄有 0.91 m 高連續碰撞牆。保留來源的地形與摩擦。
- 沿用本分支 Level3 單向導航、觀測、動作、起身與計時規則。直道巡航指令 1 m/s，柱林降至 0.65 m/s，彎道與偏航保留原減速。速度追蹤獎勵的倍率不會寫入指令。
- 跌倒後繼續起身。單環境正常起跑，D0 訓練時 384 個正常起跑、128 個起身專練。正常回合限時 140 秒，專練限時 8 秒，數值失穩保護仍有效。回放成績與 Level3 分開統計。

## LEVEL3｜D8、D9、D10 最後三組對照

三案已完成訓練，接下來進行[固定模型回放](#選模與驗收)。先篩選合法完賽率達 70% 的模型，再選成功回合平均時間最短者。以下保留原訓練指令，三案各自從 D0 的 `best_agent.pt`（第 3,600 步）續訓 300 次更新（7,200 步），每 1,200 步存檔。沿用 seed 42、512 個環境、D0 專練分布、1.30 m 實牆、140 秒時限與 1 m/s 巡航提示。詳見[訓練結果](reward-training-log.md#d8-至-d10-訓練結果)和[權重](reward-reference.md)。

### D8｜降低正面撞柱速度

沿目前速度預測 0.40 秒。只有預測柱距小於 0.40 m 且朝柱速度超過 0.50 m/s 才扣分。觀察撞柱後跌倒及柱林通過率。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=d8
```

### D9｜縮短長時間起身

跌倒後的前 5 秒維持原扣分，至第 10 秒逐漸加重。保留地面調姿自由。觀察起身超過 10 秒未完成的回合及再跌倒率。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=d9
```

### D10｜空曠直道提速

充分恢復步態、轉向指令小、預測遠離柱子且未降速時，速度追蹤目標由 1.30 提到 1.45 m/s。觀察直道速度和入彎跌倒。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=d10
```

## 選模與驗收

1. 確認啟動時顯示對應的 `[D8]`、`[D9]` 或 `[D10]` 以及 `balance_first`。記錄 `git rev-parse HEAD`、指令、種子、起始權重與各輸出目錄。D0 起始檔 SHA-256 為 `451ad0278211b58e34eb46a22f4ca1117c547d6c184b690121db9197dbd687b7`。
2. 訓練期間以同批 `Metrics/race_finished`、`race_episodes` 及 `race_finish_seconds_sum` 合計計算完賽率與成功均秒。77 回合至少 54 次才達 70%。另看各版 `*_timeout_over_10s`、`*_rise_p95_s`、`recovery_refell_2s` 與失穩重設。這批跨多個策略版本，只供診斷。
3. 先測 D0、D8、D4 的 `best_agent.pt`，再測 D8 的 `agent_2400.pt`。兩條指令都用 `d7` 取得柱旁速度、疑似撞柱與起身紀錄。單環境正常起跑，不開專練，所有模型收到相同的速度提示。補測時只替換 `--checkpoint`，相同權重只測一次。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=d7
```

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-18_17-20-10_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=d7
```

| 優先順序 | 版本 | `humanoid_gait_rl_g1/` 下的目錄 | 與 best 同權重 |
|---|---|---|---|
| 1 | D0 | `2026-12-17_21-36-03_ppo_torch` | `agent_3600.pt` |
| 2 | D8 | `2026-12-18_17-20-10_ppo_torch` | `agent_4800.pt` |
| 3 | D4 | `2026-12-18_00-02-19_ppo_torch` | `agent_4800.pt` |
| 補測 | D9 | `2026-12-18_17-22-56_ppo_torch` | `agent_3600.pt` |
| 補測 | D10 | `2026-12-18_17-27-21_ppo_torch` | `agent_6000.pt` |

4. 每檔先跑 20 回合，至少 14 次合法完賽才入選。決選另跑 3 批各 20 回合，採相同測試條件，至少 42/60 才達標。用全部成功時間總和除以成功次數，比較達標者，時間相同選完賽率高者。若全部未達標，標明未達標並保留完賽率最高者。不要把初選併入決選。
5. 保留事件檔及逐回合終端輸出。記下檔名、測試條件、合法完賽秒數、撞柱後跌倒、起身超時、出界、剩餘距離及數值失穩。出界、穿模抄近路、超時、失穩皆列未完賽。若起跑和軌跡完全重複，另外標註，避免把重播次數當成獨立樣本。1.30 m 實牆結果單獨列報，入選模型另在比賽場地驗收。

## D7｜柱林減速與撞柱懲罰（上一輪）

### 從 D6 的 agent_2400.pt 續訓

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-18_02-11-08_ppo_torch/checkpoints/agent_2400.pt \
  env.rewards.c_variant=d7
```

確認終端顯示 `[D7] pillar target=0.5 m/s hit=-0.5` 和 `[D6 drills] prone left/right/front=[16, 16, 8]`。D6 的 `best_agent.pt` 對應第 3,600 步，這輪指定回放偏好的第 2,400 步。

- 先跑 300 次更新（7,200 步），每 1,200 步存檔。保留 seed 42、512 個環境、1.30 m 實牆、1 m/s 巡航提示及收腿起身專練。設定見 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py) 與[獎勵表](reward-reference.md)。
- 骨盆距最近柱體外框 0.85 m 內，前進速度追蹤目標最多 0.50 m/s。保留更低的轉向提示。這是訓練目標，實際速度仍由策略決定。
- 同一腳底或軀幹靠近柱子且出現至少 10 N 水平接觸力，推估為一次撞柱，扣 0.5 分。同一根柱子連續無接觸 0.20 秒後才重新計次。既有感測器無法直接辨識接觸物件，需回放核對擦柱或碰牆。

## D7 與 D1 的差別

| 項目 | D1 | D7 |
|---|---|---|
| 起始模型 | D0 的 best_agent.pt | D6 的 agent_2400.pt |
| 減速方式 | 2.0 至 0.8 m 間逐步降到 0.55 m/s，並減少前進獎勵 | 0.85 m 內將速度追蹤目標限制在 0.50 m/s |
| 額外扣分 | 超速平方 × −4，預測 0.2 或 0.4 秒後距柱不足 0.40 m 且正在接近時按風險平方 × −3 | 只對疑似撞柱事件扣 0.5 分，不加 D1 的超速或預測扣分 |

## 同條件回放

先用下列指令跑 D6 基準。再只換 `--checkpoint`，測 D7 的 `agent_2400.pt`、`agent_4800.pt`、`agent_7200.pt` 及 `best_agent.pt`，相同策略可略過。各跑 20 回合，保留 `d7` 以同一標準記錄速度與撞柱。若加測 D1，可用 `2026-12-17_23-13-35_ppo_torch/checkpoints/best_agent.pt`。D1 起始模型不同，主要對照用 D6。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-18_02-11-08_ppo_torch/checkpoints/agent_2400.pt \
  env.rewards.c_variant=d7
```

| TensorBoard 或回放指標 | 判讀 |
|---|---|
| `Metrics/d7_zone_mps` | 柱旁有效行走影格的平均正向速度。核對是否變慢，並觀察是否停在柱前。 |
| `Metrics/d7_hit_rate` | 進入柱旁區或發生撞柱的回合中，至少撞一次的比例。 |
| `Metrics/d7_hits_per_run` | 同一批回合的平均撞柱次數。未到柱林不列入分母。 |
| `race_finished`、`race_episodes`、`first_finish_s` | 自然跌倒組完賽數、總回合及對應完賽均秒。7,200 步通常只有一批完整結算。 |

另記錄進入柱林、通過柱林、撞柱後跌倒、合法完賽、超時及未完賽剩餘距離。分開比較完賽率與成功回合平均時間，避免漏計停在柱前的失敗。帶回 Git SHA、啟動指令、終端、事件檔及回放紀錄。

## D 系列編號

| 編號 | 舊稱 | 目標 |
|---|---|---|
| D0 | C.3 | 起身後先平衡再續跑 |
| D1 | C.c | 柱前減速與預測間距 |
| D2 | C.d | 起身前對準方向 |
| D3 | C.e | 行走步寬 |
| D4 | C.f | 起身時減少倒退 |
| D5 | C.g | 放寬低姿勢調整 |
| D6 | C.h | 俯臥、收腿、扭腰起身 |
| D7 | 12/18 02:49 | 近柱減速與小額撞柱懲罰 |
| D8 | 12/18 17:20 | 預測接近柱體的速度 |
| D9 | 12/18 17:22 | 縮短長時間起身 |
| D10 | 12/18 17:27 | 空曠直道提速 |

`env.rewards.c_variant` 支援 `d0` 到 `d10`，舊指令的 `cc` 到 `ch` 仍有效。編號選擇訓練設定，模型路徑由 `--checkpoint` 指定。

## 前輪對照指令

<details>
<summary>D6（C.h）臀部朝上、雙腳收近髖部、上身側轉</summary>

### 從 C.3 直接加訓

使用 12/17 21:36:03 的 `best_agent.pt`（同輪第 3,600 步）。保留 C.3 的 49 項共用獎勵，不加 C.f 或 C.g 的倒退懲罰。這輪只換部分起身專練的開局，參數見 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py)。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=ch
```

- 訓練啟動時確認 `[D6 drills] prone left/right/front=[16, 16, 8]`、`[C.2.2] balance_first` 和 `drills=128`。先跑 300 次更新（7,200 步），每 1,200 步存檔。
- 沿用 seed 42、512 個環境、1.30 m 實牆、1 m/s 巡航提示，不加推擠。307 個練跑、77 個自然跌倒、128 個專練。專練中另保留 19 個牆邊蜷腿、18 個一般倒地、51 個蹲起或傾身。
- 三組都從起跑線俯臥，骨盆前俯 105°、離路面 22 cm。雙膝向外打開並深屈，雙腳收近髖部，初始每側腳踝距同側髖關節約 16.1 cm。只在重設時擺姿，起身時可自由伸腿。側轉組左右各扭腰 60–90°，正面組在 ±10° 內。每回合 8 秒。

### 卡姿回放

先用下列指令測 C.3，再只換 `--checkpoint` 測 C.h 的 `best_agent.pt`、`agent_2400.pt`、`agent_4800.pt`、`agent_7200.pt`。相同策略可略過。每個模型先看 30 回合，左扭、右扭、正面依序輪替，各 10 次。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=ch env.rewards.level3_drill_replay=true
```

- 核對 `start=ch_left`、`ch_right`、`ch_front`。開局 0.30 秒時取樣，回合結束時列出兩側踝髖距離 `ankle_hip_m`、腰角 `twist_deg` 和骨盆朝地程度 `facing_down`（越接近 1 越朝下）。搭配畫面確認雙腳是否仍縮在髖旁。各組的 `max_ankle_hip_m` 先取每個環境較遠的一腳，再算組內平均。
- 分組比較 8 秒內站穩率、首次站穩時間 `first_stand_s`、續跑率和二次跌倒率。TensorBoard 例如 `Metrics/ch_left_stood`、`ch_left_resumed`、`ch_left_refell_2s`，其餘兩組換成 `ch_right`、`ch_front` 前綴。

### L3 正常起跑對照

先回放 C.3，再把路徑換成 C.h 入選模型，各跑 20 回合。保留 `ch` 計時，正常起跑指令不開啟專練。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=ch
```

比較合法完賽率、成功回合平均用時和超時原因。保留 `[C.h] rises_s`、`unfinished_s`、未完賽剩餘距離、出界位置及起身時的姿態。訓練看 `Metrics/ch_rise_p95_s` 和 `Metrics/ch_timeout_over_10s`，7,200 步通常只有一批完整賽道結算。帶回 Git SHA、啟動指令、輸出目錄、終端及事件檔。

</details>

<details>
<summary>C.g 放寬地面調姿</summary>

### C.g.1｜先從 C.f 續訓

使用 12/18 00:02:19 的 `best_agent.pt`，策略與同輪 `agent_4800.pt` 相同。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-18_00-02-19_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cg
```

- 確認終端顯示 `[C.g] height=0.45..0.6 m up=0.5..0.8 weight=-8.0`、`[C.2.2] balance_first` 和 `drills=128`。記下本輪輸出目錄。
- 跑 300 次更新（7,200 步），每 1,200 步存檔。沿用 seed 42、512 個環境（307 跑步、77 自然跌倒、128 專練）、1.30 m 實牆、1 m/s 巡航提示及原有 PPO，不加推擠。
- 跌倒後先緩衝 0.30 秒。足部未承重、軀幹觸地、骨盆離地不超過 0.45 m 或直立度不超過 0.50 時，後移免扣。保留每秒 4 分的恢復時間懲罰。
- 骨盆升至 0.60 m、直立度達 0.80 時才全額扣分。沿賽道後退超過 0.10 m/s 的部分每公尺扣 8 分，每秒最多扣 12 分，站穩後停止。詳見 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py) 和[獎勵表](reward-reference.md)。

### 同條件回放

先用 C.f 原模型建立基準，再將 `--checkpoint` 換成本輪輸出目錄下的 `agent_2400.pt`、`agent_4800.pt`、`agent_7200.pt` 與 `best_agent.pt`。保留 `cg` 取得相同的起身計時，策略輸入不變。每個入選模型正常起跑 20 回合，相同策略可略過。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-18_00-02-19_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cg
```

優先比較合法完賽率和成功回合平均時間，再比較起身超過 10 秒的比例、二次跌倒率與續跑率。保留 Git SHA、輸出目錄、終端、事件檔及每回合的出界、超時位置與剩餘距離。單環境回放會印出 `[C.g] rises_s=[...]` 與 `unfinished_s`，分別記錄每次完成起身的耗時及回合結束時尚未站穩的秒數。

| TensorBoard 指標（`Metrics/`） | 判讀 |
|---|---|
| `race_finished`、`race_episodes`、`first_finish_s` | 只配對自然跌倒組結算步，時間按完賽數加權。7,200 步通常僅有一批完整結算。 |
| `cg_rise_count`、`cg_rise_mean_s`、`cg_rise_p90_s`、`cg_rise_p95_s` | 每批已完成的單次起身，含反覆跌倒。無成功事件時省略時間。 |
| `cg_over_5s_rate`、`cg_over_10s_rate` | 分母含尚未站穩的嘗試，按已觀察時間判定是否超過門檻。 |
| `cg_unfinished`、`cg_timeout_over_10s` | 超時仍在起身的回合數，以及其中持續超過 10 秒的回合數。單憑此項無法判斷超時原因。 |
| `recovery_refell_2s`、`recovery_resumed`、`cf_backward_mps` | 檢查是否更常再跌倒或無法續跑。倒退速度沿用 C.f 統計區間，含免扣的低姿勢。 |

### C.g.2｜若 C.g.1 仍常在地面蠕動至超時，再從 C.3 對照

改用 12/17 21:36:03 的 `best_agent.pt`（同輪第 3,600 步），其餘設定與回放流程相同。兩組獨立起跑。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cg
```

</details>

<details>
<summary>C.e 行走步寬與 C.f 起身倒退</summary>

### C.e｜避免行走時雙腳踩在同一條線上

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 600 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=ce
```

確認終端顯示 `[C.e] step width=0.12..0.26 m weight=-0.5`。記下本輪輸出目錄。

- 垂直支撐力超過 10 N 才算著地。以當下機身朝向為準，量左右踝最近落點的橫向間距，前後步幅不受限。第一個支撐只建立紀錄，跨越騰空期仍保留上次落點，連續同腳點地不重複扣分。
- 試用 12–26 cm 免扣分區間。G1 的 USD 初始姿態左右踝相距約 23.6 cm，實際步寬需由回放確認。負值代表交叉。正常行走時同線每次扣 0.5 分，每次最多扣 1 分。跌倒與起身時暫停，恢復步態時逐步加回。
- 看 `Metrics/ce_width_m` 的平均有號步寬和 `ce_narrow_rate`（小於 12 cm），另看 `ce_cross_rate`（交叉，屬於窄步）和 `ce_wide_rate`（大於 26 cm）。分母是有效落腳次數。回放核對是否靠拖步、跳步或放慢速度減少扣分。

### C.f｜加重跌倒後起身期間的倒退懲罰

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 600 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cf
```

確認終端顯示 `[C.f] backward tolerance=0.1 m/s weight=-8.0`。使用原步態設定。

- 每次跌倒後先緩衝 0.30 秒，持續至判定站穩。沿最近賽道中心線的切線量骨盆速度，後退超過 0.10 m/s 的部分每公尺扣 8 分，每秒最多扣 12 分。以 1 m/s 倒退時，每秒額外扣 7.2 分。原地轉身、純橫移與正常行走不觸發此項。
- 看 `Metrics/cf_reverse_fraction`（超過容許後退速度的時間比例）與 `Metrics/cf_backward_mps`（計分期間的平均後退速度，往前時記零）。專練另看 `Metrics/drill_cf_reverse_fraction` 和 `Metrics/drill_cf_backward_mps`。
- 同時比較 `recovery_down_seconds`、`recovery_stood`、`recovery_refell_2s` 和 `recovery_resumed`。若後退變少但倒地更久或續跑率下降，優先檢查蜷腿與牆邊起身是否缺少借力空間。

</details>

<details>
<summary>C.c 柱林減速與 C.d 起身朝向</summary>

### C.c｜進入柱林前減速

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 600 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cc
```

確認終端顯示 `[C.c] pillar braking target=0.55 m/s`。記下這輪生成的輸出目錄。

- 骨盆到最近柱體外框的水平距離從 2.0 m 縮至 0.8 m 時，逐步把訓練速度目標上限從 1.3 降至 0.55 m/s，並減少額外前進分。保留更低的彎道與偏航提示。
- 沿賽道超速按平方扣分。再用當前速度預測 0.2、0.4 秒後的柱距，若正在逼近且預測間距小於 0.40 m，額外扣分。保留側移避障空間。
- 核對 `Metrics/cc_zone_mps` 與 `Metrics/cc_risk_fraction`。前者是柱旁有效步的平均正向速度，後者是其中預測距離過近的比例。實際撞柱、停滯和柱林通過次數另由回放記錄。掃描範圍較短，須確認其他直道沒有一起變慢。

### C.d｜調整朝向再起身

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 600 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_21-36-03_ppo_torch/checkpoints/best_agent.pt \
  env.rewards.c_variant=cd
```

確認終端顯示 `[C.d] pre-lift alignment tolerance=30.0 deg`。沿用原柱林設定。

- 一般倒地專練隨機旋轉開局方向 ±180°，牆邊蜷腿、蹲起與正常起跑沿用原姿態。
- 以賽道中心線前方約 1.5 m 的導航點為目標。骨盆首次升至 55 cm 前，方向誤差須連續 0.12 秒在 ±30° 內，跨越時也要對準。首次站穩仍對準才有額外加分。允許先站起再修正，原本的站穩與續跑判定不變。
- 比較 `Metrics/cd_prepared_rate`（抬升前對準比例）與 `Metrics/cd_stand_error_deg`（首次站穩時的平均角度誤差）。專練另看 `Metrics/drill_cd_prepared_rate` 和 `Metrics/drill_cd_stand_error_deg`。同時檢查 `recovery_down_seconds`、`recovery_refell_2s` 和 `recovery_resumed`，避免為轉向而長時間倒地。

</details>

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
