# Unitree G1 期末地形競速｜Codex 專案指南

本專案延伸期中 Unitree G1 競速任務，使用 Isaac Lab 3.0.0 與 skrl PPO 訓練單台 G1。期末目標是在有彎道、障礙、低摩擦路面及其他機器人的賽道上完賽。以下「規則」與「固定介面」依課程簡報整理。「訓練流程」是建議實驗順序，供小組實作與驗證。

## 三級競速訓練場景

同一個 G1 任務透過 `HumanoidGaitRlEnvCfg.race_level` 選關。Python 使用 `RaceLevel.LEVEL1`、`LEVEL2`、`LEVEL3`，CLI 可傳入下列覆寫參數。訓練與回放使用相同的場景和回合規則。

| 關卡 | 預設中心線長度 | 時限 | 完賽與重設 |
|---|---:|---:|---|
| LEVEL1（預設） | 10 m | 10 s | 從跑道頭置中直走，任一身體部位正向越線即完賽。碰欄、跌倒重設。 |
| LEVEL2 | 50 m | 25 s | 操場環線，依序通過檢查點並正向通過終點。跌倒、碰欄可繼續。 |
| LEVEL3 | 約 110.66 m | 40 s | 依參考圖與 2.5 m 淨寬定標，含坡丘、波浪、交錯柱、粗糙地、階梯、箱格和低摩擦彎道。規則同 LEVEL2。 |

```bash
uv run isaaclab train \
  --rl_library skrl \
  --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --num_envs 512 \
  --visualizer newton_gl --max_visible_envs 1 \
  --max_iterations 72000 \
  env.race_level=LEVEL1
  
uv run isaaclab train \
  --rl_library skrl \
  --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --num_envs 512 \
  --visualizer newton_gl --max_visible_envs 1 \
  --checkpoint /home/ngcn/g1_projects/logs/skrl/humanoid_gait_rl_g1/2026-12-08_16-03-30_ppo_torch/checkpoints/agent_72000.pt \
  env.race_level=LEVEL1 env.quadruped=true \
  --max_iterations 72000
  
uv run isaaclab play \
  --rl_library skrl \
  --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --num_envs 1 \
  --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/ \
  env.race_level=LEVEL1
  
uv run tensorboard --logdir logs/skrl/humanoid_gait_rl_g1

```

可覆寫 `env.track_width`（共用淨寬）、`env.sprint_length`（直道長度）、`env.oval_length`（操場圈長）及 `env.forward_speed`（m/s，預設 0 表示依時限與路徑自動估算）。Level 2、3 使用前方 1.5 m 的中心線目標，轉向命令上限為 1 rad/s。截圖腳本會載入選定的訓練場景與 G1，在 `artifacts/scene_acceptance/` 輸出俯視、起點與細節三張 PNG。

## Level 1 四足訓練

開啟 `env.quadruped=true` 後，G1 從低姿態起跑，雙手與雙腳經由接觸墊支撐。獎勵鼓勵沿賽道向前移動及有效落地，扣除走偏、側滑、接觸打滑和姿態失穩的分數。正向越過終點且當步沒有碰欄或跌倒時一次給 **+60**，碰欄或跌倒一次給 **−20**。

```bash
uv run isaaclab train --rl_library skrl \
  --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --num_envs 512 --visualizer none \
  env.race_level=LEVEL1 env.quadruped=true
```

回放此模式訓練出的 checkpoint 時也加上 `env.race_level=LEVEL1 env.quadruped=true`。可用 `env.sprint_length` 調整起終點距離。首次訓練可將直道縮短至 2 m，使策略更早接觸完賽獎勵。

在 RTX 4090 上可用上述 512 個平行環境訓練。要同時看畫面，把 `--visualizer none` 改為 `--visualizer newton_gl --max_visible_envs 1`。訓練視窗預設顯示第 0 個環境，每兩個控制步更新一次畫面。`--num_envs` 決定參與訓練的總數，`env.sim.render_interval` 可調整每次更新之間的物理步數。

## 1. 開始修改前

1. 先讀取 G1 任務的 `env_cfg.py`、`env.py`、`rewards.py` 與 `agents/skrl_ppo_cfg.yaml`，確認當前版本的命令、重設、終止、材質及 checkpoint 載入流程。設定檔目錄為 `src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/`。
2. **期末開放修改 `env.py` 與 `env_cfg.py`，並允許從期中權重續訓。** 期中「只能改 reward 與 PPO」的限制已由期末簡報第 3 頁更新。可調整 `RewardsCfg`、`compute_rewards()`、PPO 超參數、訓練地形與環境邏輯。
3. **保留 310 維 observation、37 維 action 的完整定義，以及策略網路層大小 `[512, 256, 128]`。** 沿用既有物理引擎設定、機器人、地形掃描器及接觸感測器。修改訓練場景時核對觀測順序、座標系、縮放及關節對應，使期中模型可直接回放。

| 期中策略輸入 | 維度 |
|---|---:|
| 機體線速度、角速度、投影重力、速度命令 | 3 + 3 + 3 + 3 |
| 關節相對位置、相對速度、上一步動作 | 37 + 37 + 37 |
| 地形高度掃描 | 187（17 × 11）|

## 2. 比賽規則與命令

- **抽圖與排名**：比賽當天從 3 張地圖抽出 1 張。完賽者按時間排名，其餘按距離排名。第 16 頁是範例圖，可參考彎道與地形銜接方式。
- **跌倒與碰撞**：跌倒後可起身續賽，機器人之間可以碰撞。模擬數值發散並產生 NaN 會遭淘汰。
- **前進與側向命令**：通常給固定前進速度，柱林區降低前進命令。側向命令為 0。航向偏差過大時，先原地轉向再前進。
- **轉向命令**：以賽道中心線前方 1.5 m 的位置作為目標，yaw 角速度命令限制在 ±1 rad/s。柱林區的轉向命令不會替機器人繞柱。獎勵設計要容許局部繞行，也要保留重新對準賽道的能力。

## 3. 建立訓練地形

在 `env_cfg.py` 匯入 `isaaclab.terrains as terrain_gen` 與 `TerrainGeneratorCfg`，定義 `MY_TERRAINS_CFG`，填入下表對應的 `sub_terrains`，再將 `HumanoidGaitRlSceneCfg.terrain.terrain_generator` 從 `ROUGH_TERRAINS_CFG` 改為新設定。

簡報的訓練網格使用 8 × 8 m 區塊、10 列難度、每列 20 個區塊、全圖外緣 20 m。水平與垂直解析度分別為 0.1 m 與 0.005 m，`slope_threshold=0.75`、`use_cache=False`。`proportion` 表示相對占比。`platform_width` 表示中央平臺寬度，子地形的 `border_width` 表示該區塊邊緣的平坦帶。

| 官方地形池 | 比賽特徵與可調項目 | 簡報的訓練範例 |
|---|---|---|
| 坡丘 Slope | 上坡、平臺、下坡；可調坡度及平臺高度 | `HfPyramidSlopedTerrainCfg`，坡度 0–0.4、平臺 2 m；反向坡使用 `HfInvertedPyramidSlopedTerrainCfg` |
| 波浪 Wave | 整個跑道寬度有連續起伏；可調波高 | `HfWaveTerrainCfg`，振幅 0.02–0.20 m，每區塊 3 波 |
| 柱林 Pillars | 方柱以 2–1–2 交錯排列；可調柱子尺寸、柱距、列距及區段速度 | `MeshRepeatedBoxesTerrainCfg`，範例由 4 至 12 根，柱高 1 m、截面 0.4 × 0.4 m；精確的 2–1–2 排列須另建配置 |
| 泥地彎道 Mud | 左、右、左連續轉向；泥地比沙地滑，高度掃描呈平坦；可調摩擦與軟硬度 | `MeshPlaneTerrainCfg` 搭配泥地摩擦取樣範例 0.15–0.35。須將取樣值實際套用到接觸材質 |
| 粗糙地 Rough | 每 10 cm 有隨機高度變化；可調高低差與排列 | `HfRandomUniformTerrainCfg`，`noise_range=(0.02, 0.12)`、`noise_step=0.02` |
| 階梯橋 Stairs | 上階、平臺、下階；可調階高 | `MeshPyramidStairsTerrainCfg`，階高 0.05–0.23 m、階深 0.3 m、平臺 3 m；下階可用反向階梯 |
| 箱格 Boxes | 格狀方塊有隨機高低差；可調高差與排列 | `MeshRandomGridTerrainCfg`，格寬 0.45 m、高度範圍 0.05–0.25 m |

以上數值用於建立訓練範例。正式地形池依第 15 頁列出的七類建置。*註1

## 4. 建議訓練流程

1. **重現期中基準。** 先在原任務載入期中 checkpoint，確認可起步、前進與轉向。記錄模型來源及正規化設定，再從同一權重開始期末實驗。
2. **分地形續訓。** 保留速度與轉向追蹤，從低難度逐步提高坡度、高低差及階高。柱林評估通過率，泥地評估轉彎滑移。確認高度掃描實際涵蓋柱體，並用接觸測試驗證泥地摩擦有生效。
3. **串接賽段、跌倒復原與選模。** 用含彎道與不同地形順序的測試跑道評估完整回合。檢查期中軀幹接觸即重設的邏輯，讓一般跌倒後可繼續採取動作。記錄跌倒、起身、恢復前進所需時間及 NaN，分開統計各類結果。

獎勵以沿賽道前進、正確轉向及通過地形為主。原地轉向時追蹤 yaw 命令，柱林繞行時容許短暫橫移，泥地觀察腳掌著地時的滑動。跌倒後可鼓勵恢復站姿並繼續前進，避免反覆跌倒再起身取得額外淨收益。沿用期中加總方式時，每個 reward 項目回傳每個環境一個值，由環境統一乘同名權重與 `step_dt`。

## 5. 執行與驗收

在含有 `pyproject.toml` 的 G1 專案根目錄執行。新環境先依期中說明安裝 Isaac Lab，再執行：

```bash
uv sync
uv run isaaclab list_envs
taskId=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
uv run isaaclab zero_agent --task "$taskId" --num_envs 16
uv run isaaclab train --rl_library skrl --task "$taskId" --num_envs 64 --max_iterations 10
```

最後一行用於短程驗證。正式續訓前執行 `uv run isaaclab train --help`，核對專案採用的 checkpoint 載入參數，並從啟動紀錄確認模型已載入。回放指令如下：

```bash
checkpointPath="/absolute/path/to/agent.pt"
uv run isaaclab play --rl_library skrl --task "$taskId" --checkpoint "$checkpointPath" --num_envs 16
```

- **場景驗收**：預覽碰撞幾何、出生點與地形銜接，分別檢查降速、原地轉向、泥地滑移及跌倒後持續執行。
- **模型比較**：使用相同測試地圖及起始條件，記錄 NaN 淘汰次數、完賽率、完賽時間、未完賽前進距離與各地形失敗位置。保留代表性的成功與失敗回放。
- **繳交**：每隊一個可由 G1 任務載入的 `.pt` checkpoint，另附報告說明最終 reward、其他嘗試與觀察結果。截止為 **12/18（五）23:59**，競賽日為 **12/22（二）**。

## 6. 來源與註記

期末簡報第 3–7 頁說明修改範圍與地形生成，第 8–14 頁列出地形範例，第 15–17 頁說明賽規、範例地圖與繳交要求。期中簡報第 13–17、19–30 頁提供任務執行與模型介面。

*註1：地形投影片的分母寫 8，第 15 頁地形池列 7 類。簡報以沙地比較摩擦，未將沙地列入正式池。正式前進速度、柱林降速值與三張地圖的配置缺少數值資料，訓練時應做成可調參數。
