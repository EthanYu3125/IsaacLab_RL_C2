# Unitree G1 期末地形競速｜Codex 專案指南

本專案延伸期中 Unitree G1 競速任務，使用 Isaac Lab 3.0.0 與 skrl PPO 訓練單台 G1。期末目標是在有彎道、障礙、低摩擦路面及其他機器人的賽道上完賽。以下「規則」與「固定介面」依課程簡報整理。「訓練流程」是建議實驗順序，供小組實作與驗證。

## 三級競速訓練場景

同一個 G1 任務透過 `HumanoidGaitRlEnvCfg.race_level` 選關。Python 使用 `RaceLevel.LEVEL1`、`LEVEL2`、`LEVEL3`，CLI 可傳入下列覆寫參數。訓練和回放皆從起點出發。

| 關卡 | 預設中心線長度 | 時限 | 完賽與重設 |
|---|---:|---:|---|
| LEVEL1（預設） | 10 m | 15 s | 從直立預設姿勢沿中心線前進。任一身體部位正向越線即完賽。跌倒或超時重設。 |
| LEVEL2 | 50 m | 50 s | 操場環線，依序通過檢查點並正向通過終點。跌倒或超時重設。 |
| LEVEL3 | 200 m | 240 s | 依參考圖放大，基準淨寬 3.5 m，含坡丘、波浪、交錯柱、粗糙地、階梯、箱格和低摩擦彎道。依指定方向通過檢查點並完成一圈。完賽、連續跌倒 50 個策略步或超時重設。 |

LEVEL2 和 LEVEL3 的訓練與回放皆依環境編號固定分組，前半組逆時針，後半組順時針。環境數為奇數時，逆時針多一組。單環境回放與第 0 組預覽皆為逆時針。

三個關卡的訓練與回放都會在機體保持直立、水平位置連續超過 3 秒留在同一個半徑 0.30 m 的範圍時重設。離開範圍後，以新位置重新計時。

三個關卡都會檢查骨盆與軀幹的幾何頂點。頂點低於該處路面超過 5 cm 時，計入跌倒狀態。參照高度包含起伏地形，排除柵欄與柱子。Level 1 和 Level 2 在跌倒當步重設，Level 3 須連續 50 個策略步處於跌倒狀態才重設。

LEVEL3 左右彎道分別使用泥地（摩擦係數 0.5）與深棕色土路（摩擦係數 1.5）。訓練時兩種左右配置各占一半，環境數為奇數時左泥右土多一組。第 0 組預覽與單組回放採用左泥右土。多組回放依環境編號交替排列。

LEVEL3 前進基準速度為柱林 0.8 m/s、其餘地形 1.0 m/s。依行進方向在柱林入口前 3 m 線性降速。倍率為 1 時，依命令速度估算一圈約 203 秒（含入口前減速），回合時限為 240 秒（12,000 個策略步）。

訓練與回放的柱林一律使用正方柱。以逆時針賽道方向排列，主柱林固定為 2–1–3–2–1，對向直道小柱林為 1–2–3。起點右側為平坦直道。排中心距固定 1.275 m，柱子的橫向間距依各環境的賽道寬度計算。預設寬度隨機範圍內，各排柱子的橫向尺寸都是 0.32 m。三柱排若等分淨空後柱間不足 0.50 m，會對稱縮小兩側靠柵欄的空隙，讓柱間保留 0.50 m。柱子的幾何同步用於碰撞、畫面與高度掃描。

LEVEL3 訓練與回放的坡丘、波浪、粗糙地、階梯和箱格都使用固定基準高度。階梯橋每側固定四級，兩側共用最高的平台級。平台高出路面 0.4455 m，級差為 0.111375 m。同一地形幾何用於碰撞、畫面與高度掃描。

LEVEL3 啟動時先抽選各環境的賽道原型，再建立與載入使用到的 USD。訓練時將整批環境中的相同原型連續排列，讓 Newton 批次複製。第 0 組沿用原先抽到的賽道。可用 `env.batch_track_clones=False` 恢復原始抽樣順序。相同幾何、材質設定與生成程式版本會跨程序重用暫存資料夾中的賽道資產。

柵欄畫面保留兩道橫桿與立柱。各關每段柵欄的每側使用一個 0.91 m 高的凸體做碰撞，跨度與原立柱輪廓相同。橫桿之間也會阻擋，且高度掃描使用相同的碰撞幾何。碰撞扣分、摩擦隨機化與出界判定沿用原有規則。

LEVEL3 預設使用固定基準速度。啟用 `env.level3_speed_randomization=True` 後，每組環境重設時會從 0.6～1.4 均勻抽取速度倍率，整回合固定。

LEVEL3 的坡丘、波浪、粗糙地、階梯橋、箱格、泥地彎和土路彎每段通過給 `terrain_pass_bonus`，兩組柱林各整段通過給 `pillar_pass_bonus`。每通過一排柱子另給 `pillar_row_pass_bonus` 20 分。每段和每排各自每回合可領一次，須沿指定方向在賽道內從前緣走到後緣。跌倒或出界後須重新通過，碰欄或撞柱另計扣分。

LEVEL3 訓練與 Play 預設關閉柱林轉向引導，可加上 `env.pillar_route_guidance=True` 啟用。啟用後，每組環境在回合重設時，會替兩處柱林各抽一次偏左或偏右的路線。順、逆時針都依各自的行進方向引導，從入口前 1.5 m 開始，到出口後 1.5 m 回到賽道中心。

所有關卡的訓練環境在建立場景時，獨立從 0.8、0.9、1.0、1.1、1.2 抽取賽道寬度倍率，並為每種賽道碰撞材質獨立抽取 0.8～1.2 的連續摩擦倍率。回合重設沿用該組設定。碰撞、預覽、高度掃描、檢查點和完賽判定使用同一組賽道寬度。回放使用原始寬度與摩擦。可分別以 `env.track_width_randomization=False` 和 `env.track_friction_randomization=False` 停用。

使用 `--visualizer newton_gl` 開啟訓練預覽時，預設顯示第 0 組環境，相機起始位置也會對準該組起點。預覽每 4 個策略步更新一次，可用 `env.sim.render_interval=4` 改回每步更新，或用 `--visualizer none` 純訓練。`--num_envs` 控制平行環境數，`--max_visible_envs` 控制預覽數量。

三關預設暫停隨機推力。訓練時可用 `env.flat_ground_pushes=True` 恢復。啟用後每 50 個策略步，對賽道內直立移動且位於柱林外的環境各自以 30% 機率施加水平隨機推力，大小為 100～200 N，施於軀幹並持續 0.10 秒。進入柱林、出界或跌倒會中止推力。停止後連續 5 個策略步未跌倒，第 5 步給 `push_recovery_bonus` 3 分。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 env.race_level=LEVEL1 --visualizer newton_gl --num_envs 64 --max_iterations 1200
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 env.race_level=LEVEL1 --visualizer newton_gl --checkpoint "$checkpoint" --num_envs 1500 --max_iterations 3000
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 --num_envs 1 --visualizer newton_gl --checkpoint path/to/agent.pt env.race_level=LEVEL1
uv run tensorboard --logdir logs/skrl/humanoid_gait_rl_g1
```

LEVEL1 每次重設時，機體以直立姿勢面向跑道，37 個關節使用固定預設角度。三個關卡共用一套獎勵。機體向前移動且腳從騰空轉為著地時，`alternating_touchdown` 依同一腳前後兩次落點沿賽道的前進距離給分，每公尺 5 分，跨距以 0.5 m 為上限，再乘以當步命令追蹤分數。完全跟隨時最高 2.5 分。得分時另一腳當前的前後位置須嚴格介於兩個落點之間。三關全路段使用相同的步幅計算。成功完賽獎勵為 `finish_bonus × 該關時限 ÷ 實際完賽秒數`。每次新偵測到跌倒時，扣分按該回合最遠有效賽道進度線性折減，由起點的 300 分降至終點附近的 60 分。持續倒地不重複扣分，單純超時不扣跌倒分。碰欄與撞柱各在接觸開始時扣 10 分。三關的柵欄越界判定排除手掌和手指，其餘身體部位越過柵欄外緣仍會以失敗重設。柱林內放寬側移、轉向及軀幹朝向要求。

`forward_progress` 在所有路段使用機體水平座標系的前進速度誤差，追蹤分數為 `exp(-(Δvx / 0.5)²)`。落腳獎勵共用這個追蹤分數。柱林外有移動或轉向命令時可以計分，柱林內須有前進命令。前進速度完全匹配時，每個 0.02 秒策略步最高給 0.12 分。跌倒、出界、碰欄或撞柱時該步給 0 分。`track_lin_vel_y_exp` 和 `track_ang_vel_z_exp` 另依側移和轉向各自的誤差給分，尺度分別為 0.5 m/s 和 1.0 rad/s，權重分別為 7.5 和 10，滿分每步為 0.15 和 0.20。未啟用引導的柱林內，這兩項預設為 0。

LEVEL3 全賽道都會計算 `overspeed_l2`。沿賽道速度比前進命令快超過 0.5 m/s 時，扣分隨超出門檻的速度差平方增加，速度差達 1.0 m/s 時每個策略步扣 0.5 分，此後維持上限。

支撐腳的腳尖朝向與機器人實際水平移動方向相差超過 10° 時，`feet_toe_out_l2` 對同等偏角的內八與外八扣同樣的分數，30° 達扣分上限。實際水平速度低於 0.1 m/s 時跳過此項。

`feet_toe_first_l2` 在支撐開始後 0.10 秒內，腳掌前後方向相對接觸面傾斜超過 12° 時，每策略步扣 3 分。腳尖或腳跟先著地皆適用，雙腳同時觸發也只扣一次。膝蓋碰地每策略步扣 1 分。骨盆相對支撐腳踝越高、軀幹越直，直立獎勵越高。

PPO 每次更新使用 24 步 rollout、3 個 epoch 和 4 個 mini-batch。初始學習率為 `3e-6`，KL 排程的學習率上限為 `1e-5`，PPO ratio clip 為 `0.10`。預設每 512 個環境步存一次 checkpoint。透過 `--checkpoint` 續訓時，預設更新整個網路與探索標準差，可用 `agent.agent.freeze_shared_on_resume=true` 凍結共享的三層網路與探索標準差。使用含 optimizer 的 checkpoint 時會載入已儲存的 Adam 狀態。

TensorBoard 的 `Metrics/policy_action_drift` 記錄固定起跑觀測下的平均動作 RMS 漂移，單位為 action 值。`Metrics/approx_kl` 記錄 PPO 傳給學習率排程器的 approximate KL。`Metrics/ankle_target_abs_mean` 的單位為 rad。跌倒、越界、停滯和數值異常的重設次數各自累加到同一紀錄區間，重疊時依數值異常、越界、跌倒、停滯的順序歸類。

環境在送出 PPO 資料前檢查數值異常。`env.numerics` 可覆寫關節加速度、根部線速度、根部角速度與加權單步 reward 的門檻，預設分別為 20,000 rad/s²、20 m/s、50 rad/s 與 1,000 分。合法完賽獎金另行核對。異常環境會重設並排除在當段 PPO rollout 之外。TensorBoard 的 `Numerics /` 紀錄寫入視窗內的極值、各原因觸發次數與排除環境數。

可覆寫 `env.track_width`（覆寫該關基準淨寬）、`env.sprint_length`（直道長度）及 `env.oval_length`（操場圈長）。LEVEL1 和 LEVEL2 可用 `env.forward_speed` 設定基準前進速度（m/s，預設 0 表示自動估算）。LEVEL1 的預設直道巡航命令約為 1.167 m/s。各關使用前方 1.5 m 的中心線目標，最終轉向命令上限為 1.00 rad/s。截圖腳本會載入選定的訓練場景與 G1，在 `artifacts/scene_acceptance/` 輸出俯視、起點與細節三張 PNG。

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
- **前進與側向命令**：每步直接輸出前進、側移及轉向命令。前進速度依賽道路段設定，進柱林前會降速。側移依偏離中心線的距離計算，上限為 ±0.40 m/s。
- **轉向命令**：以賽道中心線前方 1.5 m 的走向控制航向，並按偏離距離加入朝中心線的修正。yaw 角速度命令限制在 ±1.00 rad/s。直道完賽後停止中心線修正。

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

獎勵以沿賽道前進、正確轉向及通過地形為主。轉向時追蹤 yaw 命令，柱林繞行時容許短暫橫移，泥地觀察腳掌著地時的滑動。跌倒後可鼓勵恢復站姿並繼續前進，避免反覆跌倒再起身取得額外淨收益。沿用期中加總方式時，每個 reward 項目回傳每個環境一個值，由環境統一乘同名權重與 `step_dt`。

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

- **場景驗收**：預覽碰撞幾何、出生點與地形銜接，分別檢查降速、轉向、泥地滑移及跌倒後持續執行。
- **模型比較**：使用相同測試地圖及起始條件，記錄 NaN 淘汰次數、完賽率、完賽時間、未完賽前進距離與各地形失敗位置。保留代表性的成功與失敗回放。
- **繳交**：每隊一個可由 G1 任務載入的 `.pt` checkpoint，另附報告說明最終 reward、其他嘗試與觀察結果。截止為 **12/18（五）23:59**，競賽日為 **12/22（二）**。

## 6. 來源與註記

期末簡報第 3–7 頁說明修改範圍與地形生成，第 8–14 頁列出地形範例，第 15–17 頁說明賽規、範例地圖與繳交要求。期中簡報第 13–17、19–30 頁提供任務執行與模型介面。

*註1：地形投影片的分母寫 8，第 15 頁地形池列 7 類。簡報以沙地比較摩擦，未將沙地列入正式池。正式前進速度、柱林降速值與三張地圖的配置缺少數值資料，訓練時應做成可調參數。
