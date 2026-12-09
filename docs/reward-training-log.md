# G1 回饋訓練紀錄

2026/12/09，台北時間。第一階段 12/12 中午，第二階段 12/15 下午，第三階段 12/18 下午。分支依序使用 `Yu_stage1`、`Yu_stage2`、`Yu_stage3`。課程另要求每隊於 12/18 23:59 前交付可載入的 `.pt` 與報告。本紀錄會隨實驗補入實測結果和選模理由。

## 第一階段｜10 公尺直線

基準版使用原本的速度追蹤、姿態、腳滑和動作平滑獎勵。在直道，速度追蹤衡量機體是否跟上指令，但機體座標的前進方向會隨朝向改變。候選版因此增加世界座標 X 方向的速度，用實際朝終點的分量提供每步訊號。向後移動會扣分，前進訊號在達到指令速度後封頂，避免額外鼓勵超速。碰欄或跌倒的失敗步沒有前進獎勵。保留原本的追蹤與穩定項，讓速度、姿態和步態仍有約束。

另一項訊號直接讀取環境的合法越線旗標，成功時只發一次。環境會統一乘上控制週期，所以回饋函式先除以 `step_dt`，讓候選權重 1.0 對應一次 1.0 的回饋。前進權重先試 0.5，達到目標速度時每秒至多貢獻 0.5。原本失敗項在 0.02 秒控制週期下，每次失敗約扣 4.0。這些尺度是首次實驗的假設。兩個新權重預設為 0，候選版以 CLI 啟用。第一輪固定 PPO、控制設定、種子、初始權重和訓練預算，量測兩項合用的效果。若候選有改善，再用單項對照判斷貢獻。

淘汰不穩定的 checkpoint 後，先比完賽率，再比完賽時間。未完賽回合看有效前進距離與失敗類型。訓練平均回饋受到權重本身影響，不能拿來直接排名。若倒地或碰欄增加，先檢查腳滑、橫向偏離與代表性回放；若完賽時間變好但完賽率變差，先保留穩定模型。候選超參數目前尚未經 GPU 訓練，完賽率、耗時與代表性失敗案例均待回填。

## 第二階段｜50 公尺環線

先用第一階段入選權重測環線。若策略在彎內切線或走錯道，用依序檢查點與局部中心線切向量衡量進度；回合完成仍依賴環境的合法越線判定。轉向階段檢查 yaw 追蹤與原地旋轉時間，速度命令恢復後再檢查前進。環線上全域 X 速度無法代表進度，因此直線項限第一關。用相同初始 checkpoint 比較候選與基準，記錄卡住的檢查點、彎道前後的失敗和續跑狀況。

## 第三階段｜混合地形

以同一份環線模型做混合地形基準，按坡丘、波浪、柱林、粗糙地、階梯、箱格及泥地記錄失敗位置。柱林重看是否能繞行後回到中心線，泥地重看足部接地時的滑移，樓梯和箱格重看足部卡住或跌倒。等基準指出主要瓶頸，再調整對應項並逐次比較。若增加起身訊號，驗收時同時計算跌倒次數、恢復時間及恢復後的進度，防止策略反覆跌倒來領取起身回饋。最終以同一組測試條件比較有效完賽、時間、未完賽距離及 NaN。每輪補記 Git SHA、起始權重雜湊、修改項、驗收樣本及選模決定。

## 共用 GPU 伺服器執行與回傳

在自己的 clone 或 worktree 執行，下例使用 Bash。以 `git fetch origin Yu_stage1` 取得分支，開始前記下 Git SHA。兩次訓練使用各自的 run 目錄。若有期中 checkpoint，先以 `uv run isaaclab train --help` 確認續訓參數，兩組傳同一檔並從啟動輸出確認載入。下列範例從零開始。先將迭代設成 10 冒煙，確認 GPU 訓練正常且有 checkpoint，才改成兩組共同的正式預算。

```bash
sha=$(git rev-parse HEAD)
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
iterations=10
common=(--rl_library skrl --task "$task" --viz none --num_envs 64 --seed 42 --max_iterations "$iterations")
progress=env.rewards.sprint_progress=0.5
finish=env.rewards.sprint_finish=1.0

uv run isaaclab train "${common[@]}" env.race_level=LEVEL1
uv run isaaclab train "${common[@]}" env.race_level=LEVEL1 "$progress" "$finish"
```

每組訓練後，用實際的 TensorBoard 事件目錄和該組要評估的 checkpoint 匯出摘要。以下為候選組範例；基準組改為 `--variant baseline`，改用基準組目錄和 checkpoint，並省略兩個 `--override`。若有載入初始權重，加上 `--initial-checkpoint`。

```bash
uv run python scripts/export_training_summary.py "$run_dir" reports/stage1/candidate-seed42.json \
  --commit "$sha" --variant candidate --level LEVEL1 --seed 42 --num-envs 64 \
  --max-iterations "$iterations" --checkpoint "$checkpoint" \
  --override "$progress" --override "$finish"
```

Repo 是公開的。將可分享的 JSON 與評估摘要提交至 `Yu_stage1`；模型、原始事件、完整日誌和影片留在伺服器。正式驗收用 `isaaclab play` 載入各組模型，在相同關卡、固定測試種子和相同回合數下，記錄總回合、完賽、跌倒、碰欄、逾時、NaN、完賽秒數及未完賽距離。環境目前的 TensorBoard 終止統計按 reset 批次彙總，摘要提供趨勢；選模使用回放逐回合的結果。回傳前執行 `git pull --rebase origin Yu_stage1` 同步隊友變更，再正常推送。若有衝突，先核對雙方改動。
