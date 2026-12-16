# G1 LEVEL3 訓練計畫

以 12/15 22:39 的 `best_agent.pt` 為基準。這組模型曾通過柱林並完跑一次。每階段回放 20 回合，暫以 16 回合成功為晉級門檻，保留各階段最佳模型供下一階段續訓。

| 階段 | 訓練方式 | 成功條件 |
|---|---|---|
| A 穿過柱林 | 設定 `env.race_level=LEVEL3`，從起點出發，先不加推擠 | 沿賽道穿過柱林，保持站立越過最後一排柱子並繼續前進 |
| B 完成 LEVEL3 | 從 A 續訓，保留柱林，練習完整賽道，不加推擠 | 在回合時限內依序通過檢查點並觸發完賽判定 |
| C 受推後恢復 | 從 B 續訓，規劃在 LEVEL3 每隔固定時間施加方向和力道隨機的水平推擠 | 受推後保持平衡或跌倒後自行站起，恢復沿賽道前進並完賽 |

C 階段分開記錄受推未倒、跌倒後成功續跑及跌倒後未恢復的次數。若沒有跌倒樣本，另提高推擠強度測試起身能力。定時推擠尚待實作。

## A｜從 22:39 模型續訓，穿過柱林

在訓練伺服器的專案根目錄用 Bash 執行。所有已確定的獎勵權重與開關直接寫入 `config/g1/rewards.py` 的 `RewardsCfg`，訓練與回放共用同一份設定。`pedal_b2` 僅適用 LEVEL1，保持關閉。

以下使用伺服器的模型路徑。若使用本機紀錄，將 `logs/skrl/humanoid_gait_rl_g1/` 改為 `logs/`。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-15_22-39-09_ppo_torch/checkpoints/best_agent.pt \
  env.race_level=LEVEL3
```

首次試跑可將 `--max_iterations` 改為 `100`。確認成功載入模型且獎勵沒有 NaN 後，再從原模型正式續訓。

## A、B｜回放驗收

每階段訓練後執行，依提示貼上該次訓練輸出的 `checkpoints/best_agent.pt` 路徑。A 記錄柱林通過率，B 記錄完賽率與完賽時間。

```bash
read -r -p '回放模型路徑 ' model
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$model" \
  env.race_level=LEVEL3
```

## B｜從通過 A 驗收的模型續訓，完成 LEVEL3

A、B 都使用完整 LEVEL3 賽道與相同獎勵。B 更換起始模型，驗收範圍延伸到終點。

```bash
read -r -p '通過 A 驗收的模型路徑 ' model_a
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 \
  --checkpoint "$model_a" env.race_level=LEVEL3
```

## C｜定時隨機推擠

待環境支援定時隨機推擠後，從通過 B 驗收的模型續訓。目前上述指令均不會觸發推擠。
