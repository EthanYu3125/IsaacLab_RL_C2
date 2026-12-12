# G1 圓形髖部動作訓練計畫

| 階段 | Git 分支 | 截止（台北時間） | 訓練與驗收 |
|---|---|---|---|
| 1 | `Yu_stage1_round` | 12/12 中午 | 從頭訓練圓形髖部動作，驗收直線前進與穩定性 |
| 2 | `Yu_stage2_round` | 12/15 下午 | 練習足部推蹬起身，驗收恢復前進與環線表現 |
| 3 | `Yu_stage3_round` | 12/18 下午 | 驗收混合地形、柱林跌倒起身與續跑 |

## 本輪｜LEVEL2 起步對照

圓髖組 `2026-12-12_20-20-56_ppo_torch` 已從零跑 5,000 次 PPO 更新，設定是動作權重 0.75、相位權重 0.25，回放起步即跌倒。沿用該組的 Git 提交、512 個環境、種子 42 和 25 秒回合，補跑一組關閉兩項圓髖 reward 的基準。兩組皆從零訓練。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 env.race_level=LEVEL2 \
  env.rewards.round_hip_motion=0.0 env.rewards.round_hip_phase=0.0
```

核對 `params/env.yaml` 兩個權重皆為 0.0。用兩組同訓練進度的 `agent_120000.pt` 各回放 20 回合，記下踏出第一步的回合數及第一次跌倒前的前進距離。若能確認舊圓髖組的訓練條件，就直接採用其 checkpoint；否則用同一提交補跑圓髖組，將上述權重改成 0.75 和 0.25。

若基準能走、圓髖組起步即倒，先降低圓髖動作權重並暫停相位獎勵。若兩組都在起步跌倒，先檢查初始姿態與起步指令；若較晚的 checkpoint 已逐步走得更遠，再考慮增加更新數。LEVEL2 的自動重設條件為合法完賽或超時。
