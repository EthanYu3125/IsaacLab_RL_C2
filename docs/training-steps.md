# G1 C.2.2 起身穩定訓練

在伺服器專案根目錄執行。沿用 C.1 任務入口，`env.rewards.c2_stage=2` 啟用 C.2.2。起始模型選 C.2.1 的 `agent_91200.pt`，同輪的 `agent_97200.pt` 可作對照。兩者尚未獨立回放排名。

## 正式訓練

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_16-32-12_ppo_torch/checkpoints/agent_91200.pt env.rewards.c2_stage=2
```

確認終端出現 `[C.2.2] drills=128`。LEVEL3、seed 42、5,000 次更新，共 120,000 步。每 1,200 步存檔。短訓可在 `--viz none` 後加 `--max_iterations 300`，7,200 步只涵蓋一批完整自然跌倒回合。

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

## 回放與選模

下方可直接回放起始模型作基準。驗收新模型時，替換成新輸出目錄與檔名。預設正常起跑，專練回放在指令最後加 `env.rewards.level3_drill_replay=true`。兩種回放各 20 回合。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_16-32-12_ppo_torch/checkpoints/agent_91200.pt env.rewards.c2_stage=2
```

| 觀察重點 | 檢查方式 |
|---|---|
| 完賽率 | 終端每 7,000 步的 `race_finished` 為自然跌倒組完賽數／完整回合數。`finished_after_fall` 僅看首次完賽前曾跌倒的回合。跨批加總分子及分母，分母為 0 時不計。單一模型另看回放的 `LEVEL3 finished` |
| 起身穩定 | TensorBoard 的 `Metrics/recovery_*` 看自然跌倒，`floor_*` 看倒地專練，`squat_*`、`lean_*` 看蹲起。比較 `stood`、`resumed`、`dynamic_stands`、`static_stands` |
| 二次跌倒 | 先確認 `observed_2s > 0`。`stable_2s` 和 `refell_2s` 只計首次站起後有完整兩秒紀錄的樣本。短暫失穩但未跌倒可能兩者都未達成 |
| 跑步與數值穩定 | 比較柱林通過率、完賽時間、`Loss / Value loss` 及 `Metrics/invalid_drill_resets_total`。保留 `[LEVEL3] isolated drill reset` 整行與 `pre_physics_oldest_first` 最近四步的動作、關節速度及根部速度 |

保留 Git SHA、指令、參數、訓練終端、事件檔及逐回合回放結果。C.2.1 舊指令見 Git 版本 `35dcecf`。C.2.3 待穩定度驗收後再啟用。
