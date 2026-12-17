# G1 C.1 起身訓練

在伺服器專案根目錄執行。每條指令都能獨立使用。短訓和正式訓練都從 W1 的 `agent_6000.pt` 開始。

## 正式訓練

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-16_21-33-53_ppo_torch/checkpoints/agent_6000.pt
```

預設 LEVEL3、512 個環境、seed 42、5,000 次更新。每 1,200 步存檔，每 240 步記錄指標。要先短訓，在指令最後加 `--max_iterations 300`，結束時檢查 `agent_7200.pt`。

短訓時查看 `Metrics/invalid_drill_resets_total`。若數值增加，保留終端的 `[C.1] isolated drill reset` 整行，尤其是開局姿態 `starts`、異常獎勵項 `terms` 和關節峰值。單一專練環境偶發異常會重設。400 步內再次發生、同時多個環境異常、正常跑步或回放異常，以及動作或觀測含 NaN／Inf 時會停止訓練。

## 回放

把下方路徑換成要測的模型。預設正常起跑。要檢查五種倒地開局，在指令最後加 `env.rewards.level3_drill_replay=true`。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-16_21-33-53_ppo_torch/checkpoints/agent_6000.pt
```

## 後續調整

[rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py) 的 `C1Training` 管理訓練預設值，`RewardsCfg` 管理分組、獎勵與判定門檻。巡航達 1.3 m/s 後不再加分。超速扣分門檻暫用 W1 的設定值 4.5 m/s。取得 W1 正常完賽的 `peak_mps` 後，將有效峰值填入 `level3_speed_cap`，再用相同設定比較模型。

| 觀察結果 | 優先檢查的權重 |
|---|---|
| 已推蹬但抬不到 35 cm | `recovery_feet_under_base`、`recovery_push_progress`、`recovery_lift` |
| 能抬到 55 cm 卻站不穩 | `recovery_upright_progress`、`level3_recovery_stand` |
| 站起後無法續行 | `level3_recovery_resume`、`fallen_action_scale` |
| 起身進步卻失去步態或撞柱 | `pedal_motion`、`pedal_turn`、`level3_overspeed` |

分開看 TensorBoard 的 `Metrics/drill_*`（8 秒專練）與 `Metrics/recovery_*`（自然跌倒）。先確認 `trials > 0`，再比較 `pushed → height_35 → height_45 → height_55 → stood → resumed` 和 `down_seconds`。保留 Git SHA、訓練輸出和兩種回放各 20 回合的站起、續行、柱林與完賽紀錄。

舊指令可從 Git 版本 `e1e4a80` 的本文件查閱。
