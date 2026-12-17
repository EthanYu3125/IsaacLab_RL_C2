# G1 C.2 起身訓練

在伺服器專案根目錄執行。沿用 `Miislab-G1-C1-Direct-v1` 入口，`env.rewards.c2_stage` 選階段，省略時仍跑 C.1。分組、獎勵及推擠設定都在 [rewards.py](../src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/rewards.py) 的 `RewardsCfg`。啟動時核對終端的階段、專練數量及 `weights`。若 `env.yaml` 在環境建立前匯出，覆寫的權重以 `c2_weights` 為準。

## C.2.1　先比較兩個起始模型

固定 LEVEL3、512 個環境、seed 42、每次更新 24 步。兩組各短訓 300 次更新，分開保留輸出目錄。正常跑步 307 個、深蹲 102 個、前後傾半蹲共 52 個、自然跌倒 51 個。專練 8 秒，正常回合上限 140 秒。

**A 組從 C.1 的 108000 步開始**

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-17_15-05-11_ppo_torch/checkpoints/agent_108000.pt env.rewards.c2_stage=1
```

**B 組從 W1 的 6000 步開始**

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none --max_iterations 300 \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/2026-12-16_21-33-53_ppo_torch/checkpoints/agent_6000.pt env.rewards.c2_stage=1
```

比較兩組的 `agent_7200.pt`。先看能否站穩、續行，再確認正常起跑與柱林通過率。短訓只有一批完整自然跌倒回合。正式訓練用入選組的原始指令移除 `--max_iterations 300`，預設 5,000 次更新，每 1,200 步存檔。若兩組都還站不穩，先看下方診斷。

## C.2.2　混入五種倒地開局

將 `C21_RUN`、`STEP` 換成已驗收的 C.2.1 目錄與步數。每次重設時，約一半專練改為仰躺、俯臥、左右側躺或坐姿。分開看 `floor_*` 與蹲起結果。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/C21_RUN/checkpoints/agent_STEP.pt env.rewards.c2_stage=2
```

## C.2.3　推擠後恢復

確認倒地能續行後再接續 C.2.2。每 8 秒只對仍在跑步的自然跌倒組加入隨機方向的水平速度增量 0.3–0.9 m/s。單環境回放關閉推擠。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-G1-C1-Direct-v1 --viz none \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/C22_RUN/checkpoints/agent_STEP.pt env.rewards.c2_stage=3
```

## 回放與選模

把 `RUN` 與 `STEP` 換成候選目錄與步數，階段填該輪的值。預設正常起跑。驗收專練時在指令尾端加 `env.rewards.level3_drill_replay=true`。兩種回放各 20 回合，保留終端、Git SHA、checkpoint、訓練指令、參數和 TensorBoard 事件檔。

```bash
uv run isaaclab play --rl_library skrl --task Miislab-G1-C1-Direct-v1 --num_envs 1 --visualizer newton_gl \
  --checkpoint logs/skrl/humanoid_gait_rl_g1/RUN/checkpoints/agent_STEP.pt env.rewards.c2_stage=1
```

在 TensorBoard 的 `Metrics/` 分別看 `squat_*`、`lean_*`、`floor_*`、`drill_*`（專練合計）與 `recovery_*`（一般起跑後跌倒）。先確認 `trials > 0`。高度事件只記有效跨越，半蹲可能一開始就高於 45 cm。

| 觀察結果 | 優先檢查 |
|---|---|
| 高度夠卻站不穩 | `high_frames > 0` 時看 55 cm 以上的支撐不足占比 `high_unsupported`、支撐時質心偏移 `high_offset_m`、水平速度 `high_speed_mps`、傾倒角速度 `high_tilt_rad_s` |
| 只能短暫穩定 | 比較 `hold_100ms`、`hold_250ms`、`stood`。前兩項要求 55 cm、低速且質心靠近支撐，站穩另要求 60 cm 並連續穩定 0.5 秒 |
| 站穩後又跌倒 | 比較 `stood`、沿賽道前進 1 m 的 `resumed` 與含過渡時間的 `recovering_seconds` |
| 步態退化 | 比較正常起跑、柱林、合法完賽率與時間，保留 W1 的柱林及彎道降速 |
| `invalid_drill_resets_total` 增加 | 保留 `[LEVEL3] isolated drill reset` 整行，確認開局姿態、異常項和關節峰值 |

C.1 舊指令保留在 Git 版本 `17a0fa4`。
