# G1 圓形髖部動作訓練計畫

| 階段 | Git 分支 | 截止（台北時間） | 訓練與驗收 |
|---|---|---|---|
| 1 | `Yu_stage1_round` | 12/12 中午 | 從頭訓練圓形髖部動作，驗收直線前進與穩定性 |
| 2 | `Yu_stage2_round` | 12/15 下午 | 練習足部推蹬起身，驗收恢復前進與環線表現 |
| 3 | `Yu_stage3_round` | 12/18 下午 | 驗收混合地形、柱林跌倒起身與續跑 |

## 分階段目標

12/14 兩組回放皆起步跌倒，原設定跌倒後仍跑到超時。以下是本輪暫定門檻，每階段以 20 回合回放驗收，未達標先分析失敗型態。

| 目標 | 訓練方式 | 進入下一階段的條件 |
|---|---|---|
| 1 站穩與起步 | 從零訓練，關閉圓髖，跌倒重設 | 至少 16/20 回合在前 3 秒未倒，且沿起跑方向淨前進至少 1 m |
| 1.5 直線行走 | LEVEL1 直道，從目標 1 權重續訓 | 20 回合至少 16 次在 10 秒內合法通過 10 m 且全程骨盆橫向偏移不超過 0.5 m |
| B 腳踏車式旋轉 | LEVEL1 直行，兩腳在骨盆座標 X-Z 平面交替順轉 | 16/20 回合達到直行門檻，兩腳各有完整順轉，回放確認腳掌交替抬起與後蹬 |
| C 仰躺借力起身 | LEVEL2 專用練習，載入 B 模型，取消跌倒終止 | 16/20 回合觀察到旋腿接地後起身，持續站穩 2 秒再前進 1 m |

## 12/15｜先 B 後 C

不再用髖 Pitch／Roll 畫圓。從側面看，前方朝右、上方朝上，腳踝在下方時向後掃。以骨盆為座標原點，橢圓中心在下方 0.58 m，前後半徑 0.18 m、上下半徑 0.075 m，目標各 1 Hz。這些尺寸需要回放校準。

在訓練伺服器專案根目錄用 Bash 執行。先載入 13:46 組末次權重，確認啟動紀錄有載入模型。每階段先跑 100 次更新，確認無 NaN、指標有值，再以同一來源跑 5000 次。

```bash
git rev-parse HEAD
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
source_pt=logs/skrl/humanoid_gait_rl_g1/2026-12-15_13-46-00_ppo_torch/checkpoints/agent_240000.pt
common=(env.forward_speed=1.2 env.rewards.startup_training=true
  env.rewards.bicycle_training=true env.rewards.round_hip_clockwise=false
  env.rewards.round_hip_motion=0.0 env.rewards.round_hip_phase=0.0
  env.rewards.base_height=1.5 env.rewards.upright=1.0
  env.rewards.track_lin_vel_xy_exp=2.0 env.rewards.track_ang_vel_z_exp=1.0
  env.rewards.feet_air_time=0.5)
stage_b=(env.race_level=LEVEL1 env.sprint_length=10.0
  env.rewards.sprint_progress=3.0 env.rewards.sprint_finish=10.0
  env.rewards.sprint_lateral=-1.0 env.rewards.sprint_heading=-1.0)
stage_c=(env.race_level=LEVEL2 env.rewards.recovery_training=true
  env.rewards.ang_vel_xy_l2=-0.015 env.rewards.flat_orientation_l2=-0.3)
train_g1_stage() {
  test -f "$1" || { echo "找不到模型 $1"; return 1; }
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --checkpoint "$1" --num_envs 512 --seed 42 --max_iterations "$2" "${common[@]}" "${@:3}"
}
play_g1_stage() {
  uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 \
    --visualizer newton_gl --checkpoint "$1" "${common[@]}" "${@:2}"
}
train_g1_stage "$source_pt" 100 "${stage_b[@]}"
```

B 短測通過後，在同一個 shell 執行以下指令。比較來源與 B 的步態、完賽和橫移。看 Metrics/pedal_left_hz、pedal_right_hz 的淨轉速、pedal_opposition（接近 1 表示反相）、pedal_left_turns_per_s、pedal_right_turns_per_s（單腳完整圈數／秒）。原地旋腿沒有 B 的正分。

```bash
train_g1_stage "$source_pt" 5000 "${stage_b[@]}"
read -r -p 'B 入選 checkpoint 路徑 ' b_pt
play_g1_stage "$b_pt" "${stage_b[@]}"
```

## C 起身練習

B 回放達標後再執行。C 每回合近仰躺生成，先看是否穿地、自然反彈或未接地。腳踝近期順轉後同側腳接地，骨盆上升才計推蹬。Metrics/recovery_stood 及 recovery_resumed 分別記錄站穩和續行，另以側面回放確認實際借力。這是仰躺專項，未驗收俯臥、側倒或環線。

```bash
train_g1_stage "$b_pt" 100 "${stage_c[@]}"
# 短測通過後
train_g1_stage "$b_pt" 5000 "${stage_c[@]}"
read -r -p 'C 入選 checkpoint 路徑 ' c_pt
play_g1_stage "$c_pt" "${stage_c[@]}"
```

保存 SHA、來源模型、設定、事件檔、checkpoint 及各 20 回合結果。C 的兩項成功獎勵每回合各發一次。
