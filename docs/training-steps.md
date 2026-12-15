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
| 2 順時針圓髖 | 從目標 1.5 直行模型續訓，保留站立與重設，逐步加入順時針與交替獎勵 | 維持起步門檻，至少 16/20 回合可見左右腿交替踏步且接地腳相對骨盆後移 |
| 3 推蹬起身 | 取消跌倒重設，放寬屈髖限制，加入倒地後抬升骨盆與恢復直立獎勵 | 20 次跌倒中至少 16 次能站穩 2 秒並續走 1 m，再以正式速度驗收 50 m／25 秒 |

## 本輪執行目標 2｜LEVEL1 順時針圓髖

暫停 LEVEL2、LEVEL3 起步排查。沿用 16:46 組的直行、平衡與跌倒重設，先用末次權重。若已確認能直行的是另一個 checkpoint，將 source_pt 指向該檔。先跑 100 次更新，確認載入來源、無 NaN 且左右髖指標都有紀錄，再將 iterations 改為 5000 從同一來源續訓。

```bash
git rev-parse HEAD
uv run isaaclab train --help | grep -i checkpoint
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
runs=logs/skrl/humanoid_gait_rl_g1
source_pt="$runs/2026-12-14_16-46-30_ppo_torch/checkpoints/agent_120000.pt"
iterations=100
settings=(env.race_level=LEVEL1 env.sprint_length=10.0 env.forward_speed=1.2
  env.rewards.startup_training=true env.rewards.base_height=1.5 env.rewards.upright=1.0
  env.rewards.track_lin_vel_xy_exp=2.0 env.rewards.track_ang_vel_z_exp=1.0
  env.rewards.sprint_progress=3.0 env.rewards.sprint_finish=10.0
  env.rewards.sprint_lateral=-1.0 env.rewards.sprint_heading=-1.0
  env.rewards.feet_air_time=0.5 env.rewards.round_hip_motion=1.5
  env.rewards.round_hip_phase=0.4 env.rewards.round_hip_clockwise=true
  env.rewards.round_hip_reverse=-0.5 env.rewards.stance_wrong_way=-0.25
  env.rewards.round_hip_pitch_radius=0.24 env.rewards.round_hip_roll_radius=0.10
  env.rewards.round_hip_left_frequency=1.0 env.rewards.round_hip_right_frequency=1.0)
test -f "$source_pt" && uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --checkpoint "$source_pt" --num_envs 512 --seed 42 --max_iterations "$iterations" "${settings[@]}"
```

正式訓練後，在同一個 shell 指定新模型路徑。另用 source_pt 回放原模型作對照。

```bash
read -r -p '本輪 checkpoint 路徑 ' model
uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 \
  --visualizer newton_gl --checkpoint "$model" "${settings[@]}"
```

每個模型回放 20 回合，記錄 finished、max_lateral_m、hip_left_hz、hip_right_hz。暫定至少 16 回合同時達成 10 秒內通過 10 m、最大橫移不超過 0.5 m、雙髖平均旋速皆為正且左右腿交替踏步。另記滑步、跳躍及接地腳相對骨盆移動方向。

TensorBoard 看 Metrics/hip_left_hz、Metrics/hip_right_hz（正為順轉，目標各 1 Hz，近圓心降權）及 Metrics/straight_finish_rate。平均旋速不能證明完整畫圓，需搭配 Episode_Reward/round_hip_motion、round_hip_phase 和回放確認。保存 SHA、來源模型、設定、事件檔及逐回合紀錄。
