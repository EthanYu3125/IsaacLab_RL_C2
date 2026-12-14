# G1 圓形髖部動作訓練計畫

| 階段 | Git 分支 | 截止（台北時間） | 訓練與驗收 |
|---|---|---|---|
| 1 | `Yu_stage1_round` | 12/12 中午 | 從頭訓練圓形髖部動作，驗收直線前進與穩定性 |
| 2 | `Yu_stage2_round` | 12/15 下午 | 練習足部推蹬起身，驗收恢復前進與環線表現 |
| 3 | `Yu_stage3_round` | 12/18 下午 | 驗收混合地形、柱林跌倒起身與續跑 |

## LEVEL2 分階段目標

12/14 兩組回放皆起步跌倒，原設定跌倒後仍跑到超時。以下是本輪暫定門檻，每階段以 20 回合回放驗收，未達標先分析失敗型態。

| 目標 | 訓練方式 | 進入下一階段的條件 |
|---|---|---|
| 1 站穩與起步 | 從零訓練，關閉圓髖，跌倒重設 | 至少 16/20 回合在前 3 秒未倒，且沿起跑方向淨前進至少 1 m |
| 2 順時針圓髖 | 從目標 1 入選模型續訓，保留站立與重設，逐步加入順時針與交替獎勵 | 維持起步門檻，至少 16/20 回合可見左右腿交替踏步且接地腳相對骨盆後移 |
| 3 推蹬起身 | 取消跌倒重設，放寬屈髖限制，加入倒地後抬升骨盆與恢復直立獎勵 | 20 次跌倒中至少 16 次能站穩 2 秒並續走 1 m，再以正式速度驗收 50 m／25 秒 |

## 本輪執行目標 1

使用含本輪變更的版本。先跑 100 次 PPO 更新，確認可重設、無 NaN、圓髖各項為零，並核對坐倒或前倒時 failed 有計數。通過後將 iterations 改為 5000 從零正式訓練。兩次均使用下列設定。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
iterations=100
settings=(env.race_level=LEVEL2 env.forward_speed=0.8
  env.rewards.startup_training=true env.rewards.track_ang_vel_z_exp=0.5
  env.rewards.round_hip_motion=0.0 env.rewards.round_hip_phase=0.0
  env.rewards.round_hip_clockwise=false)
git rev-parse HEAD
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --num_envs 512 --seed 42 --max_iterations "$iterations" "${settings[@]}"
```

回放時沿用相同 settings，單環境逐回合記下前 3 秒淨前進距離、首次跌倒時間、前倒或坐倒。保留 SHA、設定、事件檔和 checkpoint。1250 步超時或未完賽都不能單獨判定起步成敗。

骨盆目標暫用預設高度 0.74 m。相對場地原點低於 0.45 m 或根部傾斜超過 60° 即重設。若正常踏步也重設，先檢查高度。目標 1 開關會強制關閉圓髖，目標 2 需另行拆分開關。

本機已通過 9 組純量邏輯測試，尚無 Isaac Lab 模擬或回放結果。
