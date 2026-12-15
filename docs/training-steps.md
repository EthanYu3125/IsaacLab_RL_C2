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
| 2 順時針圓髖 | 從目標 1 入選模型續訓，保留站立與重設，逐步加入順時針與交替獎勵 | 維持起步門檻，至少 16/20 回合可見左右腿交替踏步且接地腳相對骨盆後移 |
| 3 推蹬起身 | 取消跌倒重設，放寬屈髖限制，加入倒地後抬升骨盆與恢復直立獎勵 | 20 次跌倒中至少 16 次能站穩 2 秒並續走 1 m，再以正式速度驗收 50 m／25 秒 |

## 本輪執行目標 1.5

12/14 15:49 組末段平均存活 1248/1250 步，回放仍走不直。保留平衡能力，在 LEVEL1 練習 10 m。以 1.2 m/s 起跑，預留起步時間。LEVEL1 瞄準前方 1.5 m 的中線，LEVEL2 沿用環線引導點。兩者偏航時連續降速，90° 以上仍保留當地目標速度的 15%。LEVEL3 不變。

在訓練伺服器專案根目錄用 Bash 執行。先確認 train 支援 --checkpoint，啟動時核對載入的是 15:49 組。先試跑 100 次更新，確認有載入權重、無 NaN 且指標有值，再把 iterations 改成 5000 從同一來源正式續訓。

```bash
git rev-parse HEAD
uv run isaaclab train --help | grep -i checkpoint
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
runs=logs/skrl/humanoid_gait_rl_g1
source_pt="$runs/2026-12-14_15-49-33_ppo_torch/checkpoints/agent_120000.pt"
iterations=100
settings=(env.race_level=LEVEL1 env.sprint_length=10.0 env.forward_speed=1.2
  env.rewards.startup_training=true env.rewards.base_height=1.5 env.rewards.upright=1.0
  env.rewards.track_lin_vel_xy_exp=2.0 env.rewards.track_ang_vel_z_exp=1.0
  env.rewards.sprint_progress=3.0 env.rewards.sprint_finish=10.0
  env.rewards.sprint_lateral=-1.0 env.rewards.sprint_heading=-1.0
  env.rewards.feet_air_time=0.5 env.rewards.round_hip_motion=0.0
  env.rewards.round_hip_phase=0.0 env.rewards.round_hip_clockwise=false)
test -f "$source_pt" && uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --checkpoint "$source_pt" --num_envs 512 --seed 42 --max_iterations "$iterations" "${settings[@]}"
```

正式訓練後，在同一個 shell 指定新模型路徑。另用 source_pt 回放原模型作對照。

```bash
read -r -p '本輪 checkpoint 路徑 ' model
uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 \
  --visualizer newton_gl --checkpoint "$model" "${settings[@]}"
```

單環境每回合看 sprint finished 與 max_lateral_m。各記錄 20 回合，另註記滑行、跳躍或交替步行。TensorBoard 的 Metrics/straight_finish_rate 是重設批次的平均值，驗收以回放為準。保存 SHA、設定、事件檔、模型與逐回合紀錄。LEVEL1 沿用原本的軀幹碰撞、觸欄及傾倒判定。

## 12/15 跨關卡起步方向對照

固定 1.2 m/s 後 LEVEL2、LEVEL3 仍在起步前跌倒。用同一個實際回放模型，先看 LEVEL1 基準，再比較各關原指令與前 2 秒套用直道指令的結果。每次回放觀察起步後關閉視窗進入下一組。

```bash
read -r -p '原回放 checkpoint 路徑 ' model
for pair in LEVEL1:false LEVEL2:false LEVEL2:true LEVEL3:false LEVEL3:true; do
  uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
    --visualizer newton_gl --num_envs 1 --checkpoint "$model" --seed 42 \
    env.race_level="${pair%:*}" env.forward_speed=1.2 env.log_startup=true \
    env.replay_straight_start="${pair#*:}" 2>&1 | tee "startup-${pair%:*}-${pair#*:}.log"
done
```

route 和 straight 分別是同一姿態下的賽道與直道指令，依序為前進、側向速度及偏航角速度。override=true 時前 2 秒使用 straight。先看跌倒前指令是否已分歧，再比較腳部接觸峰值、骨盆高度、直立程度與前次動作大小。只有直道組能起步才支持引導方式影響穩定性的推測。診斷開關預設關閉，僅單環境生效。
