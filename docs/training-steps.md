# G1 圓形髖部動作訓練計畫

| 階段 | Git 分支 | 截止（台北時間） | 訓練與驗收 |
|---|---|---|---|
| 1 | `Yu_stage1_round` | 12/12 中午 | 從頭訓練圓形髖部動作，驗收直線前進與穩定性 |
| 2 | `Yu_stage2_round` | 12/15 下午 | 練習足部推蹬起身，驗收恢復前進與環線表現 |
| 3 | `Yu_stage3_round` | 12/18 下午 | 驗收混合地形、柱林跌倒起身與續跑 |

## 本輪｜排查 LEVEL2 起步坐倒

圓髖組與關閉組各跑 5,000 次 PPO 更新，保存的環境設定只差兩項圓髖權重，回放皆在起步跌倒。先用零動作在同一關卡檢查預設關節目標能否讓模型站住。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
uv run isaaclab zero_agent --task "$task" --num_envs 1 \
  --visualizer newton_gl env.race_level=LEVEL2
```

看前 3 秒是否坐倒。若零動作也坐倒，先查預設關節姿態、生成高度和腳著地情形。若能站穩，再把自動速度命令換成 0.8 m/s，保持圓髖關閉，從零訓練 5,000 次作為低速起步對照。

```bash
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --num_envs 512 --seed 42 --max_iterations 5000 env.race_level=LEVEL2 \
  env.forward_speed=0.8 env.rewards.round_hip_motion=0.0 env.rewards.round_hip_phase=0.0
```

回放低速組時沿用 `env.forward_speed=0.8`，記下 20 回合中成功起步數及初次跌倒前的距離。低速測試先看起步，50 公尺／25 秒的完賽比較留到恢復正式速度後。
