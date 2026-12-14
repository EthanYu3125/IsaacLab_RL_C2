# G1 圓形髖部動作訓練計畫

| 階段 | Git 分支 | 截止（台北時間） | 訓練與驗收 |
|---|---|---|---|
| 1 | `Yu_stage1_round` | 12/12 中午 | 從頭訓練圓形髖部動作，驗收直線前進與穩定性 |
| 2 | `Yu_stage2_round` | 12/15 下午 | 練習足部推蹬起身，驗收恢復前進與環線表現 |
| 3 | `Yu_stage3_round` | 12/18 下午 | 驗收混合地形、柱林跌倒起身與續跑 |

## 本輪｜LEVEL2 順時針圓髖與接地推蹬

零動作直身前倒，現有策略髖部彎約 90° 後坐倒。兩組都從零開始，固定低速比較。

```bash
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
for clockwise in false true; do
  uv run isaaclab train --rl_library skrl --task "$task" --viz none \
    --num_envs 512 --seed 42 --max_iterations 5000 env.race_level=LEVEL2 \
    env.forward_speed=0.8 env.rewards.round_hip_clockwise="$clockwise"
done
```

false 沿用原圓髖，true 改為順時針並加入逆轉與接地腳反向懲罰。回放沿用各組設定，每組 20 回合記錄起步成功數、首次跌倒距離、前倒／坐倒次數及倒地後能否站穩續走。保留 SHA、設定、事件檔及 checkpoint。先看起步，正式速度另驗收。
