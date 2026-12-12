# G1 圓形髖部動作訓練計畫

| 階段 | Git 分支 | 截止（台北時間） | 訓練與驗收 |
|---|---|---|---|
| 1 | `Yu_stage1_round` | 12/12 中午 | 從頭訓練圓形髖部動作，驗收直線前進與穩定性 |
| 2 | `Yu_stage2_round` | 12/15 下午 | 練習足部推蹬起身，驗收恢復前進與環線表現 |
| 3 | `Yu_stage3_round` | 12/18 下午 | 驗收混合地形、柱林跌倒起身與續跑 |

## 本輪｜LEVEL2 從零訓練圓髖步態

同步 `Yu_stage2_round`。第一輪沿用髖屈伸 0.24 rad、內外展 0.10 rad、每腿 1 Hz 與半週期相位獎勵。先跑 10 次檢查啟動，再把更新數改為 2,000。命令省略 checkpoint，兩次各自從零訓練。

```bash
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 10 env.race_level=LEVEL2
```

LEVEL2 只在依序通過所有檢查點並合法越線，或達 25 秒時自動重設。碰欄、跌倒和出界後仍繼續同一回合。回放記錄直段偏離、過彎、實際髖部擺幅、出界及是否能返回。若側面穿欄再現，記下位置與影片，以確認是從柵欄間隙穿出或穿過碰撞幾何。訓練紀錄中核對圓髖兩項的事件值。
