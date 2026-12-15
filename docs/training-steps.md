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

## B2｜從零訓練，對照手臂自由度

兩組皆從隨機初始化開始，不載入 B1 模型或優化器。LEVEL1 直道 10 m、1.2 m/s、512 環境、seed 42、初始學習率 0.0001，保留 KL 自適應。唯一差異是肩肘偏離預設姿勢的權重。第一組 0，第二組 −0.05。兩組手指均為 −0.05，動作變化均為 −0.003。

在訓練伺服器專案根目錄執行。先跑兩組各 100 次 PPO 更新。核對各自 params/env.yaml 的 pedal_b2、joint_deviation_arms 和 params/agent.yaml 的 agent.learning_rate，確認無 NaN。每組的輸出目錄以啟動紀錄為準。

```bash
bash scripts/b2.sh smoke
```

正式訓練依序各跑 5000 次更新，兩組都重新初始化。保留兩個輸出目錄和 Git SHA。

```bash
bash scripts/b2.sh train
```

回放相同訓練步數的 checkpoint，每組 20 回合。

```bash
read -r -p '手臂權重 0 的模型路徑 ' free_pt
read -r -p '手臂權重 -0.05 的模型路徑 ' light_pt
bash scripts/b2.sh play 0.0 "$free_pt"
bash scripts/b2.sh play -0.05 "$light_pt"
```

### 選模

- 先看直行門檻與左右腳完整圈數。記錄 finished、max_lateral_m、pedal_left_turns_per_s、pedal_right_turns_per_s。任一腳沒有完整轉圈就不能算雙腳踩踏成功。
- 比較 Metrics/pedal_pairs_per_s（雙腳完成圈數取較小者再除回合秒數）、pedal_rate_gap_hz、pedal_switches_per_s。側面回放確認兩腳反相、抬腳及接地後蹬。
- 比較 Metrics/arm_deviation_rad（肩肘絕對偏移總和的時間平均）、身體搖晃、跌倒與雙臂是否協助平衡。兩組計分不同，不能只按總分選模。
- B2 達標後再以入選模型練 C。C 使用 LEVEL2、bicycle_training=true、recovery_training=true、pedal_b2=false。
