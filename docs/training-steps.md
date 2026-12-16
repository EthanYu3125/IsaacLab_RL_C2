# G1 LEVEL3 訓練計畫

以 12/15 22:39 的 `best_agent.pt` 為基準。這組模型曾通過柱林並完跑一次。每階段回放 20 回合，暫以 16 回合成功為晉級門檻，保留各階段最佳模型供下一階段續訓。

| 階段 | 訓練方式 | 成功條件 |
|---|---|---|
| A 穿過柱林 | 設定 `env.race_level=LEVEL3`，從起點出發，先不加推擠 | 沿賽道穿過柱林，保持站立越過最後一排柱子並繼續前進 |
| B 完成 LEVEL3 | 從 A 續訓，保留柱林，練習完整賽道，不加推擠 | 在回合時限內依序通過檢查點並觸發完賽判定 |
| C 受推後恢復 | 從 B 續訓，規劃在 LEVEL3 每隔固定時間施加方向和力道隨機的水平推擠 | 受推後保持平衡或跌倒後自行站起，恢復沿賽道前進並完賽 |

C 階段分開記錄受推未倒、跌倒後成功續跑及跌倒後未恢復的次數。若沒有跌倒樣本，另提高推擠強度測試起身能力。定時推擠尚待實作。

## A、B 基準回放

`RewardsCfg` 採用 22:39 的獎勵參數，僅關閉限 LEVEL1 使用的 `pedal_b2`。訓練時須指定 `env.race_level=LEVEL3`。以下指令預設使用自動速度。

```bash
bash scripts/recovery.sh l3
bash scripts/recovery.sh l3 path/to/candidate.pt
```

## 附錄｜舊版 LEVEL2 仰躺起身實驗

以下保留舊實驗的重現步驟。這組指令只用於 LEVEL2 起身練習與對照回放。

在訓練伺服器專案根目錄執行。腳本預設讀取 `logs/skrl/humanoid_gait_rl_g1/2026-12-15_22-39-09_ppo_torch/checkpoints/best_agent.pt`。若伺服器位置不同，以 SOURCE_PT 指定同檔。訓練前核對 SHA-256。新紀錄使用獨立的訓練輸出目錄。

```bash
bash scripts/recovery.sh smoke
```

100 次更新後核對載入的是 best_agent.pt、fallen_fraction 為 0.75、首批仰躺姿勢無穿地、回饋無 NaN。正式訓練從同一基準續訓 5000 次，512 個環境，seed 42。

```bash
bash scripts/recovery.sh train
```

### 驗收

先以原模型測基準，再用相同命令加上候選檔案。rise 固定仰躺，l2、l3 正常起跑且不啟用起身練習。兩關預設自動速度，若原回放有指定速度，請在兩次對照都設定相同的 SPEED。

```bash
read -r -p '起身候選模型路徑 ' candidate
for mode in rise l2 l3; do
  bash scripts/recovery.sh "$mode"
  bash scripts/recovery.sh "$mode" "$candidate"
done
```

- rise 每組 20 回合。逐回合查看 recovery 的 pushed、launched、landed、stood、resumed。仰躺後 0.3 秒內不計推蹬。腳部支撐並上升後 0.6 秒內骨盆抬高 16 cm 計彈起，不要求完全離地。足部支撐、骨盆高至少 60 cm、直立投影至少 0.85、垂直速率低於 0.5 m/s 連續 0.2 秒計落地，連續 2 秒計站穩。接著保持直立沿起跑軸前進 1 m 計續行。
- 訓練時約 75% 仰躺、25% 站立。Metrics/recovery_* 依仰躺子集統計，沒有仰躺樣本的重設批次不納入驗收。監看 recovery_trials。側面回放另記二次摔倒及是否確實用腳推地。
- l2、l3 各記 20 回合的完賽、時間、柱林通過及首次跌倒位置。確認起身改善且跑步未退步才考慮選用新模型。保留 SHA、命令、設定、事件檔與逐回合紀錄。
