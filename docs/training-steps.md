# 訓練操作步驟

每輪在共用伺服器的獨立 clone 或 worktree 操作。第一階段 12/12 中午使用 `Yu_stage1`，第二階段 12/15 下午使用 `Yu_stage2`，第三階段 12/18 下午使用 `Yu_stage3`，均為台北時間。

1. 同步該階段分支並記下 `git rev-parse HEAD`。若要用期中模型續訓，兩組都在訓練時帶入相同的 `--checkpoint`。
2. 先跑 10 次迭代確認訓練能啟動並產生 checkpoint。正式比較固定種子、初始權重、環境數與迭代數。第一階段候選組範例如下，基準組省略最後兩個設定。

```bash
git rev-parse HEAD
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 64 --seed 42 --max_iterations 10 env.race_level=LEVEL1 \
  env.rewards.sprint_progress=0.5 env.rewards.sprint_finish=1.0
```

3. 用 `isaaclab play` 在相同測試條件下評估兩組 checkpoint。記錄總回合數、完賽數與秒數、未完賽距離，以及跌倒、碰欄、逾時與 NaN。
4. 匯出摘要。範例對應第一階段跑 10 次迭代的候選組，已展開 reward 設定，不需要先宣告 Bash 變數。將兩個路徑與 `<訓練當時的 Git SHA>` 換成實際值。若有續訓，在匯出指令附加 `--initial-checkpoint` 與起始模型路徑。

```bash
uv run python scripts/export_training_summary.py "/實際/TensorBoard事件目錄" \
  reports/stage1/candidate-smoke-seed42.json \
  --commit "<訓練當時的 Git SHA>" --variant candidate --level LEVEL1 \
  --seed 42 --num-envs 64 --max-iterations 10 --checkpoint "/實際/模型.pt" \
  --override env.rewards.sprint_progress=0.5 --override env.rewards.sprint_finish=1.0
```

舊指令的 `$sha` 是訓練當時的 Git SHA，`$iterations` 是當時的 `--max_iterations`，`$progress` 和 `$finish` 是上方兩個完整的 `env.rewards.…=數值` 設定。若當時未記 SHA，先從該次 checkout 的 Git 紀錄核對；只有確認訓練後沒有切換或更新 commit 時，才使用目前的 `git rev-parse HEAD`。基準組改用 `--variant baseline`、另一個 JSON 檔名及對應路徑，並省略兩個 `--override`。

5. 將 JSON 與回放統計提交至該階段分支，推送前同步隊友變更。Repo 是公開的，checkpoint、原始事件、完整日誌與影片留在伺服器。
