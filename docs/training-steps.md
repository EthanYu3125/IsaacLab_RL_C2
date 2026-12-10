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
rm reports/stage1/candidate-smoke-seed42.json
uv run python scripts/export_training_summary.py "/實際/TensorBoard事件目錄" \
  reports/stage1/candidate-smoke-seed42.json \
  --commit "<訓練當時的 Git SHA>" --variant candidate --level LEVEL1 \
  --seed 42 --num-envs 64 --max-iterations 10 --checkpoint "/實際/模型.pt" \
  --override env.rewards.sprint_progress=0.5 --override env.rewards.sprint_finish=1.0
```

舊指令的 `$sha` 是訓練當時的 Git SHA，`$iterations` 是當時的 `--max_iterations`，`$progress` 和 `$finish` 是上方兩個完整的 `env.rewards.…=數值` 設定。若當時未記 SHA，先從該次 checkout 的 Git 紀錄核對；只有確認訓練後沒有切換或更新 commit 時，才使用目前的 `git rev-parse HEAD`。基準組改用 `--variant baseline`、另一個 JSON 檔名及對應路徑，並省略兩個 `--override`。

5. 將 JSON 與回放統計提交至該階段分支，推送前同步隊友變更。Repo 是公開的，checkpoint、原始事件、完整日誌與影片留在伺服器。

## 第一階段｜多環境長訓

先以 512 個環境短跑 50 次 PPO 更新。若共用 GPU 有餘裕，可再用 1,024 個環境跑一次。兩次順序執行，沿用相同 reward、種子和初始權重。比較 `環境數 × 50 × 24 ÷ Training time`，單位為 transitions/s。512 優先，若 1,024 的吞吐量更高且記憶體有餘裕，再選 1,024。

```bash
n=512  # 比較組改為 1024
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs "$n" --seed 42 --max_iterations 50 env.race_level=LEVEL1 \
  env.rewards.sprint_progress=0.5 env.rewards.sprint_finish=1.0
```

開始長訓前，從短測 run 的 `params/env.yaml` 核對 `num_envs` 與兩個 reward 權重，並確認有產生 checkpoint。以 4 小時為目標時，可預留約 20 分鐘給啟動與存檔。`--max_iterations` 估算為 `50 × 13200 ÷ 短測 Training time 秒數`，向下取整。512 個環境的伺服器實測為 500 次更新約 5 分鐘，因此同條件下用 `--num_envs 512 --max_iterations 22000`，預估訓練約 3 小時 40 分鐘。可用同一條指令在 `tmux` 啟動長訓；GPU 負載有變動時，以實際進度更新預估。若原本使用期中 checkpoint，短測與長訓使用同一份初始權重。

無畫面時可從 TensorBoard 查看 `Episode_Termination/finished`、`failed`、`sprint_progress` 與 `Metrics/error_vel_xy`。終止標量用於看趨勢，完賽率仍需用逐回合評估計算。長訓完成後另存 JSON，例如 `reports/stage1/candidate-512env-long-seed42.json`，填本次實際的環境數及迭代數。

## Git／LFS 推送故障排除 SOP

適用於 VS Code 發佈／推送卡住或失敗。一次只保留一個 push；不要因為卡住就反覆按「發佈」。

1. **確認分支與提交。** 在專案根目錄執行，並確認目前分支是預期的階段分支、工作目錄內容正確：

   ```bash
   git status --short --branch
   git branch --show-current
   git rev-parse HEAD
   git ls-remote origin refs/heads/Yu_stage1
   ```

   將 `Yu_stage1` 換成目前階段分支。`git ls-remote` 只查詢遠端分支 SHA，不會推送；記下本地與遠端 SHA。若遠端有本地尚未包含的隊友提交，先停止並按團隊流程整合，**不要 force push**。

2. **中止卡住的推送。** 優先使用 VS Code 的取消操作；若 GUI 沒有取消選項，可在終端機找出相關程序：

   ```bash
   ps -eo pid,ppid,etime,stat,args | grep -E '[g]it push|[g]it-lfs pre-push|[g]it-lfs-transfer'
   ```

   對照命令列確認 PID 屬於本次 push。執行下列指令前，將尖括號中的佔位符換成實際 PID：

   ```bash
   kill -INT <git-push-PID>
   ```

   如果 `git-lfs pre-push` 或 `git-lfs-transfer` 子程序仍存在，重新檢查它們的 PID，僅對確認屬於本次 push 的程序送出 `kill -TERM <PID>`。不要使用 `killall`、廣泛的 `pkill`，也不要直接對不明程序使用 `kill -9`。確認舊程序都停止後再繼續。

3. **確認 SSH 與 LFS 狀態。**

   ```bash
   ssh -T git@github.com
   git lfs status
   ```

   SSH 認證成功表示基本 SSH 連線可用；若失敗，先修復 SSH key／GitHub 權限。若 push 卡在 `git-lfs-transfer`，嘗試下一步的單次 HTTPS 基本傳輸。

4. **單次改用 LFS HTTPS 基本傳輸推送。**

   ```bash
   git -c lfs.basictransfersonly=true push origin Yu_stage1
   ```

   將分支名換成目前階段分支。這個選項只作用於這次命令，不會永久修改 Git 設定，也不會略過 LFS 檔案上傳；它讓 LFS 避開自訂 SSH 傳輸，改用基本 HTTP(S) 傳輸。Git 本身仍依 `origin` 設定的 URL 推送。不要用 `GIT_LFS_SKIP_PUSH` 或其他方式跳過 LFS。

5. **確認遠端確實收到提交。** Push 成功後再查遠端 SHA：

   ```bash
   git rev-parse HEAD
   git ls-remote origin refs/heads/Yu_stage1
   ```

   正常情況下，遠端分支 SHA 應與 `git rev-parse HEAD` 相同；若不同，先確認是否有其他人同時更新分支，不要直接 force push。若再次失敗，停止重試並保存錯誤訊息，另外檢查：

   ```bash
   git lfs logs last
   ```

   分享診斷輸出前先移除任何 token、密碼或私人路徑。不要用 force push 作為推送故障的解法。
