# G1 LEVEL3 訓練計畫

## C.1｜從 W1 第 6,000 步練習跌倒起身

從 `2026-12-16_21-33-53_ppo_torch/checkpoints/agent_6000.pt` 續訓。先驗證翻正、收腿和反覆推蹬，再看站起與續行。暫不加入推擠。以下指令在伺服器專案根目錄的同一個 Bash 終端執行。

| 組別 | 數量 | 開局與重設 |
|---|---:|---|
| 步態維持 | 307 | 正常起步，跌倒立即重設 |
| 自然跌倒 | 103 | 正常起步，跌倒繼續，140 秒重設 |
| 起身專練 | 102 | 仰躺、趴姿、左側躺、右側躺、坐姿隨機選一，每 8 秒重設 |

### 1. 量測 W1 速度

W1 的 4.5 m/s 是獎勵封頂值，舊紀錄只保留平均速度。以下回放會逐回合記錄在賽道內且未倒地時，沿賽道切線的最大前進速度。至少觀察一個正常完賽回合，建議跑滿 20 回合再關閉視窗。若有穿模或異常尖峰，先排除該回合再用其餘完賽資料。沒有完賽紀錄時不要啟動續訓。

```bash
root=logs/skrl/humanoid_gait_rl_g1
base="$root/2026-12-16_21-33-53_ppo_torch/checkpoints/agent_6000.pt"
sha=d679112ed265e43209ff5c4b41d2031fb11a6db6a96b77673f8b3a31e515c7a6
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
git rev-parse HEAD
unset cap
log=$(mktemp "$root/c1-w1-XXXXXX")
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
PYTHONUNBUFFERED=1 uv run isaaclab play --rl_library skrl --task "$task" \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.0 2>&1 | tee "$log"
```

```bash
cap=$(awk -F 'peak_mps=' '/LEVEL3 first_finish_s=/ && $2+0 > peak {peak=$2+0} END {if (peak>0) printf "%.6f", peak}' "$log")
printf 'W1 peak = %s m/s, log = %s\n' "$cap" "$log"
```

C.1 保留 1 m/s 巡航提示與原有柱林、彎道減速。前進加分在 1.3 m/s 或實測上限中較低者封頂，降速路段不給前進加分。超過 W1 回放峰值時，按超出速度的平方扣分。這是軟限制，沒有截斷物理速度。下列命令都沿用同一個實測值，實際值記在 `params/env.yaml`。

### 2. 短訓 300 次更新

```bash
test -n "$cap" && printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --num_envs 512 --seed 42 --max_iterations 300 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.0 "env.rewards.level3_speed_cap=$cap" \
  agent.agent.learning_rate=0.0001 agent.agent.experiment.checkpoint_interval=1200 \
  agent.agent.experiment.write_interval=240
```

先用第 4 節回放短訓的 `agent_7200.pt`。觀察五種起始姿態是否穿地、反彈或卡住，確認沒有 NaN，正常回放仍能起步。TensorBoard 以 `Metrics/drill_*` 與 `Metrics/recovery_*` 分別檢查專練及自然跌倒。記錄 trials、pushed、height_35、height_45、height_55、stood、resumed 和 down_seconds。沒有跌倒樣本時不判定成功率。

### 3. 從同一個 W1 模型正式續訓

```bash
test -n "$cap" && printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task "$task" --viz none \
  --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.0 "env.rewards.level3_speed_cap=$cap" \
  agent.agent.learning_rate=0.0001 agent.agent.experiment.checkpoint_interval=1200 \
  agent.agent.experiment.write_interval=240
```

### 4. 分別驗收起身與跑步

輸入候選模型路徑，先看起身專練，關閉視窗後再看正常起跑。兩組各觀察 20 回合。對 W1 原模型及 C.1 候選採用同一流程。

```bash
read -r -p '候選模型路徑 ' model
test -n "$cap" && test -f "$model" &&
for drill in true false; do
  uv run isaaclab play --rl_library skrl --task "$task" --visualizer newton_gl \
    --num_envs 1 --seed 42 --checkpoint "$model" env.race_level=LEVEL3 env.forward_speed=1.0 \
    "env.rewards.level3_speed_cap=$cap" "env.rewards.level3_drill_replay=$drill"
done
```

C.1 先看失敗後是否再推蹬、能否收腿與抬升。另記站穩 0.5 秒、續行 1 m、柱林通過率、有效完賽時間和速度峰值。保留測速日誌、Git SHA、命令、完整訓練輸出與逐回合結果。C.2 驗收可靠起身與續行，C.3 再加入定時推擠。

## 附錄 B.1｜三組巡航速度權重比較（重現請用 3cd8770）

12/16 五影格測速紀錄為 18:06 組 66.44 秒、20:41 組 57.84 秒。三組從 20:41 的 `agent_120000.pt` 獨立續訓。該次 `best_agent.pt` 對應 12,000 步，最後 12,000 步的完賽時間紀錄平均 52.55 秒。兩種量測方式不同，請先回放共同起點。

| 組別 | `level3_forward_speed` | 沿賽道 3 m/s 時的額外分數／秒 | 最高額外分數／秒 |
|---|---:|---:|---:|
| W1 | 1.0 | 3.0 | 4.5 |
| W2.5 | 2.5 | 7.5 | 11.25 |
| W5 | 5.0 | 15.0 | 22.5 |

三組共用 `rewards.py` 的 4.5 m/s 計分上限。原版 1.8 m/s 以上沒有額外誘因，W1 用來觀察放寬上限後的表現。保留 1 m/s 巡航提示、1.3 倍追蹤目標、柱林和彎道自動降速、70/30 混合訓練及原有踩踏權重。降速路段維持原提示且不給額外速度分。只在這次比較中用命令列切換尚待選定的權重。

### 1. 核對模型並回放基準

在訓練伺服器專案根目錄用 Bash 執行，以下步驟共用同一終端。若使用本機紀錄，將 `root` 改成 `logs`。用相同的五影格設定測速，另記模擬時間。回放滿 20 回合看到 `LEVEL3 finished=` 後關閉視窗。

```bash
root=logs/skrl/humanoid_gait_rl_g1
base="$root/2026-12-16_20-41-13_ppo_torch/checkpoints/agent_120000.pt"
sha=3a45c1abffaa40b30c0fc3371c96e7dbd620e45dea616f9c3df3298bd5d52f51
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
git rev-parse HEAD
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab play --rl_library skrl --task "$task" --visualizer newton_gl \
  --num_envs 1 --seed 42 --checkpoint "$base" env.race_level=LEVEL3 env.forward_speed=1.0
```

### 2. 依序訓練三組

每組 5,000 次更新、120,000 步，每 1,200 步存檔，每 240 步寫入指標。每組獨立載入相同模型，保留完整終端輸出。若單組失敗，查該組日誌；其餘組仍會執行。從各次輸出的 `params/env.yaml` 核對權重，從 `params/agent.yaml` 核對存檔間距。

```bash
(
  set -euo pipefail
  printf '%s  %s\n' "$sha" "$base" | sha256sum -c -
  out=$(mktemp -d "$root/b1-speed-XXXXXXXX")
  echo "$out"
  git rev-parse HEAD > "$out/commit.txt"
  failed=0
  for weight in 1.0 2.5 5.0; do
    echo "B.1 weight=$weight checkpoint=$base"
    if ! uv run isaaclab train --rl_library skrl --task "$task" --viz none \
      --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
      env.race_level=LEVEL3 env.forward_speed=1.0 "env.rewards.level3_forward_speed=$weight" \
      agent.agent.learning_rate=0.0001 agent.agent.experiment.checkpoint_interval=1200 \
      agent.agent.experiment.write_interval=240 2>&1 | tee "$out/weight-$weight.log"; then
      echo "Training failed for weight=$weight" >&2
      failed=1
    fi
  done
  exit "$failed"
)
```

### 3. 固定預算回放比較

先對三組各自的 `agent_120000.pt` 執行下列指令。若有組別提前中止，另比較三組共同有效的最後存檔，並標記中止原因。可加測各組 `best_agent.pt` 和最快時段附近的存檔。不同權重的總回饋不能直接排名。

```bash
read -r -p '候選模型完整路徑 ' model
uv run isaaclab play --rl_library skrl --task "$task" --visualizer newton_gl \
  --num_envs 1 --seed 42 --checkpoint "$model" env.race_level=LEVEL3 env.forward_speed=1.0
```

每回合等到 140 秒重設，`finish_s=0` 表示未完賽。每 20 回合自動列印一次摘要。另記柱林通過、出界與跌倒，人工排除穿模捷徑。以相同計時口徑比較，先看柱林至少 16/20 且合法完賽率不低於基準，再比較平均完賽時間及最快圈。賽道約 110.66 m，低於 40 秒需全程平均超過 2.77 m/s，低於 30 秒需超過 3.69 m/s。

| 模型 | 柱林通過 /20 | 合法完賽 /20 | 平均秒數 | 最快秒數 | <40 s /20 | <30 s /20 |
|---|---|---|---|---|---|---|
| 20:41 末檔 | — | — | — | — | — | — |
| W1 | — | — | — | — | — | — |
| W2.5 | — | — | — | — | — | — |
| W5 | — | — | — | — | — | — |

保留三次訓練目錄、終端日誌、Git SHA、指令和逐回合結果。TensorBoard 的 `Metrics/first_finish_s` 只統計完賽回合，搭配 `Metrics/lane_speed_mps`、`Metrics/pedal_pairs_per_s` 與實際回放判讀。

## 附錄 A.2｜保留步態與跌倒恢復（歷史重現）

重現這一輪請使用版本 `24ccf1c`。

17:08 模型末期約 99.73% 的時間倒地。本輪回到 16:15 A.1 的 `best_agent.pt`，以回報的約七成柱林通過率作為對照。維持 B2、1.2 m/s 巡航速度及原 PPO 設定，不加推擠。

- `RewardsCfg` 已設 `level3_reset_on_fall = False`、`level3_gait_fraction = 0.70`。512 個環境中 358 個沿用 A.1，跌倒立即重設。其餘 154 個及單環境回放都保留 140 秒回合。
- 恢復組倒地時每秒扣 4 分，停發直立分。動作變化與關節加速度懲罰降至 20%，有效權重分別為 −0.0006、−2.5×10⁻⁸。站起恢復原權重。
- 每回合首次跌倒後，腳接地且骨盆上升速度超過 0.1 m/s 給 0.5 分，隨後骨盆每抬高 1 m 給 3 分，只計新增高度至 0.72 m。腳支撐、骨盆距地至少 0.60 m、直立投影至少 0.85、垂直速率低於 0.5 m/s 持續 0.5 秒給 6 分，再沿賽道切線前進 1 m 給 8 分。每項事件每回合最多一次。

在伺服器專案根目錄依序執行，所有指令共用同一個 Bash 終端。

**1. 核對原模型並回放基準。** 記錄 Git SHA，確認下方輸出為 OK。若使用本機紀錄，把路徑前綴改成 `logs/`。關閉回放後在同一個終端繼續。

```bash
git rev-parse HEAD
base=logs/skrl/humanoid_gait_rl_g1/2026-12-16_16-15-28_ppo_torch/checkpoints/best_agent.pt
sha=21f55447cdb36e17df628d56725f52d2d28e398018702fc5e4b234d1ae8bba0c
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

**2. 短訓 300 次更新。** 共 7,200 步，涵蓋恢復組一個完整回合。核對 16:15 載入紀錄及 `params/env.yaml`，確認無 NaN。步態組仍會產生 `Episode_Termination/failed`。在恢復組超時時查看 `Metrics/recovery_trials`（有跌倒的回合數）、`Metrics/recovery_down_seconds`（全恢復組平均倒地秒數），以及跌倒回合中 `Metrics/recovery_pushed`、`Metrics/recovery_stood`、`Metrics/recovery_resumed` 的比例。無跌倒樣本時不判斷起身能力。另看 `Metrics/pedal_pairs_per_s` 與回放，確認踩踏仍在。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 300 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**3. 正式續訓。** 短訓確認能起步且雙腳仍有踩踏後，從同一份 A.1 原模型開始。PPO 設定值為 0.0001，載入 optimizer 和 KLAdaptiveLR 後以 TensorBoard 的實際學習率為準。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**4. 回放驗收。** 短訓先回放最後一個 checkpoint。正式訓練後分別測試 `agent_12000.pt`、`agent_24000.pt` 和 `best_agent.pt`。每組記錄 20 回合的起步跌倒、首次跌倒位置、雙腳踩踏與柱林通過次數。若踩踏接近零或反覆開局跌倒，保留 A.1 模型。另記跌倒後自行站起並續行的比例。分組後請使用 `Metrics/recovery_down_seconds`，整體跌倒比例混合了兩種回合。沒有跌倒樣本時，起身能力仍待驗證。帶回完整輸出目錄、啟動指令、Git SHA 和回放紀錄。

```bash
read -r -p '回放模型路徑 ' model
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$model" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

## 附錄 A.1｜跌倒立即重設（歷史重現）

僅在重現 A.1 時使用版本 `0daf612`，確認 `level3_reset_on_fall = True`。以下指令共用同一個 Bash 終端。獎勵與模式集中在 `config/g1/rewards.py`。LEVEL3 啟用 B2、骨盆高度及直立獎勵，巡航速度設為 1.2 m/s，彎道和柱林仍會降速。骨盆距地低於 0.45 m 或直立投影低於 0.5 即判跌倒。每次跌倒扣 4 分（權重 −200 × 0.02 秒），當步重設。

**1. 核對原模型並回放基準。** 記錄 Git SHA，確認下方輸出為 OK。若使用本機紀錄，把路徑前綴改成 `logs/`。關閉回放後在同一個終端繼續。

```bash
git rev-parse HEAD
base=logs/skrl/humanoid_gait_rl_g1/2026-12-15_22-39-09_ppo_torch/checkpoints/best_agent.pt
sha=06c814070684600770b6fa1fe4a5e54d176e86a496c567ec3c688f0ef621646c
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```

**2. 短訓 300 次更新。** 共 7,200 步，足以涵蓋一個 140 秒的完整回合。確認載入 22:39，跌倒會立即重設，獎勵無 NaN。檢查 `Metrics/pedal_left_turns_per_s`、`Metrics/pedal_right_turns_per_s`、`Episode_Termination/failed` 和 `Episode_Reward/upright`。用下方回放指令比較起步前三秒及柱林前的姿態。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 300 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**3. 正式續訓。** 短訓確認能起步且雙腳仍有踩踏後，從同一份 22:39 原模型開始。PPO 設定值為 0.0001，載入 optimizer 和 KLAdaptiveLR 後以 TensorBoard 的實際學習率為準。

```bash
printf '%s  %s\n' "$sha" "$base" | sha256sum -c - &&
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --viz none --num_envs 512 --seed 42 --max_iterations 5000 --checkpoint "$base" \
  env.race_level=LEVEL3 env.forward_speed=1.2 agent.agent.learning_rate=0.0001
```

**4. 回放驗收。** 分別測試正式訓練的 `agent_12000.pt`、`agent_24000.pt` 和 `best_agent.pt`。每組記錄 20 回合的起步跌倒、首次跌倒位置、雙腳踩踏與柱林通過次數。若踩踏接近零或反覆開局跌倒，先保留 22:39 基準。帶回完整輸出目錄、啟動指令、Git SHA 和回放紀錄。

```bash
read -r -p '回放模型路徑 ' model
uv run isaaclab play --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 \
  --visualizer newton_gl --num_envs 1 --seed 42 --checkpoint "$model" \
  env.race_level=LEVEL3 env.forward_speed=1.2
```
