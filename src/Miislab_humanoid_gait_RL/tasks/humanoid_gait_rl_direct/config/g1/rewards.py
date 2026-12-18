# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward design for the G1 gait task: weights and computation of every reward term live in this file.

Each step, :func:`compute_rewards` returns one raw value per term. The environment multiplies each value
by the weight of the same name in :class:`RewardsCfg` and by ``step_dt``, then sums them into the reward.

Edit only the blocks framed by ``TODO: EDIT BELOW`` and ``TODO: END``.

The C.1 entry point also supports C.2 via RewardsCfg.c2_stage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from Miislab_humanoid_gait_RL.assets.race_track import MIXED_LEVELS

if TYPE_CHECKING:
    from .env import HumanoidGaitRlEnv


# ==================== TODO: EDIT BELOW (C.1 training defaults) ====================
class C1Training:
    """Miislab-G1-C1-Direct-v1 專用。環境與 PPO 設定共用這組預設值。"""

    num_envs = 512
    seed = 42
    forward_speed = 1.0  # m/s 巡航提示，柱林、彎道與偏航時仍由賽道降速。
    iterations = 5000  # 正式更新次數。短訓用 --max_iterations 300 覆寫。
    learning_rate = 0.0001  # 續訓後查看 Learning / Learning rate，optimizer 與 KLAdaptiveLR 會改變實際值。
    checkpoint_interval = 1200  # 單位為環境步數。每 50 次 PPO 更新存一次，方便找回退化前的模型。
    write_interval = 240  # 每 10 次 PPO 更新記錄一次 TensorBoard。


# ==================== TODO: END ====================


@configclass
class RewardsCfg:
    """Reward weights, one per term name returned by :func:`compute_rewards`, and the term parameters."""

    # ==================== TODO: EDIT BELOW (reward weights and parameters) ====================
    # C.1 追蹤方式：先看 Metrics/drill_*（起身專練），再看 Metrics/recovery_*（自然跌倒）。
    # 先確認 trials > 0。兩組長度不同，請分別比較；Episode_Reward/<名稱> 為加權後的回饋。
    # 一般項目每步乘 step_dt = 0.02 s，事件和進度項已在計算時除以 step_dt。

    # 跌倒重設組維持 W1 的步態。正常行走時不放寬關節限制。
    termination = -200.0  # 重設時單次扣 4 分。另兩組使用下方 fallen_time。
    track_lin_vel_xy_exp = 1.5
    track_ang_vel_z_exp = 1.0
    ang_vel_xy_l2 = -0.05
    flat_orientation_l2 = -1.0
    dof_torques_l2 = -1.5e-7
    dof_acc_l2 = -1.25e-7
    action_rate_l2 = -0.003  # 觀察起步抖動、推蹬幅度及動作變化成本；倒地另乘 fallen_action_scale。
    dof_pos_limits = -0.3
    joint_deviation_hip = -0.1
    joint_deviation_arms = -0.05
    joint_deviation_fingers = -0.05
    joint_deviation_torso = -0.1
    feet_air_time = 0.5
    feet_slide = -0.1
    sprint_progress = 2.0
    sprint_finish = 10.0
    sprint_lateral = -1.0
    sprint_heading = -1.0
    pillar_proximity = 0.0

    # C.1 重點一：保留 W1 速度。比較 first_finish_s、lane_speed_mps、柱林通過率與回放 peak_mps。
    level3_forward_speed = 1.0  # 未降速且在賽道內才給分，達追蹤目標後停止加分。
    speed_multiplier = 1.3  # 只放大巡航追蹤目標；柱林、彎道降速時保持原提示。
    level3_speed_cap = 4.5  # m/s，暫沿用 W1 設定。待 agent_6000.pt 正常完賽後，以實測峰值更新此處。
    level3_overspeed = -1.0  # 超出上限的速度差平方。看 Episode_Reward/level3_overspeed，並檢查是否滑倒。

    startup_training = True
    base_height = 1.5  # 看高度分是否隨起身改善。僅骨盆朝上但高度偏低時，檢查是否坐在地上。
    upright = 1.0  # 倒地恢復時停發，改用 recovery_upright_progress。
    hip_pitch_excess = 0.0

    bicycle_training = True
    recovery_training = False  # 僅供 LEVEL2 仰躺練習。LEVEL3 的 C.1 恢復流程獨立啟用。
    fallen_fraction = 1.0
    recovery_launch = 2.0
    recovery_landing = 3.0
    recovery_impact = -1.0
    pedal_b2 = False  # LEVEL3 建立場景時由 level3_pedal_b2 決定。
    level3_pedal_b2 = True

    # C.1 分組：其餘環境正常起步，跌倒後不中止。專練與自然跌倒分開看 down_seconds。
    level3_reset_on_fall = False  # True 會讓全部環境跌倒即重設，停用起身專練。
    level3_gait_fraction = 0.60  # 512 個環境中 307 個保留跑步訓練。
    level3_drill_fraction = 0.20  # 102 個隨機倒地開局，剩餘 103 個練習自然跌倒。
    level3_drill_seconds = 8.0  # 專練每回合秒數。檢查是否剛站起就超時。
    level3_drill_replay = False  # 單環境回放預設正常起跑，True 可單獨驗收倒地姿態。

    # C.1 重點二：若 pushed 很高但 height_35 很低，先檢查碰撞反彈與腳掌位置。
    recovery_settle_s = 0.30  # 等待初始碰撞後再建立進度基準。
    recovery_upright_progress = 3.0  # 直立投影創新高才給分；觀察能否從側躺翻正。
    recovery_feet_under_base = 2.0  # 接地腳靠近骨盆正下方才有進度，觀察收腿後能否支撐。
    recovery_push = 0.5  # 首次支撐上推事件。pushed 只代表觸發，需搭配高度與 stood。
    recovery_lift = 3.0  # 每公尺支撐抬升進度，只計新高度，上限 0.72 m。
    recovery_push_progress = 2.0  # 有效推蹬抬升的額外每公尺分數，觀察第二次嘗試能否突破前次高度。

    # C.1 重點三：依序比較 height_35、height_45、height_55、stood 和 resumed，找出卡住的階段。
    recovery_height_35 = 2.0  # 以下三個高度事件單位為 cm，每個門檻每回合至多一次。
    recovery_height_45 = 3.0
    recovery_height_55 = 4.0
    level3_recovery_stand = 8.0  # 首次站穩。若達 55 cm 卻站不穩，回放檢查支撐和二次跌倒。
    level3_recovery_resume = 10.0  # 站穩後沿賽道續行；比較 resumed 與 stood 的差距。
    level3_stand_seconds = 0.5  # 站穩須連續達標的秒數。
    level3_resume_m = 1.0  # 沿站起時賽道切線的淨前進距離。

    # C.1 重點四：若倒地時間長，區分靜止與無效掙扎；不要只增加時間懲罰。
    fallen_action_scale = 0.10  # 倒地動作變化有效權重 -0.0003，觀察抖動及推蹬意願。
    fallen_motion_scale = 0.20  # 作用於關節加速度、身體角速度、髖與軀幹偏移；保留關節軟限。
    fallen_time = -4.0  # 每倒地一秒扣 4 分，恢復後停扣。

    # 共用 C.1 的 PPO、速度、觀測與動作。0 保留 C.1，1 練蹲起，2 混入倒地，3 加入推擠。
    c2_stage = 0
    # d0 至 d10 都用 C.2.2 平衡優先設定。base 保留原有 CLI 設定。
    c_variant = "base"
    # 最後三案分別從 D0 best 續訓，不疊加。先比合法完賽率，再比成功回合均秒。
    pillar_horizon_s = 0.40  # D8、D10 都沿當前速度檢查整段路徑，避免高速時跳過柱體。
    d8_clearance_m = 0.40  # 預測的最小柱距低於此值才計分。觀察撞柱後跌倒次數。
    d8_free_mps = 0.50  # 只限制指向柱體的速度，放行切向繞行與慢速靠近。
    d8_excess_cap_mps = 1.50  # 超額速度封頂，單柱與多柱同樣最多扣 6.75 分／秒。
    d8_pillar_closing = -3.0  # 超額速度平方乘間距風險，取最高的一根柱子。
    d9_start_s = 5.0  # 短暫翻身、收腿借力保留 D0 計分。觀察 d9_rise_p95_s。
    d9_full_s = 10.0  # 單次起身超過 10 秒才扣滿，觀察 d9_timeout_over_10s 和再跌倒率。
    d9_long_recovery = -2.0  # 每秒額外扣分，疊加 fallen_time 後最多每秒扣 6 分。
    d10_cruise_mps = 1.45  # 僅調直行追蹤目標與前進給分上限，不改巡航提示及超速門檻。
    d10_max_yaw_rate = 0.25  # 轉向指令絕對值上限（rad/s）。留意彎前跌倒和完賽時間。
    d10_clearance_m = 1.50  # 當下及短期預測位置都遠離柱子才提速。
    # D7 從 D6 的 agent_2400.pt 續訓。只調柱旁速度追蹤，不改觀測中的速度提示。
    d7_zone_m = 0.85  # 骨盆至最近柱體外框的水平距離。看 d7_zone_mps 及全程完賽時間。
    d7_target_mps = 0.50  # 柱旁速度追蹤上限，保留更低的彎道或偏航目標。
    d7_pillar_hit = -0.50  # 疑似撞柱時扣一次，觀察 d7_hit_rate、d7_hits_per_run。
    d7_min_force_n = 10.0  # 同一部位須出現水平法向力，排除單純落腳。
    d7_release_s = 0.20  # 同柱連續無接觸達此時間才可再計，避免摩擦時逐幀扣分。
    d7_torso_radius_m = 0.22  # G1 軀幹碰撞外框中心至柱體的容許距離。
    d7_foot_radius_m = 0.14  # 腳底碰撞外框較小，避免路面或牆面接觸被誤計。
    # C.c 僅調整柱林區域的訓練回饋，保留觀測中的比賽速度提示。
    cc_brake_start_m = 2.0  # 骨盆至最近柱體外框距離，開始逐步降低獎勵目標。
    cc_brake_full_m = 0.8  # 進入短距掃描範圍時，應已減至目標速度。
    cc_target_mps = 0.55  # 沿賽道切線的目標，保留橫移空間。
    cc_clearance_m = 0.40  # 未來 0.4 秒預測間距低於此值且正在接近才扣分。
    cc_pillar_overspeed = -4.0  # 超速量平方，最高計至 2 m/s。看 cc_zone_mps。
    cc_pillar_approach = -3.0  # 越接近預測碰撞扣越多。看 cc_risk_fraction。
    # C.d 僅訓練起身前對準前方導航點。保留既有站穩判定以比較成功率。
    cd_tolerance_deg = 30.0
    cd_align_s = 0.12  # 在骨盆越過 c2_hold_height 前，低姿勢連續對準至少 6 步。
    cd_drill_yaw_deg = 180.0  # 一般倒地專練的隨機朝向範圍，排除牆邊蜷腿和蹲起。
    cd_heading_error = -2.0  # 低姿勢方向誤差，背對目標每秒最多扣 2 分。
    cd_unaligned_lift = -3.0  # 每次恢復首次越過 55 cm 前未對準，扣一次。
    cd_aligned_stand = 4.0  # 低姿勢先對準且首次站穩仍對準，整回合只加一次。
    # C.e 只在行走落腳時計分。觀察 ce_narrow_rate、ce_cross_rate 及 ce_wide_rate。
    ce_min_width_m = 0.12  # 左右踝落點沿機身側向的有號間距，負值代表交叉。
    ce_max_width_m = 0.26  # 留意是否為了避開窄步而過度外八或劈腿。
    ce_step_width = -0.5  # 同線每次扣 0.5 分。偏差平方計分，每次最多扣 1 分。
    # C.f 從實際跌倒開始計時，沿賽道切線後退才扣分，保留原地轉向與橫移。
    cf_grace_s = 0.30  # 每次跌倒後略過落地衝擊，不沿用上次起身的計時。
    cf_tolerance_mps = 0.10  # 允許小幅後移借力。觀察 cf_reverse_fraction 與 cf_backward_mps。
    cf_excess_cap_mps = 1.50  # 超出容許速度的部分封頂，避免衝擊尖峰支配回饋。
    cf_backward = -8.0  # 每超額後退 1 m 扣 8 分，每秒最多扣 12 分，另保留 fallen_time。
    # C.g.1、C.g.2 共用 cg，僅起始模型不同。沿用 C.f 的緩衝時間、容許速度與上限。
    cg_backward = -8.0  # 只在足部承重且軀幹離地時漸增。觀察 cg_rise_p95_s、cg_timeout_over_10s。
    cg_start_height = 0.45  # 骨盆離地低於此值可自由後移，到 c2_stand_height (0.60 m) 才全額。
    cg_start_up = 0.50  # 機身直立度低時也放寬，到 c2_dynamic_up (0.80) 才全額。
    # C.h 從 C.3 加訓，只改倒地開局分布，保留原起身權重，不啟用 C.f／C.g 的倒退扣分。
    ch_drill_fraction = 0.3125  # 128 個專練中取 40 個，保留牆邊蜷腿、蹲起及一般倒地。
    ch_side_share = 0.80  # 左右扭腰各 16 個，正面朝下 8 個。分別比較 stood、resumed、refell_2s。
    ch_pitch_deg = 105.0  # 骨盆繞自身 Y 軸前俯，臀部向上，胸端略低於骨盆。
    ch_height_m = 0.22  # 骨盆相對路面高度，與下列髖膝角一起依 G1 軀幹和腳底碰撞外框設定。
    ch_hip_rad = -2.05  # 深屈髖，讓雙腳靠近臀部，仍保留伸腿翻身空間。
    ch_hip_roll_rad = 1.00  # 左右髖對稱外展，避免收腿後膝部穿地。
    ch_knee_rad = 2.34  # 深屈膝，初始每側踝至同側髖關節約 16 cm。只設定開局，不鎖住雙腳。
    ch_twist_min_deg = 60.0  # torso_joint 相對骨盆扭轉，左右鏡像取樣。
    ch_twist_max_deg = 90.0
    ch_front_deg = 10.0  # 正面組取 ±10°，避免只記住固定角度。
    c2_drill_fraction = 0.30  # 512 中 307 跑步、154 專練、51 自然跌倒。先看兩組 stood、resumed。
    c2_squat_fraction = 0.20  # C.2.1 深蹲佔全部環境的比例，其餘專練為前後傾半蹲。
    # C.2.2／3 固定分組。512 個環境中 307 跑步、77 自然跌倒、51 蹲起、77 倒地。
    c2_stability_drill_fraction = 0.25
    c2_floor_share = 0.60  # 專練中 60% 為五種倒地開局，剩餘沿用深蹲與半蹲的 2:1 比例。
    c2_stand_height = 0.60  # m，靜態與動態起身都須維持 level3_stand_seconds。
    c2_dynamic_up = 0.80  # 動態允許跑步前傾，靜態仍須 0.85。
    c2_dynamic_progress_m = 0.30  # 同一觀察窗內沿賽道切線的淨前進量。
    c2_max_air_s = 0.12  # 最長連續騰空。太久、軀幹碰地或姿態過低都會中斷判定。
    c2_min_load_fraction = 0.20  # 0.5 秒內至少 5 步承重，最後一步也須有足部支撐。
    # C.2.2 起只在兩種根部速度同時極端時提前終止，避免把失控狀態送入下一步。
    # 依第 2409 步前的 21.25 m/s、108.45 rad/s 設定。這些門檻不裁切動作或速度。
    c2_abort_root_mps = 15.0
    c2_abort_root_rad_s = 80.0
    # 同一環境在一個專練週期內再次失穩就停止。不同環境同一步失穩達 1% 也停止。
    level3_abort_invalid_fraction = 0.01  # 向上取整且至少 2 個，512 個環境時第 6 個觸發。
    c2_stability_weights = {
        "recovery_balance": 4.0, "recovery_stable_hold": 5.0, "recovery_angular_damping": -0.25,
    }
    # C.2.2 平衡優先續訓。關閉時保留原版，兩版都不更改策略收到的速度指令。
    c2_balance_first = False
    c2_pause_s = 0.50  # 每次起身後先練承重。此期間不累計續跑距離。
    c2_balance_ramp_s = 1.0  # 暫停結束後線性恢復步態分。觀察 resumed 是否退化。
    c2_balance_weights = {
        "recovery_balance": 6.0, "recovery_angular_damping": -0.35,
        "recovery_stable_05s": 3.0, "recovery_stable_1s": 5.0, "recovery_stable_2s": 7.0,
        "recovery_refall_2s": -8.0, "level3_recovery_resume": 6.0,
    }
    recovery_rush = -2.0  # 起身高位及暫停期水平速度超出 c2_balance_speed 才扣分，每秒最多扣 2。
    c2_curl_share = 0.25  # 倒地組 77 個中抽出 19 個在泥地兩側仰躺蜷腿。比較 curl_stood、curl_down_seconds。
    c2_curl_station = 0.89  # 取最接近全長 89% 的檢查點，位於 L3 的泥地段。
    c2_curl_wall_gap_m = 0.40  # 骨盆中心至賽道邊緣的橫向距離，保留落地空間。
    c2_curl_height_m = 0.10  # 相對路面，G1 碰撞外框最低處約離地 3.4 cm，減少落地反彈。
    c2_curl_hip = -1.65  # rad，髖屈曲、膝彎曲。起身時不限制伸腿方式。
    c2_curl_knee = 2.15
    # 首次站起才啟動觀察，時間從站穩的下一步算起。比較 stable_2s 與 refell_2s。
    recovery_stable_05s = 2.0
    recovery_stable_1s = 3.0
    recovery_stable_2s = 5.0
    recovery_refall_2s = -5.0  # 兩秒內再跌倒只扣一次，二次起身不能重領事件分。
    c2_deep_knee = 1.88  # 以下為弧度。由腳底水平反推髖屈角與骨盆高度。
    c2_half_knee = 1.55
    c2_ankle_pitch = -0.58
    c2_deep_pitch = 0.40
    c2_forward_pitch = 0.60
    c2_backward_pitch = -0.12
    c2_sole_gap_m = 0.002  # 起始腳底離路面 2 mm，避免初始穿透。
    c2_support_n = 10.0  # 看世界 Z 向足力，排除撞柱產生的水平力。
    c2_support_s = 0.06  # 向上推蹬前須連續支撐，且軀幹已卸載。
    c2_balance_height = 0.45
    c2_hold_height = 0.55
    c2_balance_radius_m = 0.12  # 全身質心投影偏離接地腳中心連線的容許尺度。
    c2_balance_speed = 0.8  # m/s，抑制橫向飛出與向前衝過支撐區。
    c2_balance_budget_s = 1.0  # 只付有限的平衡分，避免半蹲不動刷分。
    c2_damping_cap = 3.0  # rad/s，角速度平方懲罰封頂，避免落地尖峰支配更新。
    c2_ramp_s = 0.50  # 站穩後逐步恢復速度、踩踏與動作成本。
    c2_push_interval_s = 8.0  # C.2.3 僅對自然跌倒組施加水平速度擾動。
    c2_push_min_mps = 0.3
    c2_push_max_mps = 0.9
    c2_weights = {
        # 降低瞬間抬高的收益。比較 height_55、hold_100ms、hold_250ms 和 stood。
        "recovery_lift": 2.0, "recovery_push_progress": 1.0,
        "recovery_feet_under_base": 3.0, "recovery_upright_progress": 4.0,
        "recovery_height_35": 1.0, "recovery_height_45": 1.5, "recovery_height_55": 2.0,
        "level3_recovery_stand": 12.0, "level3_recovery_resume": 12.0,
    }
    recovery_balance = 3.0  # 每秒上限，僅在足部承重、軀幹離地時啟用。
    recovery_stable_hold = 4.0  # 每秒，僅支付連續穩定時間的新紀錄，最多 0.5 秒。
    recovery_angular_damping = -0.15  # 僅在低姿態支撐階段抑制翻滾與俯仰，保留倒地擺腿能力。

    # W1 步態對照：看 Metrics/pedal_pairs_per_s、左右圈速與回放，避免起身改善卻喪失踩踏。
    pedal_quarter = 0.2
    pedal_half = 0.3
    pedal_three_quarters = 0.5
    pedal_pair = 0.5
    pedal_rate_gap = -0.25
    pedal_push_switch = 0.1
    pedal_x_m = 0.18
    pedal_z_m = 0.075
    pedal_center_z_m = -0.58
    pedal_hz = 1.0
    pedal_motion = 3.0
    pedal_alternate = 1.0
    pedal_reverse = -0.5
    pedal_turn = 1.5
    pedal_push = 0.6
    recovery_stand = 6.0  # LEVEL1/2 舊項目。C.1 請調整 level3_recovery_stand。
    recovery_resume = 8.0  # C.1 請調整 level3_recovery_resume。

    round_hip_motion = 0.0
    round_hip_phase = 0.0
    round_hip_clockwise = False
    round_hip_reverse = -0.5
    stance_wrong_way = -0.5

    # term parameters
    round_hip_pitch_radius = 0.24  # [rad]
    round_hip_roll_radius = 0.10  # [rad]
    round_hip_left_frequency = 1.0  # [Hz]
    round_hip_right_frequency = 1.0  # [Hz]
    pillar_clearance_m = 0.55  # [m], root-to-pillar margin
    tracking_std = 0.5  # velocity error at which the tracking rewards drop to exp(-1)
    feet_air_time_max = 0.4  # [s], single-stance time rewarded per step
    feet_contact_force_threshold = 1.0  # [N], a foot pushing harder than this counts as touching the ground
    # ==================== TODO: END ====================


def startup_failed(height, up):
    """Detect a low pelvis or a tilt beyond 60 degrees."""
    return (height < 0.45) | (up < 0.5)


FINAL_VARIANTS = ("d8", "d9", "d10")
D_VARIANTS = {"d0": "base", "d1": "cc", "d2": "cd", "d3": "ce", "d4": "cf", "d5": "cg", "d6": "ch",
              "d7": "d7", **{name: name for name in FINAL_VARIANTS}}
PRONE_VARIANTS = ("ch", "d7")


def configure_c2(cfg):
    """Resolve the selected curriculum after CLI overrides, before world creation."""
    selected = cfg.c_variant.lower()
    if selected not in D_VARIANTS and selected not in D_VARIANTS.values():
        raise ValueError("Select d0 through d10, base, or a legacy cc through ch variant")
    cfg.c_variant = D_VARIANTS.get(selected, selected)
    if selected != "base":
        if cfg.c2_stage not in (0, 2):
            raise ValueError("D variants require the C.2.2 baseline without pushes")
        cfg.c2_stage = 2
        cfg.c2_balance_first = True
    if selected in ("d8", "d10") and not cfg.pillar_horizon_s > 0:
        raise ValueError("Pillar prediction horizon must be positive")
    if selected == "d8" and not (cfg.d8_clearance_m > 0 and cfg.d8_free_mps >= 0
                                 and cfg.d8_excess_cap_mps > 0 and cfg.d8_pillar_closing <= 0):
        raise ValueError("Invalid D8 closing speed or clearance")
    if selected == "d9" and not (0 <= cfg.d9_start_s < cfg.d9_full_s and cfg.d9_long_recovery <= 0):
        raise ValueError("Invalid D9 recovery duration or penalty")
    if selected == "d10" and not (0 < cfg.d10_cruise_mps <= cfg.level3_speed_cap
                                  and 0 <= cfg.d10_max_yaw_rate < 1 and cfg.d10_clearance_m > 0):
        raise ValueError("Invalid D10 cruise speed, turn threshold or clearance")
    if cfg.c_variant == "d7" and not (
        0 < cfg.d7_target_mps <= cfg.level3_speed_cap and cfg.d7_min_force_n > 0 and cfg.d7_release_s > 0
        and 0 < cfg.d7_foot_radius_m < cfg.d7_torso_radius_m < cfg.d7_zone_m and cfg.d7_pillar_hit <= 0
    ):
        raise ValueError("Invalid D7 pillar contact or speed settings")
    if cfg.c_variant == "cc" and not (0 < cfg.cc_clearance_m <= cfg.cc_brake_full_m < cfg.cc_brake_start_m
                                      and 0 < cfg.cc_target_mps <= cfg.level3_speed_cap):
        raise ValueError("Invalid C.c braking distances or target speed")
    if cfg.c_variant == "cd" and not (0 < cfg.cd_tolerance_deg < 180 and 0 < cfg.cd_align_s < cfg.level3_drill_seconds
                                      and 0 <= cfg.cd_drill_yaw_deg <= 180 and cfg.c2_hold_height < cfg.c2_stand_height):
        raise ValueError("Invalid C.d alignment window, yaw or height")
    if cfg.c_variant == "ce" and not 0 < cfg.ce_min_width_m < cfg.ce_max_width_m:
        raise ValueError("Invalid C.e step width range")
    if cfg.c_variant in ("cf", "cg") and not (0 <= cfg.cf_grace_s < cfg.level3_drill_seconds
                                              and cfg.cf_tolerance_mps >= 0 and cfg.cf_excess_cap_mps > 0):
        raise ValueError("Invalid C.f/C.g backward motion settings")
    if cfg.c_variant == "cg" and not (0 <= cfg.cg_start_height < cfg.c2_stand_height
                                      and 0 <= cfg.cg_start_up < cfg.c2_dynamic_up):
        raise ValueError("Invalid C.g height or upright range")
    if cfg.c_variant in PRONE_VARIANTS and not (
        0 < cfg.ch_drill_fraction <= cfg.c2_floor_share * (1 - cfg.c2_curl_share)
        and 0.5 < cfg.ch_side_share < 1 and 0 <= cfg.ch_front_deg < cfg.ch_twist_min_deg < cfg.ch_twist_max_deg < 150
        and 90 < cfg.ch_pitch_deg < 135 and 0 < cfg.ch_height_m < 0.45
        and -2.34 <= cfg.ch_hip_rad <= 0 and 0 <= cfg.ch_hip_roll_rad <= 2.52 and 0 <= cfg.ch_knee_rad <= 2.54
    ):
        raise ValueError("Invalid C.h prone drill fractions, height or joint angles")
    if cfg.c2_balance_first and cfg.c2_stage != 2:
        raise ValueError("c2_balance_first requires c2_stage=2")
    if cfg.c2_stage == 0:
        return
    if cfg.c2_stage not in (1, 2, 3) or cfg.level3_reset_on_fall or not cfg.bicycle_training:
        raise ValueError("C.2 needs stage 1, 2 or 3, recovery enabled and bicycle_training")
    if not (0 < cfg.c2_squat_fraction <= cfg.c2_drill_fraction <= 1 - cfg.level3_gait_fraction
            and 0 <= cfg.c2_floor_share <= 1 and 0 <= cfg.c2_push_min_mps <= cfg.c2_push_max_mps):
        raise ValueError("Invalid C.2 training fractions or push range")
    if min(cfg.c2_ramp_s, cfg.c2_support_s, cfg.c2_balance_radius_m, cfg.c2_balance_speed, cfg.c2_damping_cap,
           cfg.c2_push_interval_s, cfg.level3_stand_seconds) <= 0:
        raise ValueError("C.2 durations and balance scales must be positive")
    cfg.level3_drill_fraction = cfg.c2_drill_fraction
    for name, weight in cfg.c2_weights.items():
        setattr(cfg, name, weight)
    if cfg.c2_stage >= 2:
        if not (cfg.c2_abort_root_mps > 0 and cfg.c2_abort_root_rad_s > 0
                and 0 < cfg.c2_stability_drill_fraction <= 1 - cfg.level3_gait_fraction
                and 0 < cfg.c2_min_load_fraction <= 1 and 0 <= cfg.c2_max_air_s < cfg.level3_stand_seconds
                and 0.5 <= cfg.c2_dynamic_up <= 1 and cfg.c2_dynamic_progress_m > 0 and cfg.c2_stand_height >= 0.45):
            raise ValueError("Invalid C.2 stability curriculum or dynamic stand criteria")
        cfg.level3_drill_fraction = cfg.c2_stability_drill_fraction
        for name, weight in cfg.c2_stability_weights.items():
            setattr(cfg, name, weight)
        if cfg.c2_balance_first:
            if not (0 < cfg.c2_curl_share <= 1 and 0.82 <= cfg.c2_curl_station <= 0.92
                    and min(cfg.c2_curl_height_m, cfg.c2_curl_wall_gap_m, cfg.c2_pause_s,
                            cfg.c2_balance_ramp_s) > 0):
                raise ValueError("Invalid C.2 balance timing or curled start")
            cfg.c2_ramp_s = cfg.c2_balance_ramp_s
            for name, weight in cfg.c2_balance_weights.items():
                setattr(cfg, name, weight)


def level3_reset_mask(count, device, cfg):
    """Fixed cohorts prevent short gait episodes from displacing recovery practice."""
    if not 0 <= cfg.level3_gait_fraction <= 1 or not 0 <= cfg.fallen_motion_scale <= 1:
        raise ValueError("LEVEL3 gait fraction and fallen motion scale must be in [0, 1]")
    gait_count = round(count * cfg.level3_gait_fraction) if count > 1 else 0
    return torch.arange(count, device=device) < (count if cfg.level3_reset_on_fall else gait_count)


def level3_drill_mask(count, device, cfg):
    """Keep dedicated short recovery episodes separate from normal starts."""
    if not 0 <= cfg.level3_drill_fraction <= 1 - cfg.level3_gait_fraction:
        raise ValueError("LEVEL3 gait and drill fractions must sum to at most one")
    if not (0 <= cfg.recovery_settle_s < cfg.level3_drill_seconds and cfg.level3_speed_cap > 0):
        raise ValueError("Invalid LEVEL3 recovery duration or speed cap")
    drills = round(count * cfg.level3_drill_fraction) if count > 1 else int(cfg.level3_drill_replay)
    return (torch.arange(count, device=device) >= count - drills) & (not cfg.level3_reset_on_fall)


def level3_fall_masks(height, up, reset_on_fall):
    """A.1 terminates on a fall. A.2 charges only the steps spent down."""
    fallen = startup_failed(height, up)
    return fallen, fallen & reset_on_fall


def startup_scores(height, up, pitch_left, pitch_right):
    """Use pitch deviations from rest. Allow ordinary strides within 0.65 rad."""
    height_score = 1.0 / (1.0 + ((height - 0.74) / 0.12) ** 2)
    upright_score = ((up - 0.5) * 2.0).clamp(0.0, 1.0)
    left = (abs(pitch_left) - 0.65).clamp_min(0.0)
    right = (abs(pitch_right) - 0.65).clamp_min(0.0)
    return height_score, upright_score, (left**2 + right**2) * 0.5


def clockwise_score(radius, signed_speed, speed_error):
    """Partial credit near the target ellipse, with no credit at rest or in reverse."""
    radius_fit = 1.0 / (1.0 + 2.0 * (radius - 1.0) ** 2)
    return radius_fit * signed_speed.clamp(0.0, 1.0) / (1.0 + speed_error)


def advance_turn(winding, delta, valid):
    """Signed radians. Reverse travel cancels progress, invalid arcs break the lap."""
    progress = (winding + delta).clamp_min(0.0) * valid
    complete = progress >= 2.0 * torch.pi
    return progress - complete.float() * (2.0 * torch.pi), complete


def heading_forward(velocity, yaw):
    """Project planar world velocity onto the robot's horizontal forward axis."""
    return velocity[..., 0] * yaw.cos() + velocity[..., 1] * yaw.sin()


def pedal_scores(env, cfg, metrics):
    """Evaluate ankle paths in the pelvis frame. The environment owns all temporal state."""
    state = env._pedals
    speed = state.delta / (2.0 * torch.pi * env.step_dt)
    fit = 1.0 / (1.0 + 2.0 * (state.radius - 1.0).square())
    ratio = speed / cfg.pedal_hz
    motion = fit * ratio.clamp(0.0, 1.0) / (1.0 + (ratio - 1.0).square())
    opposite = -(state.unit[:, 0] * state.unit[:, 1]).sum(-1)
    alternating = opposite.clamp_min(0.0) * ratio.clamp(0.0, 1.0).mean(1)
    data = env._robot.data
    forward = data.root_lin_vel_w.torch[:, 0]
    if env.track.level in MIXED_LEVELS:
        forward = heading_forward(data.root_lin_vel_w.torch, data.heading_w.torch)
    gate = (forward / env.race.speed[0].clamp_min(0.1)).clamp(0.0, 1.0)
    gate = gate * (-data.projected_gravity_b.torch[:, 2]).clamp(0.0, 1.0) * ~env._failed
    if env.track.level in MIXED_LEVELS:
        gate = gate * ~env._fallen
        if cfg.c2_stage:
            gate = gate * state.gait_scale
    if cfg.recovery_training:
        # Leave both legs free to push together. Resume the gait objective when upright.
        gate = gate * ~state.down
    turn_credit = state.turn.float()
    bonuses = {}
    if cfg.recovery_training:
        bonuses = {
            "recovery_launch": state.launch_event.float() / env.step_dt,
            "recovery_landing": state.land_event.float() / env.step_dt,
            "recovery_impact": state.impact,
        }
    if cfg.pedal_b2:
        # Require both legs for phase credit and discount implausibly fast small loops.
        alternating = opposite.clamp_min(0.0) * motion.amin(1)
        event_gate = gate / env.step_dt
        quality = fit / (1.0 + (ratio - 1.0).square())
        turn_credit = turn_credit * quality
        gap = (state.rate[:, 0] - state.rate[:, 1]).abs() / cfg.pedal_hz
        bonuses = {
            "pedal_quarter": ((state.milestone == 1) * quality).mean(1) * event_gate,
            "pedal_half": ((state.milestone == 2) * quality).mean(1) * event_gate,
            "pedal_three_quarters": ((state.milestone == 3) * quality).mean(1) * event_gate,
            "pedal_pair": state.paired.float() * quality.mean(1) * event_gate,
            "pedal_rate_gap": gap.clamp_max(1.0),
            "pedal_push_switch": state.push_switch.float() * event_gate,
        }
        if metrics is not None:
            metrics["pedal_pairs_per_s"] = state.paired.float() / env.step_dt
            metrics["pedal_rate_gap_hz"] = gap * cfg.pedal_hz
            metrics["pedal_switches_per_s"] = state.push_switch.float() / env.step_dt
    if env.track.level in MIXED_LEVELS:
        bonuses["recovery_push"] = state.push_event.float() / env.step_dt
        bonuses["recovery_upright_progress"] = state.up_gain / env.step_dt
        bonuses["recovery_feet_under_base"] = state.foot_gain / env.step_dt
        bonuses["recovery_push_progress"] = state.push_gain / env.step_dt
        for i, cm in enumerate((35, 45, 55)):
            bonuses[f"recovery_height_{cm}"] = state.crossed[:, i].float() / env.step_dt
        bonuses["level3_recovery_stand"] = state.stand_event.float() / env.step_dt
        bonuses["level3_recovery_resume"] = state.resume_event.float() / env.step_dt
        if cfg.c2_stage:
            bonuses["recovery_balance"] = state.balance
            bonuses["recovery_stable_hold"] = state.hold_gain
            bonuses["recovery_angular_damping"] = state.damping
            if cfg.c2_balance_first:
                bonuses["recovery_rush"] = state.rush
            if cfg.c_variant == "cd":
                heading = state.heading
                bonuses["cd_heading_error"] = heading.error
                bonuses["cd_unaligned_lift"] = heading.unaligned_lift.float() / env.step_dt
                bonuses["cd_aligned_stand"] = heading.aligned_stand.float() / env.step_dt
                if metrics is not None:
                    metrics["cd_lift"] = heading.lift.float()
                    metrics["cd_prepared"] = (heading.lift & ~heading.unaligned_lift).float()
                    metrics["cd_stand"] = state.stand_event.float()
                    metrics["cd_error"] = heading.stand_error_deg
            if cfg.c2_stage >= 2:
                for i, key in enumerate(("recovery_stable_05s", "recovery_stable_1s", "recovery_stable_2s")):
                    bonuses[key] = state.stability_events[:, i].float() / env.step_dt
                bonuses["recovery_refall_2s"] = state.refall_event.float() / env.step_dt
        if cfg.pedal_b2:
            bonuses["pedal_rate_gap"] *= state.gait_scale if cfg.c2_stage else ~state.down
    else:
        bonuses["recovery_stand"] = state.stand_event.float() / env.step_dt
        bonuses["recovery_resume"] = state.resume_event.float() / env.step_dt
    if metrics is not None:
        metrics["pedal_left_hz"] = speed[:, 0]
        metrics["pedal_right_hz"] = speed[:, 1]
        metrics["pedal_opposition"] = opposite
        metrics["pedal_left_turns_per_s"] = state.turn[:, 0].float() / env.step_dt
        metrics["pedal_right_turns_per_s"] = state.turn[:, 1].float() / env.step_dt
    return {
        **bonuses,
        "pedal_motion": motion.mean(1) * gate,
        "pedal_alternate": alternating * gate,
        "pedal_reverse": (-ratio).clamp(0.0, 1.0).mean(1) * (
            state.gait_scale if env.track.level in MIXED_LEVELS and cfg.c2_stage else ~state.down
        ),
        "pedal_turn": turn_credit.mean(1) * gate / env.step_dt,
        "pedal_push": state.push * gate,
        "recovery_lift": state.lift,
    }


def pillar_braking(env, cfg, target_xy, cruise):
    """Grade the approach using the closest current footprint and each pillar's projected clearance."""
    distances = env.race.pillar_distances(env._position(), env._robot.data.root_lin_vel_w.torch[:, :2])
    current = distances[:, 0]
    nearest = current.amin(dim=1)
    scale = ((cfg.cc_brake_start_m - nearest) / (cfg.cc_brake_start_m - cfg.cc_brake_full_m)).clamp(0, 1)
    limit = cruise * cfg.speed_multiplier
    limit = limit + scale * (cfg.cc_target_mps - limit)
    # Only the cloned reward target changes. Never raise an existing bend or heading slowdown.
    target_xy[:, 0] = torch.minimum(target_xy[:, 0], limit)
    projected = distances[:, 1:].amin(dim=1)
    risk = (1 - projected / cfg.cc_clearance_m).clamp(0, 1) * (projected < current)
    return scale, limit, risk.amax(dim=1)


def path_clearance(bounds, xy, velocity, horizon):
    """Minimum 2D distance from a constant-velocity segment to each pillar box."""
    lower, upper = bounds
    position, v = xy[:, None, :], velocity[:, None, :]
    # Time interval spent inside each axis projection. Stationary axes add a
    # constant distance, so they impose no constraint on the minimizing time.
    moving = v.abs() > 1e-7
    divisor = torch.where(moving, v, 1.0)
    a, b = (lower - position) / divisor, (upper - position) / divisor
    entry = torch.where(moving, torch.minimum(a, b), 0.0)
    leave = torch.where(moving, torch.maximum(a, b), horizon)
    # Overlap means the latest entry is optimal. Otherwise the closest point
    # lies between the two intervals, at the projection of the intervening corner.
    start = entry.amax(-1)
    end = leave.amin(-1)
    corner_time = torch.where(entry == start[..., None], entry, leave)
    weights = v.square()
    projection = (corner_time * weights).sum(-1) / weights.sum(-1).clamp_min(1e-14)
    t = torch.where(start <= end, start, projection).clamp(0, horizon)
    closest = position + v * t[..., None]
    return (closest - closest.clamp(min=lower, max=upper)).norm(dim=-1)


def pillar_closing_cost(race, cfg, xy, velocity):
    """Project speed toward each footprint separately, so a safe pass is free."""
    lower, upper = race.pillar_bounds
    position = xy[:, None, :]
    toward = position.clamp(min=lower, max=upper) - position
    normal = torch.nn.functional.normalize(toward, dim=-1, eps=1e-6)
    closing = (velocity[:, None, :] * normal).sum(-1)
    excess = (closing - cfg.d8_free_mps).clamp(0, cfg.d8_excess_cap_mps)
    clearance = path_clearance(race.pillar_bounds, xy, velocity, cfg.pillar_horizon_s)
    risk = (1 - clearance / cfg.d8_clearance_m).clamp(0, 1)
    return (excess.square() * risk).amax(dim=1)


def compute_rewards(
    env: HumanoidGaitRlEnv, cfg: RewardsCfg, metrics: dict[str, torch.Tensor] | None = None
) -> dict[str, torch.Tensor]:
    """Raw value of every reward term.

    Returns ``{term name: tensor of shape (num_envs,)}``; every name needs a weight in :class:`RewardsCfg`.
    Only read from ``env``: writing to it changes the task itself.
    """
    # ==================== TODO: EDIT BELOW (reward terms) ====================
    data = env._robot.data
    contact = env._contact_sensor.data
    commands = env._commands
    joint_pos = data.joint_pos.torch
    default_joint_pos = data.default_joint_pos.torch
    moving = torch.linalg.norm(commands[:, :2], dim=1) > 0.1

    # velocity tracking: linear in the gravity-aligned (yaw) frame, yaw rate in world frame
    vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
    level3 = env.track.level in MIXED_LEVELS
    braking = level3 and cfg.c_variant == "cc" and env.race.pillar_bounds is not None
    variant_terms = {}
    target_xy = commands[:, :2]
    if level3:
        # Preserve the original short-lookahead slowdown in pillars, bends and sharp turns.
        xy, velocity_xy = env._position(), data.root_lin_vel_w.torch[:, :2]
        speed, inside = env.race.lane_speed(xy, velocity_xy)
        valid = inside & ~env._fallen & ~env._finished
        cruise = env.cfg.forward_speed or env.race.speed[0]
        accelerate = (commands[:, 0] >= cruise - 1e-5) & (commands[:, 0] > 0.1)
        target_xy = target_xy.clone()
        target_xy[:, 0] *= torch.where(accelerate, cfg.speed_multiplier, 1.0)
        if braking:
            brake, local_limit, risk = pillar_braking(env, cfg, target_xy, cruise)
        elif cfg.c_variant == "d7":
            pillars = env._pedals.pillars
            target_xy[:, 0] = torch.where(pillars.zone, target_xy[:, 0].clamp_max(cfg.d7_target_mps), target_xy[:, 0])
        elif cfg.c_variant == "d10":
            straight = accelerate & valid & ~env._drill & ~env._failed & (env._pedals.gait_scale >= 1 - 1e-6)
            straight &= commands[:, 2].abs() <= cfg.d10_max_yaw_rate
            if env.race.pillar_bounds is not None:
                clearance = path_clearance(env.race.pillar_bounds, xy, velocity_xy, cfg.pillar_horizon_s)
                straight &= clearance.amin(1) >= cfg.d10_clearance_m
            target_xy[:, 0] = torch.where(straight, cfg.d10_cruise_mps, target_xy[:, 0])
    lin_vel_error = torch.sum(torch.square(target_xy - vel_yaw[:, :2]), dim=1)
    yaw_rate_error = torch.square(commands[:, 2] - data.root_ang_vel_w.torch[:, 2])

    # base stability
    ang_vel_xy = torch.sum(torch.square(data.root_ang_vel_b.torch[:, :2]), dim=1)
    flat_orientation = torch.sum(torch.square(data.projected_gravity_b.torch[:, :2]), dim=1)

    # joint effort / smoothness
    joint_torques = torch.sum(
        torch.square(env._robot.actuators.applied_effort.torch[:, env._leg_torque_joint_ids]), dim=1
    )
    joint_accel = torch.sum(torch.square(data.joint_acc.torch[:, env._leg_acc_joint_ids]), dim=1)
    action_rate = torch.sum(torch.square(env._actions - env._previous_actions), dim=1)

    # ankle soft limits
    ankle_pos = joint_pos[:, env._ankle_joint_ids]
    ankle_limits = data.soft_joint_pos_limits.torch[:, env._ankle_joint_ids]
    joint_pos_limits = torch.sum(
        -(ankle_pos - ankle_limits[..., 0]).clip(max=0.0) + (ankle_pos - ankle_limits[..., 1]).clip(min=0.0), dim=1
    )

    # deviation from the default pose of joints not essential for walking
    def joint_deviation(joint_ids):
        return torch.sum(torch.abs(joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]), dim=1)

    # feet: reward single-stance steps
    air_time = contact.current_air_time.torch[:, env._feet_sensor_ids]
    contact_time = contact.current_contact_time.torch[:, env._feet_sensor_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    feet_air_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    feet_air_time = torch.clamp(feet_air_time, max=cfg.feet_air_time_max) * moving

    # feet sliding while pressed on the ground
    feet_forces = contact.net_normal_forces_w_history.torch[:, :, env._feet_sensor_ids]
    feet_contact = feet_forces.norm(dim=-1).max(dim=1)[0] > cfg.feet_contact_force_threshold
    feet_vel = data.body_lin_vel_w.torch[:, env._feet_body_ids, :2]
    feet_slide = torch.sum(feet_vel.norm(dim=-1) * feet_contact, dim=1)

    startup = cfg.startup_training
    fallen_time = torch.zeros_like(lin_vel_error)
    if level3:
        # Only continuing worlds pay the time penalty. A.1 keeps its terminal cost.
        recovering = env._fallen & ~env._failed
        if cfg.c2_stage:
            recovering = env._pedals.recovering
        fallen_time = recovering.float()
        gait = env._pedals.gait_scale if cfg.c2_stage else (~recovering).float()
        motion_scale = cfg.fallen_motion_scale + (1 - cfg.fallen_motion_scale) * gait
        action_rate = action_rate * (cfg.fallen_action_scale + (1 - cfg.fallen_action_scale) * gait)
        if cfg.c2_stage:
            feet_air_time = feet_air_time * gait
        joint_accel = joint_accel * motion_scale
        ang_vel_xy = ang_vel_xy * motion_scale
    if level3 and metrics is not None:
        metrics["fallen_fraction"] = env._fallen.float()
        if cfg.c2_stage:
            metrics["recovering_fraction"] = recovering.float()
    base_height = upright_score = pitch_excess = torch.zeros_like(lin_vel_error)
    tracking_gate = 1.0
    if startup:
        pitch_ids = env._round_hip_joint_ids[::2]
        pitch = joint_pos[:, pitch_ids] - default_joint_pos[:, pitch_ids]
        base_height, upright_score, pitch_excess = startup_scores(
            env._pelvis_clearance if level3 else data.root_pos_w.torch[:, 2] - env._terrain.env_origins[:, 2],
            -data.projected_gravity_b.torch[:, 2],
            pitch[:, 0],
            pitch[:, 1],
        )
        tracking_gate = base_height * upright_score * ~env._failed
        if level3:
            tracking_gate = tracking_gate * ~env._fallen
            upright_score = upright_score * ~recovering
            if cfg.c2_stage:
                tracking_gate = tracking_gate * gait

    arm_deviation = joint_deviation(env._arm_joint_ids)
    hip_deviation = joint_deviation(env._hip_joint_ids)
    torso_deviation = joint_deviation(env._torso_joint_ids)
    if level3:
        arm_deviation = arm_deviation * ~recovering
        hip_deviation = hip_deviation * motion_scale
        torso_deviation = torso_deviation * motion_scale
    if cfg.recovery_training:
        down = env._pedals.down
        pitch_excess = pitch_excess * ~down
        arm_deviation = arm_deviation * ~down
        ang_vel_xy = torch.where(down, 0.2 * ang_vel_xy, ang_vel_xy)
        tracking_gate = tracking_gate * ~down
    pedal_terms = pedal_scores(env, cfg, metrics) if cfg.bicycle_training else {}

    round_hip_motion = torch.zeros_like(lin_vel_error)
    round_hip_phase = torch.zeros_like(lin_vel_error)
    round_hip_reverse = torch.zeros_like(lin_vel_error)
    stance_wrong_way = torch.zeros_like(lin_vel_error)
    straight_hips = cfg.round_hip_clockwise and env.track.level.name == "LEVEL1"
    clockwise = straight_hips or (cfg.round_hip_clockwise and env.track.level.name == "LEVEL2")
    if (
        not cfg.bicycle_training
        and (not startup or straight_hips)
        and (cfg.round_hip_motion or cfg.round_hip_phase or clockwise)
        and env.track.level.name in ("LEVEL1", "LEVEL2")
    ):
        hip_ids = env._round_hip_joint_ids
        # Mirror the right roll axis so positive roll has the same meaning on either leg.
        scale = joint_pos.new_tensor(
            [
                [cfg.round_hip_pitch_radius, cfg.round_hip_roll_radius],
                [cfg.round_hip_pitch_radius, -cfg.round_hip_roll_radius],
            ]
        )
        angular_rate = 2.0 * torch.pi * joint_pos.new_tensor(
            [cfg.round_hip_left_frequency, cfg.round_hip_right_frequency]
        )
        offset = (joint_pos[:, hip_ids] - default_joint_pos[:, hip_ids]).reshape(-1, 2, 2) / scale
        velocity = data.joint_vel.torch[:, hip_ids].reshape(-1, 2, 2) / scale
        radius = offset.norm(dim=-1)
        direction = offset / radius.clamp_min(0.25).unsqueeze(-1)
        tangent = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        if clockwise:
            # Horizontal pitch, vertical outward roll. Penalize each leg before averaging.
            tangent = -tangent
            signed_speed = (velocity * tangent).sum(dim=-1) / angular_rate
            enabled = moving & ~env._failed
            round_hip_reverse = (-signed_speed).clamp(0.0, 1.0).mean(dim=1) * enabled

            # A stance foot should travel backward relative to the pelvis along the command.
            heading = yaw_quat(data.root_quat_w.torch)[:, None, :].expand(-1, feet_vel.shape[1], -1)
            relative = data.body_lin_vel_w.torch[:, env._feet_body_ids, :3] - data.root_lin_vel_w.torch[:, None, :3]
            relative_xy = quat_apply_inverse(heading.contiguous(), relative)[..., :2]
            command_xy = torch.nn.functional.normalize(commands[:, :2], dim=1)
            forward = (relative_xy * command_xy[:, None, :]).sum(dim=-1)
            stance_wrong_way = (forward.clamp(0.0, 1.0) * feet_contact).sum(dim=1) * enabled
        speed_error = (velocity / angular_rate[:, None] - tangent).square().sum(dim=-1)
        radius_score = torch.exp(-4.0 * (radius - 1.0).square())
        upright = (-data.projected_gravity_b.torch[:, 2] - 0.5).clamp(0.0, 0.5) * 2.0
        active = upright * moving * ~env._failed
        motion_score = radius_score * torch.exp(-speed_error)
        if straight_hips:
            motion_score = clockwise_score(radius, signed_speed, speed_error)
            # Suppress in-place cycling. Use world forward speed, independent of yaw.
            active = active * (data.root_lin_vel_w.torch[:, 0] / env.race.speed[0].clamp_min(0.1)).clamp(0.0, 1.0)
            if metrics is not None:
                # Signed angular speed in turns/s, attenuated near the ellipse centre.
                hz = signed_speed * angular_rate / (2.0 * torch.pi * radius.clamp_min(0.25))
                metrics["hip_left_hz"] = hz[:, 0]
                metrics["hip_right_hz"] = hz[:, 1]
        elif clockwise:
            motion_score = motion_score * (signed_speed > 0.0)
        round_hip_motion = motion_score.mean(dim=1) * active
        phase_dot = (direction[:, 0] * direction[:, 1]).sum(dim=-1).clamp(-1.0, 1.0)
        round_hip_phase = (-phase_dot).clamp_min(0.0) * radius_score.prod(dim=1) * active
        if clockwise:
            round_hip_phase = round_hip_phase * (signed_speed > 0.0).all(dim=1)

    # Level 1 runs along world +X. Cap the speed incentive above the target.
    sprint_progress = torch.zeros_like(lin_vel_error)
    sprint_finish = torch.zeros_like(lin_vel_error)
    sprint_lateral = torch.zeros_like(lin_vel_error)
    sprint_heading = torch.zeros_like(lin_vel_error)
    if env.track.level.name == "LEVEL1":
        # Normalize against cruise speed, so yawing away cannot inflate progress.
        target_speed = env.race.speed[0].clamp_min(0.1)
        lateral = env._position()[:, 1]
        sprint_lateral = (lateral / 0.5).square() + data.root_lin_vel_w.torch[:, 1].square()
        sprint_heading = 1.0 - data.heading_w.torch.cos()
        forward_ratio = data.root_lin_vel_w.torch[:, 0] / target_speed
        sprint_progress = forward_ratio.clamp(-1.0, 1.0) * ~env._failed
        # Rewards are integrated over step_dt in the environment. Pay once at crossing.
        sprint_finish = env._finished.float() / env.step_dt

    level3_forward_speed = torch.zeros_like(lin_vel_error)
    overspeed = torch.zeros_like(lin_vel_error)
    if level3:
        # Plateau at the tracking target. Faster motion cannot earn more speed credit.
        ceiling = target_xy[:, 0].clamp(0.0, cfg.level3_speed_cap)
        level3_forward_speed = torch.minimum(speed.clamp_min(-1.0), ceiling) * valid * accelerate
        if cfg.c2_stage:
            level3_forward_speed = level3_forward_speed * gait
        if cfg.c_variant == "d8" and env.race.pillar_bounds is not None:
            cost = pillar_closing_cost(env.race, cfg, xy, velocity_xy)
            variant_terms["d8_pillar_closing"] = cost * (valid & ~env._drill & ~env._failed) * gait
        if cfg.c_variant == "d9":
            # cf_age restarts at each actual fall and is zero after standing or finishing.
            elapsed = env._pedals.cf_age * env.step_dt
            ramp = (elapsed - cfg.d9_start_s) / (cfg.d9_full_s - cfg.d9_start_s)
            variant_terms["d9_long_recovery"] = ramp.clamp(0, 1)
        if cfg.c_variant == "d10" and metrics is not None:
            metrics["d10_straight"] = straight.float()
            metrics["d10_forward"] = speed.clamp_min(0) * straight
        if cfg.c_variant == "d7":
            variant_terms["d7_pillar_hit"] = pillars.hit.float() / env.step_dt
            if metrics is not None:
                zone = pillars.zone & valid & (gait > 0) & ~env._drill
                metrics["d7_zone"] = zone.float()
                metrics["d7_forward"] = speed.clamp_min(0) * zone
                metrics["d7_hits"] = pillars.hit.float()
        if cfg.c_variant == "ce":
            landing = env._pedals.step_width
            width = landing.width
            deviation = width - width.clamp(cfg.ce_min_width_m, cfg.ce_max_width_m)
            cost = (deviation / cfg.ce_min_width_m).square().clamp_max(2)
            variant_terms["ce_step_width"] = cost * landing.event * gait / env.step_dt
            if metrics is not None:
                metrics["ce_steps"] = landing.event.float()
                metrics["ce_width"] = width * landing.event
                metrics["ce_narrow"] = (landing.event & (width < cfg.ce_min_width_m)).float()
                metrics["ce_cross"] = (landing.event & (width < 0)).float()
                metrics["ce_wide"] = (landing.event & (width > cfg.ce_max_width_m)).float()
        if cfg.c_variant in ("cf", "cg"):
            # The running mask excludes falls. Use the actual recovery window instead.
            active = env._pedals.cf_active
            backward = (-speed).clamp_min(0)
            excess = (backward - cfg.cf_tolerance_mps).clamp(0, cfg.cf_excess_cap_mps)
            if cfg.c_variant == "cg":
                # Use current support, not the retrospective first-stand classification.
                height = (env._pelvis_clearance - cfg.cg_start_height) / (cfg.c2_stand_height - cfg.cg_start_height)
                up = (-data.projected_gravity_b.torch[:, 2] - cfg.cg_start_up) / (cfg.c2_dynamic_up - cfg.cg_start_up)
                scale = torch.minimum(height, up).clamp(0, 1) * (env._pedals.support_steps > 0)
                variant_terms["cg_backward"] = excess * active * scale
            else:
                variant_terms["cf_backward"] = excess * active
            if metrics is not None:
                # Keep the same denominator in both variants, including free repositioning.
                metrics["cf_frames"] = active.float()
                metrics["cf_backward_speed"] = backward * active
                metrics["cf_reverse"] = ((excess > 0) & active).float()
        if braking:
            zone = (brake > 0) & valid & (gait > 0)
            level3_forward_speed *= 1 - brake
            excess = (speed - local_limit).clamp(0, 2)
            variant_terms["cc_pillar_overspeed"] = excess.square() * brake * valid * gait
            variant_terms["cc_pillar_approach"] = risk.square() * zone * gait
            if metrics is not None:
                metrics["cc_zone"] = zone.float()
                metrics["cc_forward"] = speed.clamp_min(0) * zone
                metrics["cc_risk"] = ((risk > 0) & zone).float()
        overspeed = (speed - cfg.level3_speed_cap).clamp_min(0.0).square() * valid
        if metrics is not None:
            metrics["valid_forward_mps"] = speed.clamp_min(0.0) * valid
            metrics["lane_speed_mps"] = speed * inside
            metrics["target_error_xy"] = lin_vel_error.sqrt()

    pillar_proximity = torch.zeros_like(lin_vel_error)
    if cfg.pillar_proximity and env.race.pillar_bounds is not None:
        clearance = env.race.pillar_clearance(env._position(), data.root_lin_vel_w.torch[:, :2])
        # Clearance is measured from the root to the pillar footprint.
        pillar_proximity = (1.0 - clearance / cfg.pillar_clearance_m).clamp(0.0, 1.0).square()

    return {
        **pedal_terms,
        **variant_terms,
        "base_height": base_height,
        "upright": upright_score,
        "hip_pitch_excess": pitch_excess,
        "termination": env._failed.float(),
        "fallen_time": fallen_time,
        "track_lin_vel_xy_exp": tracking_gate * torch.exp(-lin_vel_error / cfg.tracking_std**2),
        "track_ang_vel_z_exp": tracking_gate * torch.exp(-yaw_rate_error / cfg.tracking_std**2),
        "ang_vel_xy_l2": ang_vel_xy,
        "flat_orientation_l2": flat_orientation,
        "dof_torques_l2": joint_torques,
        "dof_acc_l2": joint_accel,
        "action_rate_l2": action_rate,
        "dof_pos_limits": joint_pos_limits,
        "joint_deviation_hip": hip_deviation,
        "joint_deviation_arms": arm_deviation,
        "joint_deviation_fingers": joint_deviation(env._finger_joint_ids),
        "joint_deviation_torso": torso_deviation,
        "feet_air_time": feet_air_time,
        "feet_slide": feet_slide,
        "sprint_progress": sprint_progress,
        "sprint_finish": sprint_finish,
        "sprint_lateral": sprint_lateral,
        "sprint_heading": sprint_heading,
        "pillar_proximity": pillar_proximity,
        "level3_forward_speed": level3_forward_speed,
        "level3_overspeed": overspeed,
        "round_hip_motion": round_hip_motion,
        "round_hip_phase": round_hip_phase,
        "round_hip_reverse": round_hip_reverse,
        "stance_wrong_way": stance_wrong_way,
    }
    # ==================== TODO: END ====================
