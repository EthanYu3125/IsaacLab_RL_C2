#!/usr/bin/env bash
# Run from the project root. Keep the 22:39 checkpoint separate from all new runs.
set -euo pipefail
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
source_pt="${SOURCE_PT:-logs/skrl/humanoid_gait_rl_g1/2026-12-15_22-39-09_ppo_torch/checkpoints/best_agent.pt}"
sha=06c814070684600770b6fa1fe4a5e54d176e86a496c567ec3c688f0ef621646c
recovery=(
  env.race_level=LEVEL3 env.forward_speed=1.2
  env.rewards.bicycle_training=true env.rewards.recovery_training=true
  env.rewards.pedal_b2=false env.rewards.startup_training=true
  env.rewards.base_height=1.5 env.rewards.upright=1.0
  env.rewards.track_lin_vel_xy_exp=1.5 env.rewards.track_ang_vel_z_exp=1.0
  env.rewards.hip_pitch_excess=0.0 env.rewards.dof_pos_limits=-0.3
  env.rewards.action_rate_l2=-0.003 env.rewards.joint_deviation_arms=-0.05
  env.rewards.feet_air_time=0.5 env.rewards.round_hip_motion=0.0 env.rewards.round_hip_phase=0.0
  env.rewards.pedal_motion=1.0 env.rewards.pedal_alternate=0.4 env.rewards.pedal_turn=0.0
)
verify_source() {
  printf '%s  %s\n' "$sha" "$source_pt" | sha256sum -c -
}
case "${1:-}" in
  smoke|train)
    verify_source
    git rev-parse HEAD
    iterations=10000
    if [[ $1 == smoke ]]; then iterations=100; fi
    uv run isaaclab train --rl_library skrl --task "$task" --viz none \
      --num_envs 512 --seed 42 --max_iterations "$iterations" --checkpoint "$source_pt" \
      "${recovery[@]}" env.rewards.fallen_fraction=0.75
    ;;
  rise|l2|l3)
    if [[ -z ${2:-} ]]; then verify_source; fi
    model="${2:-$source_pt}"
    [[ -f "$model" ]] || { echo "Missing checkpoint: $model" >&2; exit 2; }
    case "$1" in
      rise) settings=("${recovery[@]}" env.rewards.fallen_fraction=1.0) ;;
      l2) settings=(env.race_level=LEVEL2 env.forward_speed="${SPEED:-0.0}") ;;
      l3) settings=(env.race_level=LEVEL3 env.forward_speed="${SPEED:-0.0}") ;;
    esac
    uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 --seed 42 \
      --visualizer newton_gl --checkpoint "$model" "${settings[@]}"
    ;;
  *) echo "Usage: bash scripts/recovery.sh smoke|train|rise|l2|l3 [play-checkpoint]" >&2; exit 2 ;;
esac
