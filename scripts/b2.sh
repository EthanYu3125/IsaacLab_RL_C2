#!/usr/bin/env bash
# Run from the project root. Only evaluation accepts a checkpoint.
set -euo pipefail
task=Miislab-Humanoid-Gait-Rl-G1-Direct-v1
settings=(
  env.race_level=LEVEL1 env.sprint_length=10.0 env.forward_speed=1.2
  env.rewards.startup_training=true env.rewards.bicycle_training=true
  env.rewards.pedal_b2=true env.rewards.recovery_training=false
  env.rewards.round_hip_motion=0.0 env.rewards.round_hip_phase=0.0 env.rewards.round_hip_clockwise=false
  env.rewards.base_height=1.5 env.rewards.upright=1.0 env.rewards.feet_air_time=0.5
  env.rewards.track_lin_vel_xy_exp=1.5 env.rewards.track_ang_vel_z_exp=1.0
  env.rewards.sprint_progress=2.0 env.rewards.sprint_finish=10.0
  env.rewards.sprint_lateral=-1.0 env.rewards.sprint_heading=-1.0
  env.rewards.hip_pitch_excess=0.0 env.rewards.dof_pos_limits=-0.3
  env.rewards.action_rate_l2=-0.003 env.rewards.joint_deviation_fingers=-0.05
  env.rewards.pedal_motion=3.0 env.rewards.pedal_alternate=1.0
  env.rewards.pedal_reverse=-0.5 env.rewards.pedal_push=0.6
  env.rewards.pedal_quarter=0.2 env.rewards.pedal_half=0.3
  env.rewards.pedal_three_quarters=0.5 env.rewards.pedal_turn=1.5
  env.rewards.pedal_pair=0.5 env.rewards.pedal_rate_gap=-0.25 env.rewards.pedal_push_switch=0.1
)
case "${1:-}" in
  smoke|train)
    iterations=5000
    if [[ $1 == smoke ]]; then iterations=100; fi
    git rev-parse HEAD
    for arm in 0.0 -0.05; do
      echo "B2 scratch seed=42 iterations=$iterations joint_deviation_arms=$arm"
      uv run isaaclab train --rl_library skrl --task "$task" --viz none \
        --num_envs 512 --seed 42 --max_iterations "$iterations" agent.agent.learning_rate=0.0001 \
        "${settings[@]}" "env.rewards.joint_deviation_arms=$arm"
    done
    ;;
  play)
    [[ ${2:-} == 0.0 || ${2:-} == -0.05 ]] || { echo "Expected 0.0 or -0.05" >&2; exit 2; }
    [[ -f ${3:-} ]] || { echo "Expected checkpoint path" >&2; exit 2; }
    uv run isaaclab play --rl_library skrl --task "$task" --num_envs 1 --seed 42 \
      --visualizer newton_gl --checkpoint "$3" "${settings[@]}" "env.rewards.joint_deviation_arms=$2"
    ;;
  *) echo "Usage: bash scripts/b2.sh smoke | train | play ARM_WEIGHT CHECKPOINT" >&2; exit 2 ;;
esac
