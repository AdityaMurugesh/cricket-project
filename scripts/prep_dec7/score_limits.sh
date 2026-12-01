#!/usr/bin/env bash
# Action item 2 (27 Nov meeting): human-like vs G1 vs H1 arm limits on the skeleton bowler, same-noise scoring.
# For each limit profile: CMA-ES plan, its behaviour clone, and the PPO fine-tune, for the 4 ms / 50% bowler and the
# fastest ball. 210 deliveries per noise level (21 starts x 10 seeds), motor noise none / 5% / 15%.
set -e
cd "$(dirname "$0")/../.."
PY=cricket/Scripts/python.exe
for P in human g1 h1; do
  F=results/kinematic/frontier/limits/frontier_a270_h500_k20_j4_pc_drag_se_lim$P.json
  C=checkpoints/kin2_v3_lim${P}
  $PY scripts/compare_cmaes_rl.py --label lim_${P}_a270 --env-from $F:0.5 \
    --plan plan_tt0.5=$F:0.5 plan_fast=$F:0 \
    --ppo clone_tt0.5=${C}_tt0p5_j4_h500_a270_T3a_0_init.zip rl_tt0.5=${C}_tt0p5_j4_h500_a270_T3a_0.zip \
          clone_fast=${C}_fast_h500_a270_T3a_0_init.zip rl_fast=${C}_fast_h500_a270_T3a_0.zip
done
echo ALL_DONE
