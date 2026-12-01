#!/usr/bin/env bash
# Action item 2 (27 Nov meeting): human-like vs G1 vs H1 arm limits on the skeleton bowler, same-noise scoring.
# For each limit profile: the CMA-ES plan and the PPO policy (CMA-ES -> clone -> PPO), for the 4 ms / 50% bowler and
# the fastest ball. 210 deliveries per noise level (21 starts x 10 seeds), motor noise none / 5% / 15%.
# usage: bash scripts/prep_dec7/score_limits.sh <human|g1|h1>     (one profile per process, single thread)
set -e
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=$1
F=results/kinematic/frontier/limits/frontier_a270_h500_k20_j4_pc_drag_se_lim$P.json
C=checkpoints/kin2_v3_lim${P}
cricket/Scripts/python.exe scripts/compare_cmaes_rl.py --label lim_${P}_a270 --env-from $F:0.5 \
  --plan cmaes_tt0.5=$F:0.5 cmaes_fast=$F:0 \
  --ppo rl_tt0.5=${C}_tt0p5_j4_h500_a270_T3a_0.zip rl_fast=${C}_fast_h500_a270_T3a_0.zip
echo DONE $P
