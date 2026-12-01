#!/usr/bin/env bash
# Action item 1 (27 Nov meeting): score the PPO-from-scratch bowlers (hpc/packs/scratch_*.txt) under the same noise as
# the two-step bowlers they are compared with (same env, starts and noise seeds as compare_cmaes_rl's existing
# g1_a270_j4_t0.5 / g1_a270_fast / lim_human_a270 files). Each policy is scored at the end of training (20M steps)
# and at the checkpoint nearest 6M steps (the two-step budget: ~2M step-equivalents of CMA-ES + 4M PPO).
# One process per policy (each writes its own label), P at a time:
#   P=8 bash scripts/prep_dec7/score_scratch.sh        (HPC: through hpc/cmds.pbs or nice on the login node)
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
G1F=results/kinematic/frontier/g1/frontier_a270_h500_k20_j4_pc_drag_se_T3aL_g1.json
HF=results/kinematic/frontier/limits/frontier_a270_h500_k20_j4_pc_drag_se_limhuman.json
near6m() {   # the checkpoint of run $1 nearest 6M steps
    ls checkpoints/$1_ckpts/step_*_steps.zip 2>/dev/null | awk -F'step_|_steps' '{d=$2-6000000; if (d<0) d=-d; print d, $0}' \
        | sort -n | head -1 | cut -d' ' -f2
}
jobs=()
for spec in "g1_tt:$G1F:0.5:kin2_g1_scratch_tt0p5_j4_a270_T3aL_0" "g1_tt:$G1F:0.5:kin2_g1_scratch_tt0p5_j4_a270_T3aL_1" \
            "g1_fast:$G1F:0:kin2_g1_scratch_fast_a270_T3aL_0" "g1_fast:$G1F:0:kin2_g1_scratch_fast_a270_T3aL_1" \
            "human_tt:$HF:0.5:kin2_v3_limhuman_scratch_tt0p5_j4_a270_T3a_0" "human_fast:$HF:0.5:kin2_v3_limhuman_scratch_fast_a270_T3a_0"; do
    IFS=: read -r grp fr tau run <<< "$spec"
    s=${run##*_}
    [ -f checkpoints/$run.zip ] && jobs+=("--label scratch_${grp}_s${s}_final --env-from $fr:$tau --ppo rl_scratch=checkpoints/$run.zip")
    c=$(near6m $run)
    [ -n "$c" ] && jobs+=("--label scratch_${grp}_s${s}_6m --env-from $fr:$tau --ppo rl_scratch=$c")
done
printf '%s\n' "${jobs[@]}" | xargs -P "${P:-8}" -L 1 python scripts/compare_cmaes_rl.py 2>&1 | grep -v Warning
echo "score_scratch done"
