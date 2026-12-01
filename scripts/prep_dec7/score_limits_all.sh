#!/usr/bin/env bash
# the three profiles in parallel, each one idle-priority process
cd "$(dirname "$0")/../.."
for P in human g1 h1; do
  cmd //c "start /low /b /wait bash scripts/prep_dec7/score_limits.sh $P" > scripts/prep_dec7/score_limits_$P.log 2>&1 &
done
wait
echo ALL_DONE
