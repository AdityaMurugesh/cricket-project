# Prep for the final-presentation practice run (Mon 7 Dec 2026, 2:00 PM)

This file tracks every item from the 27 Nov meeting (docs/meeting_2026-11-27.md sections 6-7): what was done,
where the output is, and what is left. Newest entries go at the bottom of the log.

## Status board

| # | Item (27 Nov meeting) | Status | Output |
|---|---|---|---|
| 1 | PPO from scratch vs two-step (CMA-ES -> clone -> PPO): good % and speed WITH motor noise | training on HPC (jobs 48005-48007) | hpc/packs/scratch_*.txt |
| 2 | G1 robot limits vs human-like limits (skeleton model): good % and speed with noise | DONE 1 Dec | results/kinematic/cmaes_vs_rl/limits_same_noise.png, lim_*_a270.json |
| 3 | Fix the g1_cmaes_vs_rl.png legend (dashed = other seeds, speeds per bowler) | DONE 1 Dec | results/kinematic/cmaes_vs_rl/g1_cmaes_vs_rl.png |
| 4 | One slide: CMA-ES problem as maths + RL problem as an MDP | DONE (deck slides 6-7) | docs/maths_slide.md (+ maths-code check table) |
| 5 | Study CMA-ES and PPO for committee questions | todo (user) | docs/master_guide.pdf, docs/learn/ |
| 6 | Final-presentation draft: problem + lit review -> method -> analysis -> limitations | DRAFT 1 built (16 slides) | docs/final_presentation/ACOD310_endterm_bowling.pptx |
| 7 | Fetch the final 70M tracking-RL numbers (G1 whole-body) from the HPC | DONE 1 Dec | results/kinematic/g1/track_summary.png, track_starts_*.json |
| 8 | Teams post with updates | todo | |

## Log

### Tue 1 Dec 2026
- HPC not reachable: FortiClient open but the VPN is not connected (`ad-hpc-ln.iitd-ad.local` does not resolve).
  Items 1 and 7 need the HPC; asked the user to connect.
- Item 2 started on the laptop (single process, low priority): `scripts/prep_dec7/score_limits.sh` scores, for each
  arm-limit profile (human / G1 / H1) on the skeleton bowler at 270 deg: the CMA-ES plan, its behaviour clone and
  the PPO fine-tune, for the 4 ms / 50% bowler and the fastest ball. 210 deliveries per point, motor noise
  none / 5% / 15%, the same noise draws for every bowler. Inputs: the 21 Nov limits runs (jobs 40054/40055).
- Item 3 done: `plot_cmaes_vs_rl.py --seed-legend` names every line (CMA-ES / clone / RL + noise-free speed); extra
  training seeds are dashed with one legend entry per kind ("RL seeds 1-3 (dashed): 52-54 km/h"), and the key says
  what dashed means. G1 figure redrawn (same 6 panels, same data); copy in docs/master_guide_files/.
- ~18:15: VPN came up. Item 7: the end-of-run start-point test (`~/starts_eval_final.sh`, final checkpoints of the 3
  G1 tracking runs, trained to ~85M steps) started on the login node (nice), log `logs/starts_eval_final_dec1.log`.
  It rewrites results/kinematic/g1/track_starts_*.json; fetch, then rerun scripts/plot_g1_track.py.
- Item 1 submitted. From-scratch PPO (random start, default exploration, no CMA-ES, no clone), same env/reward/PPO
  settings as the two-step runs, 20M steps, checkpoints every 2M (two-step used ~2M step-equivalents of CMA-ES + 4M
  PPO, so checkpoints allow a matched-budget comparison):
  - scratch_a = job 48006: G1, 4 ms / half good, seeds 0 and 1
  - scratch_b = job 48007: G1, fastest ball, seeds 0 and 1 (queued)
  - scratch_c = job 48005: skeleton bowler with human-like arm limits, 4 ms / half good + fastest
  16 CPU, NENVS 7 each; ~1.6-2k steps/s, so ~3 h per run.
  Gotcha: the HPC `git merge --ff-only` aborted (untracked track_starts_*.json that the running eval rewrites), so
  the pack files were scp'd instead; merge after the eval ends. The first two submissions (48003/48004) died at once
  for lack of the pack file; nothing ran.
- Item 2 re-launched as three parallel idle-priority single-thread processes (one per profile), plan + RL only
  (dropped the clone rows to save time): `scripts/prep_dec7/score_limits_all.sh`.
- Item 2 DONE (all 12 rows, 210 deliveries each). Good balls at 4 ms timing, motor noise none / 5% / 15%:

  | Arm (skeleton body, 270°) | CMA-ES plan, half good | PPO, half good | PPO fastest good ball (no noise) |
  |---|---|---|---|
  | human-like (Holzbaur, Hill) | 73 km/h: 53 / 31 / 14 % | 67 km/h: 58 / 56 / 32 % | 91.4 km/h |
  | G1 motors (25 N m, 37 rad/s) | 71 km/h: 53 / 44 / 29 % | 67 km/h: 58 / 58 / 51 % | 92.9 km/h |
  | H1 motors (40/18 N m, 9/20 rad/s) | 63 km/h: 57 / 47 / 35 % | 61 km/h: 58 / 58 / 52 % | 85.2 km/h |

  Reading: (a) on the human body the G1's arm motors are as fast as a human-like arm, so the full G1's 71 km/h is
  its body (size, waist/shoulder ranges), not its motors; H1 is slower (9 rad/s shoulder). (b) PPO beats every plan
  under noise again. (c) CAVEAT: the human-like arm loses most under noise because the noise is a % of each command
  and its peak torques are 2-3x the G1's (bigger absolute N m error). Next step if asked: noise in absolute torque.
  Figure: scripts/plot_limits_same_noise.py -> results/kinematic/cmaes_vs_rl/limits_same_noise.png.
- Item 7 DONE: final checkpoints (70-95M steps) of the 3 whole-body G1 tracking runs complete the delivery from
  14 / 16 / 18 of 21 start points (25M: 15 / 15 / 16); best run from -0.94 s: joints 7.7 deg, pelvis 0.12 m. From the
  clip's first frame all still fall (retarget glitch). track_summary.png redrawn.
- Item 4 DONE: docs/maths_slide.md = the CMA-ES problem (decision x in [-1,1]^(34x7), max speed s.t. elbow <= 15,
  length/line, P >= tau; static penalty, feasible first), the RL MDP (state, action, sparse reward incl. no-ball
  -12.9, gamma 0.9999, variable episode length), the warm-start link, and a maths <-> code line table.
- Item 6: the deck is built on the OFFICIAL template Downloads/ACOD310_Sem1_2026-27_EndTermPresentation.pptx
  (copied to docs/final_presentation/template_ACOD310_endterm.pptx). Builder: docs/final_presentation/build_deck.py
  (+ equations.py for the maths images, render.ps1 exports PNGs via PowerPoint for checking). 16 slides with
  speaker notes. Deck/renders/video frames are gitignored (public repo): ask before committing.
  Still open on the deck: Result 3 (from scratch) waits for jobs 48005-48007; literature slide to be checked
  against the user's mid-term review (not found on the laptop); title-slide name to confirm.
- Item 1 scoring queued: job 48021 (`hpc/packs/scratch_score.txt` -> `scripts/prep_dec7/score_scratch.sh`), held
  until 48005-48007 end (afterany). Scores each from-scratch policy at 20M and at the checkpoint nearest 6M, writing
  results/kinematic/cmaes_vs_rl/scratch_<grp>_s<seed>_{final,6m}.json. Then locally: fetch those, run
  `python scripts/plot_scratch_vs_twostep.py`, fill the deck's Result 3 card (build_deck.py), rebuild.
  Early training check (~0.6M steps): G1 from scratch 1% good balls in the last 1000 episodes; human-limit fast 29%.
- HPC checkout synced to origin/main (clashing untracked files moved to ~/hpc_untracked_backup_20261201).
