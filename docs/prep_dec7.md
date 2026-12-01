# Prep for the final-presentation practice run (Mon 7 Dec 2026, 2:00 PM)

This file tracks every item from the 27 Nov meeting (docs/meeting_2026-11-27.md sections 6-7): what was done,
where the output is, and what is left. Newest entries go at the bottom of the log.

## Status board

| # | Item (27 Nov meeting) | Status | Output |
|---|---|---|---|
| 1 | PPO from scratch vs two-step (CMA-ES -> clone -> PPO): good % and speed WITH motor noise | in progress | see log |
| 2 | G1 robot limits vs human-like limits (skeleton model): good % and speed with noise | in progress (laptop) | results/kinematic/cmaes_vs_rl/lim_*_a270.json |
| 3 | Fix the g1_cmaes_vs_rl.png legend (dashed = other seeds, speeds per bowler) | DONE 1 Dec | results/kinematic/cmaes_vs_rl/g1_cmaes_vs_rl.png |
| 4 | One slide: CMA-ES problem as maths + RL problem as an MDP | in progress | docs/maths_slide.* |
| 5 | Study CMA-ES and PPO for committee questions | todo (user) | docs/master_guide.pdf, docs/learn/ |
| 6 | Final-presentation draft: problem + lit review -> method -> analysis -> limitations | todo | docs/final_presentation/ |
| 7 | Fetch the final 70M tracking-RL numbers (G1 whole-body) from the HPC | blocked: VPN down | |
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
