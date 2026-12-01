"""27 Nov meeting item 1: PPO from scratch vs the two-step recipe (CMA-ES -> clone -> PPO), under the same noise.

Inputs (results/kinematic/cmaes_vs_rl/): the two-step files g1_a270_j4_t0.5.json, g1_a270_fast.json,
lim_human_a270.json, and the from-scratch files scratch_<grp>_s<seed>_{final,6m}.json (scripts/prep_dec7/score_scratch.sh).
One panel per setting: good balls (%) at 4 ms release-timing error against motor noise. Legend: noise-free speed.

    python scripts/plot_scratch_vs_twostep.py  -> results/kinematic/cmaes_vs_rl/scratch_vs_twostep.png (+ a table)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/kinematic/cmaes_vs_rl"
INK, INK2, GRID, BG = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1b7f5a"
CONDS = ["none", "t0.05", "t0.15"]
SD = "4"
# panel: title, two-step file, {item: kind}, scratch group
PANELS = [("G1 robot, aim: half good", "g1_a270_j4_t0.5", "g1_tt"),
          ("G1 robot, fastest ball", "g1_a270_fast", "g1_fast"),
          ("Human-like arm, aim: half good", "lim_human_a270", "human_tt"),
          ("Human-like arm, fastest ball", "lim_human_a270", "human_fast")]


def two_step_items(d, grp):
    if grp.startswith("human"):
        suf = "tt0.5" if grp.endswith("tt") else "fast"
        return [("cmaes", d.get(f"cmaes_{suf}")), ("rl", d.get(f"rl_{suf}"))]
    return [("cmaes", d.get("cmaes"))] + [("rl", d[k]) for k in sorted(d) if k.startswith("rl_")]


def main():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    fig.patch.set_facecolor(BG)
    xs = np.arange(len(CONDS))
    table = []
    for ax, (title, f2, grp) in zip(axes, PANELS):
        ax.set_facecolor(BG)
        d2 = json.load(open(DIR / f"{f2}.json")) if (DIR / f"{f2}.json").exists() else {}
        seen = set()
        for kind, item in two_step_items(d2, grp):
            if not item or not all(c in item for c in CONDS):
                continue
            ys = [100 * item[c]["p_cont"][SD] for c in CONDS]
            col, mk, lab = (BLUE, "s", "CMA-ES plan") if kind == "cmaes" else (ORANGE, "o", "two-step PPO")
            ls = "-" if lab not in seen else "--"
            ax.plot(xs, ys, ls=ls, color=col, marker=mk, lw=2 if ls == "-" else 1.3, ms=6, alpha=1 if ls == "-" else .7,
                    label=f"{lab}: {item['none']['speed_kmh']:.0f} km/h" if lab not in seen else None)
            seen.add(lab)
            table.append((title, lab, item["none"]["speed_kmh"], ys))
        for tag, ls, lab in (("final", "-", "from scratch, 20M"), ("6m", ":", "from scratch, 6M")):
            first = True
            for f in sorted(DIR.glob(f"scratch_{grp}_s*_{tag}.json")):
                item = json.load(open(f)).get("rl_scratch")
                if not item or not all(c in item for c in CONDS):
                    continue
                ys = [100 * item[c]["p_cont"][SD] for c in CONDS]
                kmh = item["none"]["speed_kmh"] or 0
                ax.plot(xs, ys, ls=ls, color=GREEN, marker="^", lw=2 if first else 1.3, ms=6.5,
                        label=f"{lab} ({f.stem.split('_')[-2]}): {kmh:.0f} km/h")
                first = False
                table.append((title, f"{lab} {f.stem.split('_')[-2]}", kmh, ys))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(["none", "5%", "15%"])
        ax.set_xlabel("motor noise per 20 ms command", fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_ylim(-2, 100)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.legend(fontsize=7.8, frameon=False, loc="upper right")
    axes[0].set_ylabel(f"good balls (%), {SD} ms timing error", fontsize=10, color=INK)
    fig.text(0.01, 0.01, "Same simulator, reward and PPO settings; 210 deliveries per point with the same noise draws "
             "for every bowler. Dashed orange: other two-step seeds. Dotted green: the from-scratch policy at 6M steps "
             "(about the two-step budget).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = DIR / "scratch_vs_twostep.png"
    fig.savefig(out, dpi=160, facecolor=BG)
    print("wrote", out)
    for t in table:
        print(f"{t[0]:32s} {t[1]:28s} {t[2] or 0:6.1f} km/h  " + " / ".join(f"{y:4.0f}" for y in t[3]) + " %")


if __name__ == "__main__":
    main()
