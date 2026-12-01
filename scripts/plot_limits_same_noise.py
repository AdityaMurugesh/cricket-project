"""27 Nov meeting item 2: human-like vs G1 vs H1 arm limits on the captured skeleton, under the same noise.

Reads results/kinematic/cmaes_vs_rl/lim_{human,g1,h1}_a270.json (scripts/prep_dec7/score_limits.sh) and draws
  left:  good balls (%) at 4 ms release-timing error against motor noise, for the "half good" bowlers
         (solid = PPO policy, dashed = the CMA-ES plan it started from)
  right: noise-free speed of the fastest legal good ball and of the half-good bowler, per arm (PPO)

    python scripts/plot_limits_same_noise.py [--out results/kinematic/cmaes_vs_rl/limits_same_noise.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/kinematic/cmaes_vs_rl"
INK, INK2, GRID, BG = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff"
# arm -> label, colour (lightness differs, not hue alone)
ARMS = {"human": ("human-like arm", "#8f2227"), "g1": ("G1 robot arm", "#2a78d6"), "h1": ("H1 robot arm", "#1b3a6b")}
CONDS = ["none", "t0.05", "t0.15"]


def load():
    return {k: json.load(open(DIR / f"lim_{k}_a270.json")) for k in ARMS if (DIR / f"lim_{k}_a270.json").exists()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", default="4", help="release-timing SD (ms) for the good-ball rate")
    ap.add_argument("--out", default=str(DIR / "limits_same_noise.png"))
    a = ap.parse_args()
    d = load()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor(BG)
    xs = np.arange(len(CONDS))
    ends = []
    for k, res in d.items():
        name, col = ARMS[k]
        for item, ls, mk, lab in (("rl_tt0.5", "-", "o", "PPO"), ("cmaes_tt0.5", "--", "s", "CMA-ES plan")):
            if item not in res or not all(c in res[item] for c in CONDS):
                continue
            ys = [100 * res[item][c]["p_cont"][a.sd] for c in CONDS]
            kmh = res[item]["none"]["speed_kmh"]
            ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=2.2 if ls == "-" else 1.5, ms=6.5,
                    label=f"{name}, {lab} ({kmh:.0f} km/h)")
            ends.append((ys[-1], col))
    placed = []
    for y, col in sorted(ends):              # end labels, nudged apart when two lines end close together
        yl = max([y] + [q + 2.6 for q in placed if abs(q - y) < 2.6])
        placed.append(yl)
        ax.annotate(f"{y:.0f}%", (xs[-1], y), xytext=(xs[-1] + 0.1, yl), va="center", fontsize=9, color=col)
    ax.set_xticks(xs)
    ax.set_xticklabels(["none", "5%", "15%"])
    ax.set_xlim(-0.2, len(CONDS) - 0.55)
    ax.set_ylim(0, 70)
    ax.set_xlabel("motor noise per 20 ms command", color=INK, fontsize=10)
    ax.set_ylabel(f"good balls (%), {a.sd} ms timing error", color=INK, fontsize=10)
    ax.set_title("Bowlers aiming for half good: same noise for all", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    # right: speeds
    w = 0.36
    labels = list(d)
    for j, (item, lab, alpha) in enumerate((("rl_fast", "fastest good ball", 1.0), ("rl_tt0.5", "half-good bowler", 0.45))):
        vals = [d[k][item]["none"]["speed_kmh"] if item in d[k] else np.nan for k in labels]
        bars = bx.bar(np.arange(len(labels)) + (j - 0.5) * w, vals, w, color=[ARMS[k][1] for k in labels],
                      alpha=alpha, label=lab, edgecolor="none")
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                bx.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    bx.set_xticks(np.arange(len(labels)))
    bx.set_xticklabels([ARMS[k][0] for k in labels], fontsize=9)
    bx.set_ylabel("release speed, no noise (km/h)", color=INK, fontsize=10)
    bx.set_ylim(0, 110)
    bx.set_title("Speed (PPO, legal, on length)", loc="left", fontsize=11, color=INK)
    from matplotlib.patches import Patch
    bx.legend(handles=[Patch(color=INK2, label="fastest good ball"), Patch(color=INK2, alpha=0.45,
                                                                          label="half-good bowler")],
              fontsize=8, frameon=False, loc="upper right")
    for z in (ax, bx):
        z.set_facecolor(BG)
        z.grid(color=GRID, lw=0.8, axis="y")
        for s in ("top", "right"):
            z.spines[s].set_visible(False)
        z.tick_params(colors=INK2, labelsize=9)
    fig.text(0.01, 0.005, "Captured skeleton body, 270° release, 210 deliveries per point (21 starts x 10 noise draws), "
             "the same draws for every bowler.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(a.out, dpi=170, facecolor=BG)
    print("wrote", a.out)
    for k, res in d.items():
        for item in ("cmaes_tt0.5", "rl_tt0.5", "cmaes_fast", "rl_fast"):
            if item in res:
                r = res[item]
                print(f"{k:6s} {item:12s} {r['none']['speed_kmh']:6.1f} km/h  " + "  ".join(
                    f"{c}: {100 * r[c]['p_cont'][a.sd]:5.1f}%" for c in CONDS if c in r))


if __name__ == "__main__":
    main()
