"""Render the maths of docs/maths_slide.md as transparent PNGs for the deck (matplotlib mathtext, Computer Modern).

    python docs/final_presentation/equations.py   ->  docs/final_presentation/img/eq_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "img"
INK = "#1a1a1a"
plt.rcParams["mathtext.fontset"] = "cm"

EQS = {
    # CMA-ES problem
    "cma_var": r"$x \in [-1,1]^{34\times 7}\qquad u_j(t)=\mathrm{clip}\left(\sum_k \phi_k(t)\,x_{k,j}\right)$",
    "cma_problem": r"$\max_{x}\ \ v(x)\quad \mathrm{s.t.}\quad e(x)\leq 15^\circ,\ \ 10.9\leq L(x)\leq 12.9\ \mathrm{m},\ \ "
                   r"|\ell(x)|\leq 0.5\ \mathrm{m},\ \ P(x)\geq\tau$",
    "cma_P": r"$P(x)=\Pr_{\delta\sim\mathcal{N}(0,\,\sigma^2)}\left[\,\mathrm{good\ ball\ if\ released\ at\ }"
             r"t^{*}+\delta\,\right],\qquad \sigma = 4\ \mathrm{ms}$",
    "cma_f1": r"$f(x)=-v(x)\qquad\qquad\qquad\qquad\ \ \mathrm{all\ constraints\ met}$",
    "cma_f2": r"$f(x)=100+30\,g(x)-0.1\,v(x)\qquad\mathrm{otherwise}$",
    "cma_g": r"$g(x)=d_{\mathrm{zone}}+\frac{1}{5}\,(e-15^\circ)^{+}+10\,(\tau-P)^{+}$",
    # RL problem
    "rl_state": r"$s_t=\left(\varphi_t,\ \sin\pi\varphi_t,\ \cos\pi\varphi_t,\ q_t,\ \dot q_t/10,\ "
                r"p^{\mathrm{hand}}_t-p^{\mathrm{shoulder}}_t\right)$",
    "rl_action": r"$a_t\sim\pi_\theta(\cdot\,|\,s_t),\quad a_t\in[-1,1]^7\qquad"
                 r"\mathrm{noise:}\ a_t\,(1+\sigma_m\varepsilon_t)$",
    "rl_reward": r"$r_T=10\,R,\quad R=1+0.5\,v\ (\mathrm{good});\ -d\ (\mathrm{miss});\ -d-2\ (\mathrm{illegal})$",
    "rl_obj": r"$\max_\theta\ \mathbb{E}_{\pi_\theta}\left[\sum_t \gamma^t r_t\right],\qquad \gamma=0.9999$",
    "bc": r"$\min_\theta\ \sum_t \left\|\mu_\theta(s_t)-u(t;x^{*})\right\|^2$",
}


def render(name, tex, size=26):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=size, color=INK)
    fig.savefig(OUT / f"eq_{name}.png", dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for k, v in EQS.items():
        render(k, v)
    print("wrote", len(EQS), "equations to", OUT)
