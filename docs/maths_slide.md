# The two optimisation problems, written as maths (27 Nov meeting, item 4)

The supervisor asked for one slide with the CMA-ES problem written mathematically: the objective, the
constraints and how they are enforced, the action and the state. The report shows this maths, so the code must
match it. The last section of this file checks each symbol against the code line that implements it.

Setting throughout: release angle 270°, arm handover 0.5 s before the captured release, good length
10.9–12.9 m, timing skill σ = 4 ms (the "half good" bowler, τ = 0.5).

---

## A. Step 1: CMA-ES finds one open-loop plan

**Decision variable (the "action").** One torque command per arm motor at each knot:

$$x = \big(x_{k,j}\big) \in [-1,1]^{K\times J},\qquad K = 34 \text{ knots } (t_k = -0.50, -0.48, \dots, +0.16\text{ s}),\; J = 7 \text{ motors}$$

That is 238 numbers. Between knots the command is linear, held for each 20 ms decision, and scaled by the
motor's limits:

$$u_j(t) = \operatorname{clip}\Big(\textstyle\sum_k \phi_k(t)\,x_{k,j},\,-1,\,1\Big),\qquad
\text{torque}_j(t) = u_j(t)\;\tau^{\max}_j\; a_j\big(\dot q_j\big)$$

Here $\phi_k$ is the piecewise-linear "hat" basis and $a_j(\dot q_j)\in[0,1]$ is the motor's torque–speed curve
(human Hill curve / G1 or H1 DC motor).

**State.** There is no state in the decision. The plan is open loop: a function of time only, the same
whatever happens. The simulator's state (body from motion capture, arm joints $q, \dot q$) only enters
through the outcome.

**Outcome of one plan** (one MuJoCo rollout plus the landing curve):

- $v(x)$: release speed
- $(L(x), \ell(x))$: length and line where the ball lands
- $e(x)$: elbow extension (the ICC measure)
- $P(x)$: probability of a good ball when the release instant is off by $\delta \sim \mathcal N(0, \sigma^2)$

$$P(x) = \int \mathbf 1\big[\text{good if released at } t^\* + \delta\big]\,\mathcal N(\delta;0,\sigma^2)\,d\delta,
\quad \text{good} = \{\,10.9 \le L \le 12.9,\; |\ell| \le 0.5,\; e \le 15^\circ\,\}$$

**The optimisation problem:**

$$\max_{x\in[-1,1]^{238}} \; v(x)\quad\text{s.t.}\quad
\underbrace{e(x) \le 15^\circ}_{\text{ICC law}},\;\;
\underbrace{10.9 \le L(x) \le 12.9,\;|\ell(x)| \le 0.5}_{\text{good length and line}},\;\;
\underbrace{P(x) \ge \tau}_{\text{timing tolerance}}$$

with τ = 0 ("fastest"), 0.5 ("half good") or 0.75 ("3 in 4 good").

**How the constraints are enforced.** It is neither a Lagrangian nor a cut. It is a *static penalty with
feasibility-first ranking*. CMA-ES minimises

$$f(x) = \begin{cases} -v(x) & \text{all constraints met}\\[2pt]
100 + 30\,g(x) - 0.1\,v(x) & \text{otherwise}\\[2pt]
400 & \text{ball never released}\end{cases}$$

$$g(x) = d_{\text{zone}}(L,\ell) + \tfrac{1}{5}\,\big(e(x) - 15^\circ\big)^+ + 10\,\big(\tau - P(x)\big)^+$$

Any feasible plan scores ≤ 0 and any infeasible one scores ≥ 85, so a feasible plan always beats an infeasible
one. Among infeasible plans, the one closer to feasible wins. The box $x\in[-1,1]$ is enforced by CMA-ES's own
boundary handling, so commands outside the motor's range are never tried.

**Optimiser.** Separable (diagonal) CMA-ES:

- population λ = 28, start step σ₀ = 0.3, 600 generations;
- warm-started from inverse dynamics (the arm made to follow the captured human arm, as far as the motors allow)
  and from zero;
- elitist bookkeeping: the best plan ever seen is returned.

---

## B. Step 2: PPO learns a closed-loop policy (an MDP)

**State** $s_t$ (20–21 numbers, every 20 ms):

$$s_t = \big(\,\varphi_t,\ \sin\pi\varphi_t,\ \cos\pi\varphi_t,\ q_t,\ \dot q_t/10,\ p^{\text{hand}}_t - p^{\text{shoulder}}_t\,\big),
\qquad \varphi_t = t - t_{\text{release}}^{\text{ref}}$$

**Action** $a_t \in [-1,1]^7$: the same seven motor commands $u_j$ as above, now chosen *from the state*,
$a_t \sim \pi_\theta(\cdot\mid s_t)$. This lets the policy correct mid-swing.

**Transition.** One MuJoCo step of 20 ms: the body follows the capture, the arm is driven by the motors. With
motor noise, every command becomes $a_t\,(1 + \sigma_m\,\varepsilon_t)$ with $\varepsilon_t\sim\mathcal N(0,1)$
(signal-dependent noise, Harris & Wolpert).

**Reward.** Sparse: 0 every step, and one payment when the delivery is scored:

$$r_T = 10\,R,\qquad
R(\text{release}) = \begin{cases} 1 + 0.5\,v\ [\text{m/s}] & \text{legal and on length and line}\\
-d_{\text{zone}} & \text{legal, missed}\\
-d_{\text{zone}} - 2 & \text{illegal (elbow} > 15^\circ)\\
-10.9 - 2 = -12.9 & \text{no ball (never released, bent arm, outside window or plane)}\end{cases}$$

The miss distance is capped at 10.9 m, so any release scores better than never releasing.

With the timing-tolerance reward (σ = 4 ms), $R$ is the *expected* value over the release error δ. Its "good"
part is divided by $\max(P, \tau)$: below the target τ, tolerance pays; above it, only speed pays. So the bowler
settles at $P \approx \tau$ with as much speed as it can find.

**Objective:**

$$\max_\theta\ \mathbb E_{\pi_\theta}\Big[\textstyle\sum_t \gamma^t r_t\Big],\qquad \gamma = 0.9999$$

γ is almost 1 because the policy controls when the episode ends. Discounting would let a policy earn more by
stalling (the "episodic discounting trap").

**The episode is not fixed length.** It ends when the delivery is scored: at the release, or 40 ms after it with
the tolerance reward. A ball still held at the cut-off ($t_{\text{release}}^{\text{ref}} + 0.15$ s) is a no-ball.

**The constraints in RL** are inside the reward: the illegal penalty −2 and the zone distance. There is no hard
constraint. (The PPO-Lagrangian variant instead moves legality into a cost with a learned multiplier λ.)

**PPO settings:** learning rate 3·10⁻⁴, clip 0.2, entropy 0.003, target KL 0.03, minibatch 4096.

---

## C. How the two steps connect

1. **CMA-ES** solves A and gives the plan $x^\*$.
2. **Clone:** roll out with small action noise around the plan, and regress the policy mean onto the plan's
   command at that time: $\min_\theta \sum (\mu_\theta(s_t) - u(t; x^\*))^2$. The critic is regressed onto the
   delivery's reward.
3. **PPO** starts from the clone ($\theta_0$), with exploration std $e^{-3.2} \approx 0.04$, and optimises B.

The connection is a warm start. There is no imitation term in the reward.

---

## D. Maths ↔ code check

| Symbol / statement | Code |
|---|---|
| $x\in[-1,1]^{34\times 7}$, knots every 20 ms from −0.5 to +0.16 s | `scripts/kin_frontier.py` `set_knots` (`--knot-dt 0.02 --handover 0.5`), `interp_matrix` |
| $u = \text{clip}(\Phi x)$ held per 20 ms | `kin_frontier.py` `evaluate`: `np.clip(_M @ x, -1, 1)` |
| torque = $u\,\tau^{\max} a(\dot q)$ | `envs/kinematic_bowl_env2.py` `_torques`; `envs/arm_limits.py` `available` |
| $v, L, \ell, e$, good | `envs/runup_bowl_env.py` `_release`; legality `envs/legality.py` (`LEGAL_EXTENSION_DEG = 15`) |
| $P(x)$ under $\mathcal N(0,\sigma^2)$ | `scripts/kin_equifinality.py` `delivery` → `p_good_continuous` (`--p-cont --jitter-sd-ms 4`) |
| $g(x)$ | `kin_frontier.py` `violation` (zone distance + (ext−15)⁺/5 + 10(τ−P)⁺) |
| $f(x)$, feasibility first, 400 for no release | `kin_frontier.py` `fitness` |
| box bounds, λ = 28, σ₀ = 0.3, separable | `kin_frontier.py` `optimise`: `cma.CMAEvolutionStrategy(..., bounds [-1, 1], popsize, CMA_diagonal)` |
| state $s_t$ | `envs/kinematic_bowl_env.py` `_kin_obs` |
| motor noise $a(1+\sigma_m\varepsilon)$ | `envs/kinematic_bowl_env2.py` `step` (`torque_noise_sd`) |
| reward $R$ (1 + 0.5v, −d, −d−2), ×10 | `envs/runup_bowl_env.py` `_task_reward`; `task_weight = 10` in `kinematic_bowl_env2.step` |
| expected reward over δ, divided by max(P, τ) | `envs/kinematic_bowl_env2.py` `_expected` |
| γ = 0.9999, PPO settings | `scripts/train_runup.py` (`PPO(... gamma=0.9999, ent_coef=0.003, target_kl=0.03)`) |
| clone | `scripts/bc_from_frontier.py` steps 1–4 |
