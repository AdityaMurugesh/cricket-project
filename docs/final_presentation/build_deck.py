"""Build the end-term deck on the official ACOD310 template (docs/final_presentation/template_ACOD310_endterm.pptx).

    python docs/final_presentation/equations.py      # once: the maths images
    python docs/final_presentation/build_deck.py     # -> docs/final_presentation/ACOD310_endterm_bowling.pptx

Every number on a slide comes from a results file named in its speaker notes. Slides whose experiment is still
running show a grey "pending" box; rerun this script when the figure exists.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMG = HERE / "img"
OUT = HERE / "ACOD310_endterm_bowling.pptx"

MAROON = RGBColor(0x8F, 0x22, 0x27)
INK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
X0, W = 0.45, 12.43          # content left edge and width (in)
TOP = 1.75                   # content top (below the title)

prs = Presentation(HERE / "template_ACOD310_endterm.pptx")
BLANK = next(l for l in prs.slide_layouts if l.name == "Blank")
SECTION = next(l for l in prs.slide_layouts if l.name == "Title Only")


# --- helpers -----------------------------------------------------------------------------------------------------
def slide(title, notes):
    s = prs.slides.add_slide(BLANK)
    s.shapes.title.text = title
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, x, y, w, h, paras, size=18, color=INK, bold_first=False, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
         space=6):
    """paras: list of str or (str, dict(size, bold, color, italic))."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, p in enumerate(paras):
        t, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        r = para.add_run()
        r.text = t
        r.font.size = Pt(o.get("size", size))
        r.font.bold = o.get("bold", bold_first and i == 0)
        r.font.italic = o.get("italic", False)
        r.font.color.rgb = o.get("color", color)
        r.font.name = "Arial"
    return tb


def box(s, x, y, w, h, fill=LIGHT):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def card(s, x, y, w, h, head, lines, size=15, fill=LIGHT, head_color=MAROON):
    box(s, x, y, w, h, fill)
    text(s, x + 0.15, y + 0.12, w - 0.3, h - 0.2, [(head, {"size": size + 2, "bold": True, "color": head_color})] +
         list(lines), size=size)


def image(s, path, x, y, w=None, h=None):
    p = Path(path)
    if not p.exists():
        box(s, x, y, w or 6, h or 3)
        text(s, x, y, w or 6, h or 3, [("pending: " + p.name, {"color": GREY, "italic": True})], size=14,
             anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
        return None
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(str(p), Inches(x), Inches(y), **kw)


EQ_SCALE = 0.72      # every equation at the same type size: inches = pixels / 220 dpi * EQ_SCALE


def eq(s, name, x, y):
    from PIL import Image
    w_px, _ = Image.open(IMG / f"eq_{name}.png").size
    return image(s, IMG / f"eq_{name}.png", x, y, w=w_px / 220 * EQ_SCALE)


def strip(s, path, y, h, x=X0, w=W):
    """An image strip of height h, centred in [x, x + w]."""
    from PIL import Image
    iw, ih = Image.open(path).size
    ww = min(w, h * iw / ih)
    return image(s, path, x + (w - ww) / 2, y, w=ww)


def arrow(s, x, y, w=0.45, h=0.32):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = MAROON
    a.line.fill.background()


def drop_slide(index):
    sld = prs.slides._sldIdLst[index]
    prs.part.drop_rel(sld.rId)
    prs.slides._sldIdLst.remove(sld)


# --- 1. title and outline (the template's own slides) ------------------------------------------------------------
s1 = prs.slides[0]
s1.shapes.title.text = "Learning to Bowl Fast and Legally"
s1.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(48)
sub = s1.placeholders[1].text_frame
sub.text = "Trajectory optimisation and reinforcement learning for a simulated cricket bowler"
for t in ("Aditya Murugesh", "Supervisor: Dr Alap Kshirsagar"):
    sub.add_paragraph().text = t
for i, p in enumerate(sub.paragraphs):
    for r in p.runs:
        r.font.size = Pt(22 if i == 0 else 20)
        r.font.italic = i == 0
s1.notes_slide.notes_text_frame.text = (
    "Hello, I'm Aditya. My project asks how fast a simulated bowler can bowl while staying legal under the ICC "
    "15-degree elbow rule, landing on a good length, and coping with the timing and motor errors a real body makes. "
    "I compare two ways of finding the bowling action, an optimiser called CMA-ES and reinforcement learning with PPO, "
    "on a human-like arm and on a real humanoid robot, the Unitree G1.")
prs.slides[1].notes_slide.notes_text_frame.text = (
    "Four parts, as the course asks: the problem and what others have done; the method; the results; and what they "
    "mean, with the limits of this work. The first two are short; most of the time goes to results and analysis.")
drop_slide(2)                                   # the template's empty third slide

# --- 2. problem -------------------------------------------------------------------------------------------------
s = slide("Problem Statement",
          "A ball only counts if three things are true at once: the arm is legal, the ball pitches on a good length, "
          "and it is on line. On top of that we want speed. Real bowlers never release at exactly the same instant and "
          "their muscles are noisy, so we judge every bowler with timing error and motor noise added. The research "
          "question is therefore a trade-off, not a single top speed. The strip shows our simulated bowler: the body "
          "replays a motion capture of a real bowler; only the bowling arm is controlled.")
card(s, X0, TOP, 6.0, 3.05, "A good ball is",
     ["Legal: the elbow straightens by at most 15° (ICC law)",
      "On a good length: pitches 10.9–12.9 m away",
      "On line: within ±0.5 m of the stumps",
      ("…and we want it as fast as possible.", {"italic": True})], size=17)
card(s, X0 + 6.35, TOP, 6.08, 3.05, "Research question",
     ["How fast can a simulated bowler bowl good balls when its release timing and its muscles are imperfect?",
      "Does learning (RL) beat a pre-planned action (CMA-ES)?",
      "What do a real robot's joints and motors cost?"], size=17)
strip(s, IMG / "skeleton_strip.jpg", TOP + 3.3, 1.8)
text(s, X0, 6.95, W, 0.35, [("Our simulated bowler: body replays the captured delivery, the arm is driven by 7 motors "
                             "(110 km/h, legal, on length)", {"size": 12, "color": GREY})])

# --- 3. literature ----------------------------------------------------------------------------------------------
s = slide("Literature Review",
          "Three bodies of work. Biomechanics tells us what a legal, accurate delivery is and why timing matters: "
          "Calvin and Chowdhary & Challis showed that faster throws have smaller launch windows, and Harris & Wolpert "
          "that motor noise grows with the size of the command. Optimisation and RL give the tools: CMA-ES is a "
          "standard black-box optimiser, PPO the standard policy-gradient method, DeepMimic showed motion capture can "
          "guide RL. Robotics gives the robot model. Our gap: nobody has compared an open-loop optimised plan with a "
          "learned closed-loop policy for a legal cricket delivery under the same noise. "
          "[Check this list against your mid-term review and add anything you cited there.]")
rows = [("Area", "Work", "What we use"),
        ("Bowling legality", "ICC 15° elbow-extension law; Portus et al. (2006)", "the legality test, from joint angles"),
        ("Timing in throwing", "Calvin (1983); Chowdhary & Challis (1999)", "fast throws have narrow launch windows"),
        ("Motor noise", "Harris & Wolpert (1998)", "noise grows with the command: u(1 + σε)"),
        ("Equifinality", "Müller & Loosch (1999)", "many arm paths give the same result"),
        ("Optimisation", "Hansen & Ostermeier (2001); Ros & Hansen (2008)", "CMA-ES / separable CMA-ES"),
        ("Reinforcement learning", "Schulman et al. (2017) PPO; Peng et al. (2018) DeepMimic", "PPO; motion-capture tracking"),
        ("Constrained RL", "Ray, Achiam & Amodei (2019)", "PPO-Lagrangian for the elbow law"),
        ("Simulation / robot", "Todorov et al. (2012) MuJoCo; MuJoCo Menagerie (Unitree G1)", "simulator and robot model")]
tbl = s.shapes.add_table(len(rows), 3, Inches(X0), Inches(TOP), Inches(W), Inches(0.5 * len(rows))).table
for c, wdt in enumerate((2.7, 5.6, 4.13)):
    tbl.columns[c].width = Inches(wdt)
for r, row in enumerate(rows):
    for c, val in enumerate(row):
        cell = tbl.cell(r, c)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = MAROON if r == 0 else (LIGHT if r % 2 else RGBColor(0xFF, 0xFF, 0xFF))
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size = Pt(15)
        run.font.name = "Arial"
        run.font.bold = r == 0
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r == 0 else INK
text(s, X0, 6.45, W, 0.5, [("Gap: no comparison of a pre-planned action and a learned policy for a legal delivery "
                            "under the same noise, nor on a humanoid robot.", {"bold": True, "color": MAROON})], size=16)

# --- 4. method overview -----------------------------------------------------------------------------------------
s = slide("Methodology: Pipeline",
          "From the lab to a result in five steps. We captured a real bowler with Qualisys cameras on 1 October. The "
          "skeleton replays that motion in MuJoCo; only the bowling arm, seven motors, is controlled, from half a second "
          "before release. Step one, CMA-ES searches for the best fixed plan of torques. Step two, that plan is copied "
          "into a neural network by behaviour cloning. Step three, PPO keeps training the network: now it reacts to "
          "what the arm is doing. Finally every bowler is scored the same way: 210 deliveries, the same random timing "
          "and motor-noise draws for everyone. We run this on three arms (human-like, G1 robot, H1 robot motor limits) "
          "and on the full G1 robot body.")
steps = [("Capture", "Qualisys cameras, 1 Oct 2026: a real bowler, 4 deliveries"),
         ("Simulator", "MuJoCo: body replays the capture; 7 arm motors"),
         ("1. CMA-ES", "best fixed plan: 238 torque numbers"),
         ("2. Clone", "copy the plan into a neural network"),
         ("3. PPO", "policy reacts to the arm every 20 ms"),
         ("Test", "210 deliveries, same noise for all: motor noise 0 / 5 / 15 %")]
bw, gap = 1.82, 0.30
for i, (h, b) in enumerate(steps):
    x = X0 + i * (bw + gap)
    card(s, x, TOP + 0.1, bw, 1.85, h, [b], size=13)
    if i < len(steps) - 1:
        arrow(s, x + bw - 0.02, TOP + 0.85, w=gap + 0.04)
text(s, X0, TOP + 2.25, W, 0.4, [("Three bodies, same pipeline", {"bold": True, "color": MAROON, "size": 18})])
strip(s, IMG / "skeleton_strip.jpg", TOP + 2.75, 1.6, x=X0, w=6.1)
strip(s, IMG / "g1_strip.jpg", TOP + 2.75, 1.6, x=X0 + 6.33, w=6.1)
text(s, X0, 6.2, 6.1, 0.6, [("Captured skeleton; arm limits: human-like, G1 or H1 robot motors",
                              {"size": 13, "color": GREY})])
text(s, X0 + 6.33, 6.2, 6.1, 0.6, [("Unitree G1 humanoid: the capture retargeted onto the robot",
                                     {"size": 13, "color": GREY})])

# --- 5. maths: CMA-ES -------------------------------------------------------------------------------------------
s = slide("Step 1: CMA-ES as an Optimisation Problem",
          "This is the problem CMA-ES solves, exactly as in the code (kin_frontier.py). The decision is 238 numbers: "
          "seven motor commands at 34 knots, one every 20 ms from half a second before release. Between knots the "
          "command is linear. The plan is open loop: no state, the same torques whatever happens. We maximise release "
          "speed subject to the elbow law, a good length and line, and a timing requirement: the probability of a good "
          "ball under 4 ms release error must be at least tau, 0, a half or three quarters. Constraints are handled "
          "with a static penalty that ranks feasible first: any plan that meets every constraint scores below zero, "
          "any plan that misses one scores above 85, so a feasible plan always wins. It is neither a Lagrangian nor "
          "cutting actions. The box -1 to 1 is CMA-ES's own bound handling.")
text(s, X0, TOP - 0.05, 3.0, 0.4, [("Decision (action)", {"bold": True, "color": MAROON})], size=17)
eq(s, "cma_var", X0 + 3.0, TOP - 0.12)
text(s, X0 + 3.0, TOP + 0.5, 9.3, 0.4, ["7 motors × 34 knots (every 20 ms, −0.5 s to +0.16 s) = 238 numbers. "
                                        "Open loop: no state, the same torques every time."], size=14, color=GREY)
text(s, X0, TOP + 1.1, 3.0, 0.4, [("Problem", {"bold": True, "color": MAROON})], size=17)
eq(s, "cma_problem", X0 + 0.2, TOP + 1.55)
eq(s, "cma_P", X0 + 0.2, TOP + 2.05)
text(s, X0, TOP + 2.8, 6.0, 0.4, [("Constraint handling: static penalty, feasible first", {"bold": True,
                                                                                         "color": MAROON})], size=17)
eq(s, "cma_f1", X0 + 0.2, TOP + 3.3)
eq(s, "cma_f2", X0 + 0.2, TOP + 3.75)
eq(s, "cma_g", X0 + 0.2, TOP + 4.25)
card(s, X0 + 7.35, TOP + 2.7, 5.08, 2.7, "Optimiser settings",
     ["Separable CMA-ES, population 28, σ₀ = 0.3, 600 generations",
      "Warm start: inverse dynamics of the captured arm, and zero",
      "Feasible f ≤ 0, infeasible f ≥ 85: a legal plan always wins",
      "No release: f = 400"], size=14)

# --- 6. maths: RL -----------------------------------------------------------------------------------------------
s = slide("Steps 2–3: Reinforcement Learning as an MDP",
          "PPO solves a Markov decision process. The state, every 20 ms, is the time to the reference release, the "
          "arm's joint angles and speeds, and where the hand is relative to the shoulder. The action is the same seven "
          "motor commands, but now chosen from the state, so the policy can correct mid-swing. The reward is sparse: "
          "nothing until the delivery is scored, then 1 plus 0.5 times the speed for a good ball, minus the miss "
          "distance for a miss, and two more off if it is illegal. With the timing reward the payment is the expected "
          "value over release error. Gamma is 0.9999 because the policy decides when the episode ends: a smaller gamma "
          "rewards stalling. The episode is not fixed length. CMA-ES connects to PPO only as a warm start: the plan is "
          "cloned into the network, then PPO continues. There is no imitation term in the reward.")
rows6 = [("State", "rl_state", "every 20 ms; φ = time to the captured release"),
         ("Action", "rl_action", "the same 7 motor commands, chosen from the state"),
         ("Reward", "rl_reward", "paid once, when the delivery is scored; no ball = −12.9"),
         ("Objective", "rl_obj", "γ ≈ 1: the policy controls the episode length")]
for i, (lab, e, note) in enumerate(rows6):
    y = TOP - 0.05 + i * 0.95
    text(s, X0, y + 0.02, 1.8, 0.4, [(lab, {"bold": True, "color": MAROON})], size=17)
    pic = eq(s, e, X0 + 1.9, y)
    text(s, X0 + 1.9, y + pic.height / 914400 - 0.04, 10.4, 0.35, [note], size=13, color=GREY)
card(s, X0, TOP + 3.85, W, 1.3, "How CMA-ES gives PPO its start (warm start, no imitation reward)",
     ["CMA-ES plan x*   →   clone:   min ‖μθ(s) − u(t; x*)‖²   →   PPO from the clone (exploration std e^−3.2 ≈ 0.04)"],
     size=15)

# --- 7. results: pace vs timing ---------------------------------------------------------------------------------
s = slide("Result 1: Accuracy Costs Pace",
          "Before any learning: what can this arm do at all? For every timing skill, CMA-ES finds the fastest delivery "
          "that is still good with the required probability. With perfect timing the arm reaches about 130 km/h. A "
          "bowler with ordinary 12 ms timing who wants half his balls good gets about 68 km/h. The stars and diamonds "
          "are PPO bowlers, which sit on or near the optimiser's curve. (results/kinematic/frontier/skill_frontier.png)")
image(s, ROOT / "results/kinematic/frontier/skill_frontier.png", X0, TOP - 0.05, w=8.9)
card(s, X0 + 9.1, TOP, 3.33, 3.6, "Reading it",
     ["Each line: one timing skill (SD of the release instant)",
      "1 ms timing (near perfect): ~130 km/h",
      "12 ms timing, half good: ~68 km/h",
      "Faster balls have narrower launch windows (Calvin 1983)"], size=14)

# --- 8. results: same noise -------------------------------------------------------------------------------------
s = slide("Result 2: A Learned Policy Survives Motor Noise",
          "Now the same test for every bowler on the G1 robot: 210 deliveries, the same timing and motor-noise draws. "
          "Blue is the CMA-ES plan, grey its copy in the network, orange after PPO; dashed lines are the same recipe "
          "trained again with another random seed. Without motor noise the plan and the policy are equal. With 15 "
          "percent motor noise the plan falls from 58 to 21 percent good balls; PPO keeps 43 to 46 percent, because it "
          "sees the arm every 20 ms and corrects. The price is one or two km/h. "
          "(results/kinematic/cmaes_vs_rl/g1_cmaes_vs_rl.png, g1_a270_j4_t0.5.json)")
image(s, IMG / "g1_cvr_main.png", X0, TOP + 0.1, w=7.3)
card(s, X0 + 7.6, TOP, 4.83, 4.2, "G1, 270°, 4 ms timing, aim: half good",
     ["Good balls at 0 / 5 / 15 % motor noise:",
      "CMA-ES plan, 55 km/h:",
      ("58 / 44 / 21 %", {"bold": True}),
      "PPO, 4 seeds, 52–54 km/h:",
      ("59–62 / 58–61 / 43–46 %", {"bold": True}),
      ("A fixed plan cannot react; the policy corrects every 20 ms.", {"bold": True, "color": MAROON})], size=15)

# --- 9. experiment 1: from scratch ------------------------------------------------------------------------------
s = slide("Result 3: Does the CMA-ES Start Matter?",
          "The supervisor asked: is the two-step recipe needed, or would PPO from scratch do as well? Earlier, without "
          "noise, from-scratch PPO reached 77 km/h against 110 for the two-step bowler. Here both are scored with "
          "noise. [Numbers will be filled in from compare_cmaes_rl results of the scratch_* runs.]")
SCRATCH_READY = any((ROOT / "results/kinematic/cmaes_vs_rl").glob("scratch_*_final.json"))
image(s, ROOT / "results/kinematic/cmaes_vs_rl/scratch_vs_twostep.png", X0, TOP - 0.1, w=W)
card(s, X0, TOP + 3.55, 6.1, 1.75, "Set-up",
     ["Same simulator, reward and PPO settings; only the start differs",
      "From scratch: random network, 20M steps (also scored at 6M)",
      "Two-step: CMA-ES → clone → 4M PPO steps"], size=14)
card(s, X0 + 6.33, TOP + 3.55, 6.1, 1.75, "Result",
     [("pending: from-scratch runs training on the HPC (jobs 48005–48007)" if not SCRATCH_READY else
       "[fill in from scripts/plot_scratch_vs_twostep.py table]", {"color": MAROON, "bold": True})], size=14)

# --- 10. experiment 2: limits -----------------------------------------------------------------------------------
s = slide("Result 4: Human-like vs Robot Arm Limits",
          "The same skeleton body with three different arms: human-like muscles, the G1 robot's motors and joint ranges, "
          "and the H1 robot's. Each arm got its own CMA-ES plan and its own PPO policy, and all were scored with the "
          "same noise draws. Speed first, on the right: with the G1's motors the arm is as fast as the human-like arm, "
          "93 against 91 km/h for the fastest good ball, 67 and 67 for the half-good bowler. The H1 is slower, 85, "
          "because its shoulder can only turn at 9 radians per second. So the G1 robot's 71 km/h on the earlier slide "
          "is not its arm motors, it is its body. Noise, on the left: PPO again beats every plan. On both robot arms "
          "PPO keeps about 52 percent good balls at 15 percent motor noise, the human-like arm only 32. Careful: our "
          "noise is a percentage of each command, and the human arm's peak torques are two to three times the G1's, "
          "so 15 percent is a bigger error in newton-metres. That is a property of the noise model, and the next "
          "step is noise in absolute torque. (results/kinematic/cmaes_vs_rl/lim_{human,g1,h1}_a270.json; "
          "scripts/plot_limits_same_noise.py)")
image(s, ROOT / "results/kinematic/cmaes_vs_rl/limits_same_noise.png", X0 + 0.9, TOP - 0.1, w=10.6)
text(s, X0, TOP + 4.25, 6.1, 1.0,
     [("Speed: G1 motors ≈ human-like arm (93 vs 91 km/h); H1 slower (85): its shoulder turns at only 9 rad/s",
       {"bold": True, "color": MAROON})], size=15)
text(s, X0 + 6.33, TOP + 4.25, 6.1, 1.0,
     [("Noise: PPO keeps 51–52 % on robot arms, 32 % on the human-like arm; plans fall to 14–35 %",
       {"bold": True, "color": MAROON}),
      ("noise is % of each command; human peak torque is 2–3× the G1's", {"size": 13, "color": GREY})], size=15)

# --- 11. the robot body -----------------------------------------------------------------------------------------
s = slide("Result 5: The Full Humanoid Robot Bowls Slower",
          "With the whole G1 body, not only its arm, the fastest legal good ball is 71 km/h against about 130 for the "
          "human-sized arm on the captured body. Tripling the G1's arm motors only reaches 88 km/h, so most of the gap "
          "is the smaller body and the limited arm and waist ranges: the shoulder lifts sideways only to 129 degrees "
          "and the waist turns only 30 degrees. (docs/meeting_2026-11-27.md section 3; frontier/g1/*.json)")
rows11 = [("G1 setting", "Fastest", "Half good", "3 in 4 good"),
          ("270°, 4 ms timing", "70.9", "54.8", "48.5"),
          ("250°, 4 ms", "77.2", "54.4", "48.7"),
          ("290°, 4 ms", "67.2", "58.3", "54.9"),
          ("270°, 12 ms timing", "70.9", "47.0", "44.1"),
          ("arm motors ×3", "88.2", "57.5", "53.1")]
tbl = s.shapes.add_table(len(rows11), 4, Inches(X0), Inches(TOP), Inches(7.0), Inches(0.45 * len(rows11))).table
for c, wdt in enumerate((2.9, 1.3, 1.4, 1.4)):
    tbl.columns[c].width = Inches(wdt)
for r, row in enumerate(rows11):
    for c, val in enumerate(row):
        cell = tbl.cell(r, c)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = MAROON if r == 0 else (LIGHT if r % 2 else RGBColor(0xFF, 0xFF, 0xFF))
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size = Pt(15)
        run.font.name = "Arial"
        run.font.bold = r == 0
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r == 0 else INK
        if c:
            cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text(s, X0, TOP + 2.8, 7.0, 0.4, ["km/h; every ball legal (elbow ≤ 15°). CMA-ES optimum."], size=13, color=GREY)
card(s, X0 + 7.35, TOP, 5.08, 2.9, "Why slower",
     ["Human-sized arm: ~130 km/h; G1: 71 km/h",
      "Motors ×3 only reach 88 km/h",
      "Shoulder lifts sideways to 129° only",
      "Waist turns only ±30°: no full arm circle"], size=15)
strip(s, IMG / "g1_strip.jpg", TOP + 3.3, 1.9)

# --- 12. whole-body G1 ------------------------------------------------------------------------------------------
s = slide("Result 6: Can the Physical Robot Stay on Its Feet?",
          "Everything so far replays the body. Here the whole G1 is physical: gravity, floor contact, its own servos. "
          "With servos alone it falls within half a second. A tracking controller trained with PPO (DeepMimic style) "
          "adds small corrections to every joint every 20 ms, and carries the robot through the run-up, bound, landing, "
          "release and follow-through without falling. The price: the hand reaches about 33 to 37 km/h at release "
          "against 50 in the reference. There is no ball in this version yet. "
          "Final numbers at the end of training (70 to 95 million steps): the best controller completes the delivery from "
          "18 of 21 start points, against 16 at 25 million steps; from the start 0.94 s before release its joints stay "
          "within about 8 degrees of the reference. Starting from the clip's very first frame it still falls, because "
          "of a retarget glitch in the first 40 ms. (results/kinematic/g1/track_summary.png, track_starts_*.json)")
image(s, ROOT / "results/kinematic/g1/track_summary.png", X0, TOP - 0.05, w=7.4)
card(s, X0 + 7.65, TOP, 4.78, 3.1, "Physical G1",
     ["Servos alone: falls within 0.15–0.45 s",
      "PPO tracking: completes the whole delivery from 14–18 of 21 start points",
      "Best run: joints within ~8° of the reference",
      "Hand 33–37 vs 50 km/h (25M steps): balance costs arm speed"], size=14)
strip(s, IMG / "g1track_strip.jpg", 5.0, 1.95)

# --- 13. analysis -----------------------------------------------------------------------------------------------
s = slide("Analysis",
          "Four take-aways. First, accuracy and speed trade off, and the trade-off is physics: faster balls have "
          "narrower launch windows. Second, once motor noise is added, a policy that watches the arm beats any fixed "
          "plan, by about two to one at 15 percent noise. Third, the two methods are complementary: CMA-ES finds the "
          "fast region, PPO makes it robust. Fourth, a real humanoid robot bowls about half as fast as the human-sized "
          "arm. Its arm motors are not the problem: on the human body they bowl as fast as a human-like arm. Its body is.")
items = [("Speed vs accuracy is physics", "faster deliveries have narrower launch windows; the optimiser's frontier "
                                          "bounds every learned bowler"),
         ("Feedback beats planning under noise", "at 15 % motor noise the PPO policy keeps ~2× the good balls of the "
                                                 "best fixed plan, for 1–2 km/h"),
         ("CMA-ES and PPO are complementary", "CMA-ES finds the fast region; PPO makes it robust "
                                              "[+ from-scratch result]"),
         ("The robot body is the bottleneck", "on the human body the G1's arm motors bowl as fast as a human-like arm "
                                              "(93 vs 91 km/h); the whole G1 only 71: its size and joint ranges")]
for i, (h, b) in enumerate(items):
    x = X0 + (i % 2) * 6.3
    y = TOP + (i // 2) * 2.45
    card(s, x, y, 6.1, 2.2, h, [b], size=19)

# --- 14. limitations --------------------------------------------------------------------------------------------
s = slide("Limitations",
          "Be honest about what this does not show. One bowler, four deliveries. In the bowling results the body "
          "replays the capture and only the arm obeys physics. The ball has drag but no swing or seam. CMA-ES results "
          "are lower bounds on what the arm can do. The G1 retarget is approximate. The noise model is one simple form. "
          "Everything is in simulation.")
lims = [("One bowler", "4 captured deliveries from one person; legs unmeasured after −0.6 s"),
        ("Replayed body", "only the arm obeys physics in the bowling results; the physical G1 has no ball yet"),
        ("Simple ball", "air drag only: no swing, seam or spin"),
        ("Search is not proof", "CMA-ES optima are 'at least this fast', not the true maximum"),
        ("Approximate robot", "G1 retarget: torso ~21° off at release; robot motion does not look human"),
        ("Simulation only", "noise models (timing, motor) are simple; no hardware test")]
for i, (h, b) in enumerate(lims):
    x = X0 + (i % 3) * 4.2
    y = TOP + (i // 3) * 2.45
    card(s, x, y, 4.0, 2.2, h, [b], size=17)

# --- 15. conclusion ---------------------------------------------------------------------------------------------
s = slide("Conclusion and Future Work",
          "To sum up: we built a legal-delivery bowling simulator from motion capture, mapped the speed-accuracy "
          "frontier, showed that a learned policy keeps its accuracy under motor noise where a fixed plan does not, "
          "and put the problem on a real humanoid robot. Next: put the ball on the physical G1, constrained RL for the "
          "elbow law on the robot, and more bowlers. Thank you.")
card(s, X0, TOP, 6.1, 3.9, "What we showed",
     ["A legal-delivery simulator built from motion capture",
      "The speed–accuracy frontier of the arm (CMA-ES)",
      "Under motor noise, PPO keeps ~2× the good balls of a plan",
      "A humanoid robot bowls ~71 km/h; the physical G1 completes the delivery"], size=18)
card(s, X0 + 6.33, TOP, 6.1, 3.9, "Next",
     ["Ball and bowling reward on the physical G1",
      "PPO-Lagrangian for the elbow law on the robot",
      "More bowlers; measured legs through the stride",
      "GPU training (MJX) to scale up"], size=18)
text(s, X0, 6.0, W, 0.6, [("Thank you. Questions?", {"bold": True, "color": MAROON, "size": 26})],
     align=PP_ALIGN.CENTER)

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
