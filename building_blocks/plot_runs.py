"""Chart: distinct spec-meeting circuits found vs circuits built (every run), and the average outcome shares, for
random building against the PPO agent. Reads the result files chosen by RANDOM_PAT and PPO_PAT in OUT_DIR.
Usage: [SPEC=48to5] python plot_runs.py [out.png]"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import env

ORANGE, BLUE, INK, GRID = "#E8622C", "#2E7BE0", "#222222", "#E4E4E4"
RANDOM_PAT = os.environ.get("RANDOM_PAT", "results_random*_seed*.json")   # which result files to plot
PPO_PAT = os.environ.get("PPO_PAT", "results_ppo*_seed*.json")
groups = {"Random building": (ORANGE, sorted(glob.glob(os.path.join(env.OUT_DIR, RANDOM_PAT)))),
          "RL agent (PPO)": (BLUE, sorted(glob.glob(os.path.join(env.OUT_DIR, PPO_PAT))))}
spec = f"{env.VIN:g} V → {env.VOUT:g} V"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), facecolor="white", gridspec_kw={"wspace": 0.25})
shares, budget = {}, None
for label, (color, files) in groups.items():
    runs = [json.load(open(f)) for f in files]
    budget = runs[0]["budget"]
    for k, r in enumerate(runs):
        x = [0] + r["curve"] + [r["budget"]]
        y = list(range(len(r["curve"]) + 1)) + [len(r["curve"])]
        ax1.step(x, y, where="post", color=color, lw=2, label=label if k == 0 else None)
    tot = sum(sum(r["outcomes"].values()) for r in runs)
    o = {k: sum(r["outcomes"].get(k, 0) for r in runs) / tot for k in
         ("meets spec", "dangling", "short/open", "not a converter", "misses spec")}
    shares[label] = [100 * o["meets spec"], 100 * (o["dangling"] + o["short/open"]),
                     100 * (o["not a converter"] + o["misses spec"])]
n = {label: len(files) for label, (_, files) in groups.items()}
ax1.set_title(f"Different {spec} circuits found ({n['Random building']} random runs, {n['RL agent (PPO)']} RL runs)",
              loc="left", color=INK)
ax1.set_xlabel("Circuits built"); ax1.set_ylabel("Different circuits meeting the spec")
ax1.legend(frameon=False, loc=os.environ.get("LEGEND", "upper left"))
cats = ["Meet the spec", "Dangling or short", "Not a converter /\nwrong ratio"]
w = 0.36
for i, (label, (color, _)) in enumerate(groups.items()):
    xs = np.arange(3) + (i - 0.5) * w
    bars = ax2.bar(xs, shares[label], w, color=color, label=label)
    for b, v in zip(bars, shares[label]):
        txt = f"{v:.1f}%" if v == 0 or v >= 0.05 else "<0.1%"
        ax2.text(b.get_x() + b.get_width() / 2, v + 1, txt, ha="center", va="bottom", fontsize=11, color=INK)
ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(cats)
ax2.set_ylabel("Share of circuits built (%)"); ax2.set_ylim(0, 110)
ax2.set_title("What the built circuits turn out to be (average over the runs)", loc="left", color=INK)
ax2.legend(frameon=False)
for ax in (ax1, ax2):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(env.OUT_DIR, "rl_vs_random.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out, {k: [round(v, 1) for v in s] for k, s in shares.items()})
