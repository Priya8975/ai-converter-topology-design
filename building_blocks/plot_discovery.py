"""Chart: distinct spec-meeting circuits found vs circuits built, for groups of runs (baseline vs discovery fixes).
Usage: [SPEC=48to5] python plot_discovery.py out.png "label=results_ppo_ent10_seed*.json" "label=results_ppo_disc_seed*.json" ..."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import env

COLORS = ["#9A9A9A", "#E8622C", "#2E7BE0", "#1BAF7A"]
INK, GRID = "#222222", "#E4E4E4"
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor="white")
for k, arg in enumerate(sys.argv[2:]):
    label, pat = arg.split("=", 1)
    files = sorted(glob.glob(os.path.join(env.OUT_DIR, pat)))
    for j, f in enumerate(files):
        r = json.load(open(f))
        x = [0] + r["curve"] + [r["budget"]]
        y = list(range(len(r["curve"]) + 1)) + [len(r["curve"])]
        ax.step(x, y, where="post", color=COLORS[k % len(COLORS)], lw=2,
                label=f"{label} ({len(files)} runs)" if j == 0 else None)
ax.set_xlabel("Circuits built"); ax.set_ylabel("Different circuits meeting the spec")
ax.set_title(f"{env.VIN:g} V → {env.VOUT:g} V: circuits found by the RL agent", loc="left", color=INK)
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.615)); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for sd in ("top", "right"):
    ax.spines[sd].set_visible(False)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
