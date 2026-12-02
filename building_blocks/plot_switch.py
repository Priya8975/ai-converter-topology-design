"""Chart: share of the agent's built working circuits that are quadratic bucks (M = D^2 or (1-D)^2), as a running
average over the run, for one seed under several settings. Shows whether the agent switches to the better family.
Usage: SPEC=48to5 python plot_switch.py out.png SEED "label=tag" "label=tag" ..."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import env
import checker_general

QUAD = ("D**2", "(D - 1)**2")
COLORS = ["#9A9A9A", "#E8622C", "#1BAF7A", "#2E7BE0"]
INK, GRID = "#222222", "#E4E4E4"
_fam = {}


def family(key, c):
    if key not in _fam:
        circ = {"switches": [tuple(s) for s in c["switches"]], "passives": [tuple(p) for p in c["passives"]],
                "load": tuple(c["load"])}
        checker_general.D_TEST = list(env.D_GRID)
        _fam[key] = str(checker_general.fit_M(checker_general.analyse(circ)["M_values"]))
    return _fam[key]


out, seed = sys.argv[1], int(sys.argv[2])
fig, ax = plt.subplots(figsize=(8.5, 4.9), facecolor="white")
for k, arg in enumerate(sys.argv[3:]):
    label, tag = arg.split("=", 1)
    f = os.path.join(env.OUT_DIR, f"results_ppo_{tag}_seed{seed}.json")
    r = json.load(open(f))
    by_index = {v["index"]: family(key, v["circuit"]) in QUAD for key, v in r["found"].items()}
    n = np.array([h[0] for h in r["hits"]]); q = np.array([by_index[h[1]] for h in r["hits"]], dtype=float)
    w = 2000
    if len(q) >= w:
        roll = 100 * np.convolve(q, np.ones(w) / w, mode="valid")
        ax.plot(n[w - 1:], roll, color=COLORS[k % len(COLORS)], lw=2.2, label=label)
ax.set_xlabel("Circuits built"); ax.set_ylabel("Share of built working circuits that are\nquadratic bucks (%), running average")
ax.set_title(f"{env.VIN:g} V \u2192 {env.VOUT:g} V, the same seed under three rewards", loc="left", color=INK)
ax.set_ylim(0, 100)
ax.legend(frameon=False, loc="center left"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for sd in ("top", "right"):
    ax.spines[sd].set_visible(False)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
