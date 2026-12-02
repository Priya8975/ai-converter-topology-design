"""What does the agent actually build? For each run: share of built working circuits that are quadratic bucks
(M = D^2 or (1-D)^2), visit-weighted mean LTspice efficiency of the built working circuits, and the best circuit
found. LTspice results come from closed_loop.simulate (cached).
Usage: SPEC=48to5 python analyze_build.py discflat discloop loop40 loop40low   (tags of results_ppo_<tag>_seed*.json)"""
import glob
import json
import os
import sys

import numpy as np

import env
import checker_general
import closed_loop as cl

QUAD = ("D**2", "(D - 1)**2")
_fam = {}


def family(key, c):
    if key not in _fam:
        circ = {"switches": [tuple(s) for s in c["switches"]], "passives": [tuple(p) for p in c["passives"]],
                "load": tuple(c["load"])}
        checker_general.D_TEST = list(env.D_GRID)
        _fam[key] = str(checker_general.fit_M(checker_general.analyse(circ)["M_values"]))
    return _fam[key]


def main():
    for tag in sys.argv[1:]:
        files = sorted(glob.glob(os.path.join(env.OUT_DIR, f"results_ppo_{tag}_seed*.json")))
        print(f"\n== {tag} ({len(files)} runs)")
        shares, means, bests = [], [], []
        for f in files:
            r = json.load(open(f))
            tot = q = 0
            eff_sum = eff_n = 0.0
            best = (0.0, None)
            for key, v in r["found"].items():
                res = v.get("ltspice") or cl.simulate(eval(key), v["circuit"], v["D"])
                fam = family(key, v["circuit"])
                tot += v["visits"]
                if fam in QUAD:
                    q += v["visits"]
                if res.get("ok"):
                    eff_sum += res["eff"] * v["visits"]; eff_n += v["visits"]
                    if res["eff"] > best[0]:
                        best = (res["eff"], fam)
            share = 100 * q / tot if tot else 0
            mean = 100 * eff_sum / eff_n if eff_n else 0
            shares.append(share); means.append(mean); bests.append(best[0])
            print(f"  seed {r['seed']}: {len(r['found']):3d} distinct, {tot:6d} working built; quadratic bucks {share:5.1f}% "
                  f"of built; mean eff of built {mean:5.1f}%; best {100*best[0]:.1f}% ({best[1]})")
        if files:
            print(f"  -> quadratic-buck share {min(shares):.1f}-{max(shares):.1f}%, mean eff {min(means):.1f}-{max(means):.1f}%, "
                  f"best {100*min(bests):.1f}-{100*max(bests):.1f}%")


if __name__ == "__main__":
    main()
