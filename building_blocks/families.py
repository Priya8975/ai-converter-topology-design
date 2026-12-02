"""Per run and per group of runs: distinct circuits that meet the specification and the closed forms of M(D) found.
Usage: SPEC=48to5 python families.py "results_ppo_ent10_seed*.json" "results_ppo_disc_seed*.json" ...
"""
import glob
import json
import os
import sys
from collections import Counter

import env
import checker_general

_fam = {}


def family(key, c):
    if key not in _fam:
        circ = {"switches": [tuple(s) for s in c["switches"]], "passives": [tuple(p) for p in c["passives"]],
                "load": tuple(c["load"])}
        checker_general.D_TEST = list(env.D_GRID)
        _fam[key] = str(checker_general.fit_M(checker_general.analyse(circ)["M_values"]))
    return _fam[key]


def main():
    groups = {}
    for pat in sys.argv[1:]:
        for f in sorted(glob.glob(os.path.join(env.OUT_DIR, pat))):
            g = os.path.basename(f).rsplit("_seed", 1)[0]
            groups.setdefault(g, []).append(json.load(open(f)))
    for g, runs in groups.items():
        union = {}
        print(f"\n== {g} ({len(runs)} runs)")
        for r in runs:
            fams = Counter(family(k, v["circuit"]) for k, v in r["found"].items())
            union.update({k: v["circuit"] for k, v in r["found"].items()})
            print(f"  seed {r['seed']}: {len(r['found']):3d} distinct, close {r.get('distinct_close', '-')}, "
                  f"meets {r['outcomes'].get('meets spec', 0):6d}; families: {dict(fams)}")
        fams = Counter(family(k, c) for k, c in union.items())
        print(f"  union: {len(union)} distinct; families: {dict(fams)}")


if __name__ == "__main__":
    main()
