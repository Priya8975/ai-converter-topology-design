"""Count circuits by function: remove idle parts, then count the distinct reduced circuits.

A part is idle if deleting it leaves a working converter with the same M(D) on the duty-cycle grid. Parts are removed
one at a time until nothing more can go, so an idle pair that can only be removed together (an inductor and a
capacitor in series) stays; the count is therefore an upper bound. The canonical form of the reduced circuit is its
function key: wirings that differ only in where idle parts hang get the same key.
Usage: python reduce_idle.py 12to24 | 48to5 | 48to1 | 12to24_extended   (several allowed)
       -> results/functional/functional_<set>.json
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import checker_general
import checker_extended

RES = os.path.join(HERE, "results")
os.makedirs(os.path.join(RES, "functional"), exist_ok=True)
GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SETS = {
    "12to24": ("checker_general", [os.path.join(RES, "12to24", "ground_truth.json")], "meeting_spec"),
    "12to24_extended": ("checker_extended", [os.path.join(RES, "12to24", "ground_truth_extended.json")], "meeting_spec"),
    "48to5": ("checker_general", sorted(glob.glob(os.path.join(RES, "48to5", "results_ppo_explore_seed*.json"))
                            + glob.glob(os.path.join(RES, "48to5", "results_ppo_ent10_seed*.json"))), "found"),
    "48to1": ("checker_general", sorted(glob.glob(os.path.join(RES, "48to1", "results_ppo_disc_seed*.json"))), "found"),
}


def signature(chk, c):
    """(M vector, average inductor currents by inductor identity) or None if the circuit does not work."""
    chk.D_TEST = list(GRID)
    try:
        r = chk.analyse(c)
    except np.linalg.LinAlgError:
        return None
    if not r["works"]:
        return None
    return tuple(round(r["M_values"][d], 6) for d in GRID)


def reduce_idle(chk, c):
    """Delete parts whose removal keeps the circuit working with the same M(D); repeat until none."""
    sig = signature(chk, c)
    assert sig is not None, "the circuit must work to begin with"
    c = {"switches": list(c["switches"]), "passives": list(c["passives"]), "load": c["load"]}
    removed = []
    changed = True
    while changed:
        changed = False
        for kind, lst in (("passives", c["passives"]), ("switches", c["switches"])):
            for i, part in enumerate(lst):
                trial = {**c, kind: lst[:i] + lst[i + 1:]}
                if (kind == "switches" and not trial["switches"]) or not any(p[0] == "L" for p in trial["passives"]) \
                        and not trial["passives"]:
                    continue
                if signature(chk, trial) == sig:
                    removed.append(part); lst.pop(i); changed = True
                    break
            if changed:
                break
    return c, removed


def load_set(name):
    chk_name, files, key = SETS[name]
    chk = checker_extended if chk_name == "checker_extended" else checker_general
    circuits = {}
    for f in files:
        d = json.load(open(f))
        for k, v in d[key].items():
            circuits.setdefault(k, v["circuit"])
    return chk, circuits


def main():
    for name in sys.argv[1:] or ["12to24", "48to5"]:
        chk, circuits = load_set(name)
        fam = {}
        for k, c in circuits.items():
            red, removed = reduce_idle(chk, c)
            chk.D_TEST = list(GRID)
            r = chk.analyse(red)
            form = str(checker_general.fit_M(r["M_values"]))
            e = fam.setdefault(form, {"circuits": 0, "functional": set(), "parts_removed": 0})
            e["circuits"] += 1
            e["functional"].add(str(checker_general.canonical(red)))
            e["parts_removed"] += len(removed)
        tot_c = sum(e["circuits"] for e in fam.values())
        tot_f = len(set().union(*[e["functional"] for e in fam.values()]))
        print(f"\n{name}: {tot_c} distinct circuits -> {tot_f} functional circuits (idle parts removed)")
        print(f"  {'M(D)':<22}{'circuits':>9}{'functional':>11}   idle parts removed per circuit")
        for form, e in sorted(fam.items(), key=lambda kv: -kv[1]["circuits"]):
            print(f"  {form:<22}{e['circuits']:>9}{len(e['functional']):>11}   {e['parts_removed'] / e['circuits']:.2f}")
        out = {form: {"circuits": e["circuits"], "functional": len(e["functional"]),
                      "mean_idle_parts": round(e["parts_removed"] / e["circuits"], 2)} for form, e in fam.items()}
        json.dump({"set": name, "distinct_circuits": tot_c, "functional_circuits": tot_f, "families": out},
                  open(os.path.join(RES, "functional", f"functional_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
