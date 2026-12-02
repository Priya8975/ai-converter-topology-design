"""Exhaustive enumeration of a bag of parts, independent of the search.

For one bag (nS two-way switches, nL inductors, nC capacitors, plus the source and the load with its output
capacitor) every wiring is generated exactly as in env.py (restricted-growth node labels, no part with two ends on
one node, up to MAX_INTERNAL internal nodes). Each wiring is classified by the physics checker (dangling / short or
open / not a converter / converter) and the converters are grouped by the closed form of M(D), fitted on a 9-point
duty-cycle grid. With GT_SPEC set, the wirings and distinct circuits that meet that specification are counted too,
with the same test as the search; this gives the complete answer against which a search is graded.
Bags larger than LIMIT wirings are sampled (SAMPLE random wirings).
Usage:  python enumerate_bag.py count S,L,C [S,L,C ...]     exact number of wirings (dynamic programming)
        python enumerate_bag.py run   S,L,C [S,L,C ...]     enumerate or sample -> results/enumeration/<S>S<L>L<C>C.json
        GT_SPEC=48to5 LIMIT=2000000000 python enumerate_bag.py run 2,2,1      the complete answer for 48 V to 5 V
Options: CHECKER=extended (capacitor loops allowed; files end in _extended.json), LIMIT, SAMPLE, MAX_INTERNAL.
"""
import json
import os
import sys
import time
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # tiny matrices in several processes: one BLAS thread each
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("CHECKER") == "extended":
    import checker_extended as checker
    SUFFIX = "_extended"
else:
    import checker_general as checker
    SUFFIX = ""
import checker_general

OUT_DIR = os.path.join(HERE, "results", "enumeration")
os.makedirs(OUT_DIR, exist_ok=True)
MAX_INTERNAL = int(os.environ.get("MAX_INTERNAL", "6"))
LIMIT = int(os.environ.get("LIMIT", "250000000"))        # enumerate up to this many wirings, else sample
SAMPLE = int(os.environ.get("SAMPLE", "2000000"))
D_GRID = [round(0.1 * k, 1) for k in range(1, 10)]       # 9 points: enough for fit_M's degree-3 rationals
NL = 2 + MAX_INTERNAL


class Bag:
    """The parts bag as a terminal list, with env.py's building rules."""

    def __init__(self, nS, nL, nC):
        self.nS, self.nL, self.nC = nS, nL, nC
        parts = [("S", 3)] * nS + [("L", 2)] * nL + [("C", 2)] * nC + [("load", 2)]
        self.slices, pos = [], 0
        for kind, n in parts:
            self.slices.append((kind, pos, pos + n)); pos += n
        self.NT = pos
        self.part_of = [i for i, (_, a, b) in enumerate(self.slices) for _ in range(a, b)]
        self.name = f"{nS}S{nL}L{nC}C"

    def valid(self, assign):
        i = len(assign)
        k = max([x - 1 for x in assign if x >= 2], default=0)
        lo = self.slices[self.part_of[i]][1]
        return [x for x in range(0, 2 + min(k + 1, MAX_INTERNAL)) if not any(assign[j] == x for j in range(lo, i))]

    def build(self, assign):
        nm = lambda x: "0" if x == 0 else "vin" if x == 1 else f"n{x - 2}"
        c = {"switches": [], "passives": [], "load": None}
        for kind, lo, hi in self.slices:
            t = tuple(nm(x) for x in assign[lo:hi])
            if kind == "S":
                c["switches"].append(t)
            elif kind == "load":
                c["load"] = t
            else:
                c["passives"].append((kind, *t))
        return c

    def count(self):
        slices, NT = self.slices, self.NT
        starts = {lo for _, lo, _ in slices}

        @lru_cache(maxsize=None)
        def rec(i, k, used):
            if i == NT:
                return 1
            if i in starts:
                used = frozenset()
            return sum(rec(i + 1, max(k, x - 1) if x >= 2 else k, used | {x})
                       for x in range(0, 2 + min(k + 1, MAX_INTERNAL)) if x not in used)
        return rec(0, 0, frozenset())


def classify(bag, assign):
    """-> (class, M tuple or None). Same classes as env.evaluate, without a specification."""
    k = max([x - 1 for x in assign if x >= 2], default=0)
    cnt = np.bincount(assign, minlength=NL)
    if any(cnt[j] < 2 for j in range(2, 2 + k)):
        return "dangling", None
    checker.D_TEST = list(D_GRID)
    try:
        r = checker.analyse(bag.build(assign))
    except np.linalg.LinAlgError:
        return "short/open", None
    if not r["works"]:
        return ("short/open" if r.get("stage") == 4 else "not a converter"), None
    return "converter", tuple(round(float(r["M_values"][d]), 10) for d in D_GRID)   # fit_M needs < 1e-8 residuals


_BAG, _ENV = None, None
GT_SPEC = os.environ.get("GT_SPEC")              # e.g. 48to5: also count the wirings that meet that specification


def _init(spec):
    global _BAG, _ENV
    _BAG = Bag(*spec)
    if GT_SPEC:
        os.environ["SPEC"] = GT_SPEC
        import env
        kinds = [k for k, _ in env.PARTS]
        assert kinds == ["S"] * spec[0] + ["L"] * spec[1] + ["C"] * spec[2] + ["load"], (kinds, spec)
        assert env.NL == NL
        _ENV = env


def _gt(a, entry):
    """Complete answer for GT_SPEC: env.evaluate decides "meets spec" exactly as in the search (its own D grid,
    interpolation and verification); the canonical key counts distinct circuits. entry = [wirings, set of keys]."""
    cls, info = _ENV.evaluate(list(a))
    if len(_ENV._cache) > 50000:
        _ENV._cache.clear()
    if cls == "meets spec":
        entry[0] += 1
        entry[1].add(str(info["key"]))


def _enum_prefix(prefix):
    bag = _BAG
    counts, fam, gt = Counter(), Counter(), {}
    a = list(prefix)

    def rec():
        if len(a) == bag.NT:
            cls, M = classify(bag, a)
            counts[cls] += 1
            if M is not None:
                fam[M] += 1
                if _ENV is not None:
                    _gt(a, gt.setdefault(M, [0, set()]))
            return
        for x in bag.valid(a):
            a.append(x); rec(); a.pop()
    rec()
    return counts, fam, gt


def _sample(args):
    seed, n = args
    bag = _BAG
    rng = np.random.default_rng(seed)
    counts, fam, gt = Counter(), Counter(), {}
    for _ in range(n):
        a = []
        while len(a) < bag.NT:
            v = bag.valid(a); a.append(int(v[rng.integers(len(v))]))
        cls, M = classify(bag, a)
        counts[cls] += 1
        if M is not None:
            fam[M] += 1
            if _ENV is not None:
                _gt(a, gt.setdefault(M, [0, set()]))
    return counts, fam, gt


def prefixes(bag, depth):
    out, a = [], []

    def rec():
        if len(a) == depth:
            out.append(tuple(a)); return
        for x in bag.valid(a):
            a.append(x); rec(); a.pop()
    rec()
    return out


def run(spec):
    bag = Bag(*spec)
    total = bag.count()
    sampled = total > LIMIT
    t0 = time.time()
    with Pool(initializer=_init, initargs=(spec,)) as pool:
        if sampled:
            jobs = 8
            parts = pool.map(_sample, [(s, SAMPLE // jobs) for s in range(jobs)])
        else:
            depth = 4 if bag.NT >= 10 else 3
            parts = pool.map(_enum_prefix, prefixes(bag, depth), chunksize=1)
    counts, fam, gt = Counter(), Counter(), {}
    for c, f, g in parts:
        counts.update(c); fam.update(f)
        for M, (n, keys) in g.items():
            e = gt.setdefault(M, [0, set()]); e[0] += n; e[1] |= keys
    # group the M vectors into families by their closed form
    families = {}
    for M, n in fam.items():
        form = checker_general.fit_M({d: m for d, m in zip(D_GRID, M)})
        key = str(form) if form is not None else "numeric " + ",".join(f"{m:.3g}" for m in M)
        e = families.setdefault(key, {"wirings": 0, "M_vectors": 0, "M": list(M)})
        e["wirings"] += n; e["M_vectors"] += 1
        e["min_abs"] = min(e.get("min_abs", 9e9), min(abs(m) for m in M))
        e["max_abs"] = max(e.get("max_abs", 0), max(abs(m) for m in M))
        if M in gt:
            e["meets_spec_wirings"] = e.get("meets_spec_wirings", 0) + gt[M][0]
            e["meets_spec_circuits"] = e.get("meets_spec_circuits", 0) + len(gt[M][1])
    res = {"bag": list(spec), "name": bag.name, "terminals": bag.NT, "max_internal": MAX_INTERNAL,
           "checker": "checker_extended" if SUFFIX else "checker_general", "wirings_total": total, "sampled": sampled,
           "wirings_checked": sum(counts.values()), "outcomes": dict(counts), "D_grid": D_GRID,
           "families": dict(sorted(families.items(), key=lambda kv: -kv[1]["wirings"])),
           "seconds": round(time.time() - t0, 1)}
    if GT_SPEC:
        res["ground_truth"] = {"spec": GT_SPEC, "wirings_meeting_spec": sum(v[0] for v in gt.values()),
                               "distinct_circuits": len(set().union(*[v[1] for v in gt.values()])) if gt else 0}
        print(f"    ground truth {GT_SPEC}: {res['ground_truth']['wirings_meeting_spec']:,} wirings meet the spec, "
              f"{res['ground_truth']['distinct_circuits']:,} distinct circuits", flush=True)
    tag = ("" if MAX_INTERNAL == 6 else f"_mi{MAX_INTERNAL}") + (f"_gt{GT_SPEC}" if GT_SPEC else "") + SUFFIX
    path = os.path.join(OUT_DIR, bag.name + tag + ".json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"{bag.name:<8} {bag.NT:>2} terminals  {total:>14,} wirings  {'sampled ' + str(sum(counts.values())) if sampled else 'all'}"
          f"  converters {counts.get('converter', 0):,}  families {len(families)}  ({res['seconds']} s)", flush=True)
    for k, e in list(res["families"].items())[:12]:
        print(f"    {k:<32} wirings {e['wirings']:>9,}   |M| {e['min_abs']:.3g} .. {e['max_abs']:.3g}")
    return res


def main():
    mode, specs = sys.argv[1], [tuple(int(x) for x in s.split(",")) for s in sys.argv[2:]]
    if mode == "count":
        for spec in specs:
            b = Bag(*spec); print(f"{b.name:<8} {b.NT:>2} terminals  {b.count():>16,} wirings")
    else:
        for spec in specs:
            run(spec)


if __name__ == "__main__":
    main()
