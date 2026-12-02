"""Step-by-step building of a converter from loose parts for a specification (after Dong et al., IEEE TPEL 2023).

Bag of parts (fixed per specification, see SPECS): two-way (SPDT) switches (a MOSFET with its synchronous partner:
common -> throw_D for D*T, -> throw_Dp for (1-D)*T; all switches share one drive, but each switch's throws are
assigned freely, so a switch may run in phase or in anti-phase), inductors and capacitors, plus the source (vin, 0)
and the load (a resistor with an output capacitor).
A circuit is the node of every part terminal. Terminals are filled one by one (state = the connections made so far,
action = the node for the next terminal). Nodes: 0 (ground), vin, and internal nodes numbered in order of first use,
so that renaming never gives a duplicate.

Specification (environment variable SPEC, default 12to24): Vin -> Vout, reachable with a duty cycle inside D_RANGE.
The agent assigns both load ends, so it must also get the output polarity right.
Physics check: checker.analyse (both switch positions: no short, no open inductor; volt-second and charge balance
give M(D)), evaluated on a duty-cycle grid. CHECKER=extended uses the checker that allows capacitor loops.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("CHECKER") == "extended":      # capacitor loops allowed
    import checker_extended as checker
else:
    import checker_general as checker

SPECS = {
    # one switch, 12 V -> 24 V
    "12to24": dict(VIN=12.0, VOUT=24.0, D_RANGE=(0.10, 0.90), MAX_INTERNAL=5,
                   PARTS=[("S", 3), ("L", 2), ("L", 2), ("C", 2), ("load", 2)]),
    # 48 V -> 5 V without narrow pulses (0.2 <= D <= 0.8), so one switch cannot do it
    "48to5": dict(VIN=48.0, VOUT=5.0, D_RANGE=(0.20, 0.80), MAX_INTERNAL=6,
                  PARTS=[("S", 3), ("S", 3), ("L", 2), ("L", 2), ("C", 2), ("load", 2)]),
    # direct 48 V -> 1 V (M = 0.0208), same parts and duty-cycle limits as 48to5
    "48to1": dict(VIN=48.0, VOUT=1.0, D_RANGE=(0.20, 0.80), MAX_INTERNAL=6,
                  PARTS=[("S", 3), ("S", 3), ("L", 2), ("L", 2), ("C", 2), ("load", 2)]),
    # bags for the extended checker (capacitor loops): the bag of the hybrid switched-capacitor buck converter
    # (2 S, 1 L, 2 C: D/2 at D = 0.21 for 48 -> 5), a larger bag with room for a switched-capacitor stage plus a
    # buck, and the same for 48 -> 1
    "48to5_h": dict(VIN=48.0, VOUT=5.0, D_RANGE=(0.20, 0.80), MAX_INTERNAL=6,
                    PARTS=[("S", 3), ("S", 3), ("L", 2), ("C", 2), ("C", 2), ("load", 2)]),
    "48to5_x": dict(VIN=48.0, VOUT=5.0, D_RANGE=(0.20, 0.80), MAX_INTERNAL=7,
                    PARTS=[("S", 3), ("S", 3), ("S", 3), ("L", 2), ("L", 2), ("C", 2), ("C", 2), ("load", 2)]),
    "48to1_x": dict(VIN=48.0, VOUT=1.0, D_RANGE=(0.20, 0.80), MAX_INTERNAL=7,
                    PARTS=[("S", 3), ("S", 3), ("S", 3), ("S", 3), ("L", 2), ("L", 2), ("C", 2), ("C", 2), ("load", 2)]),
}
SPEC = os.environ.get("SPEC", "12to24")
CFG = SPECS[SPEC]
OUT_DIR = os.path.join(HERE, "results", SPEC)
os.makedirs(OUT_DIR, exist_ok=True)

VIN, VOUT = CFG["VIN"], CFG["VOUT"]
M_TARGET = VOUT / VIN
D_GRID = np.round(np.arange(CFG["D_RANGE"][0], CFG["D_RANGE"][1] + 0.001, 0.05), 3)
PARTS = CFG["PARTS"]
SLICES, pos = [], 0
for kind, n in PARTS:
    SLICES.append((kind, pos, pos + n))
    pos += n
NT = pos                                   # number of terminals
MAX_INTERNAL = CFG["MAX_INTERNAL"]
NL = 2 + MAX_INTERNAL                      # node labels: 0, vin, n0..n{MAX_INTERNAL-1}
PART_OF = [i for i, (_, a, b) in enumerate(SLICES) for _ in range(a, b)]


def name(x):
    return "0" if x == 0 else "vin" if x == 1 else f"n{x - 2}"


def valid_actions(assign):
    """Labels allowed for the next terminal: restricted growth and no part with two ends on one node."""
    i = len(assign)
    k = max([x - 1 for x in assign if x >= 2], default=0)          # internal nodes used so far
    lo = SLICES[PART_OF[i]][1]
    mask = np.zeros(NL, dtype=bool)
    for x in range(0, 2 + min(k + 1, MAX_INTERNAL)):
        if not any(assign[j] == x for j in range(lo, i)):
            mask[x] = True
    return mask


def build(assign):
    c = {"switches": [], "passives": [], "load": None}
    for kind, lo, hi in SLICES:
        t = tuple(name(x) for x in assign[lo:hi])
        if kind == "S":
            c["switches"].append(t)
        elif kind == "load":
            c["load"] = t
        else:
            c["passives"].append((kind, *t))
    return c


_cache = {}


def evaluate(assign):
    """Return (reward_class, info). Classes: dangling, short/open, not a converter, misses spec, meets spec.
    info["key"] (canonical form, independent of node names and part order) is given for spec-meeting circuits."""
    k = max([x - 1 for x in assign if x >= 2], default=0)
    cnt = np.bincount(assign, minlength=NL)
    if any(cnt[j] < 2 for j in range(2, 2 + k)):
        return "dangling", {}
    key = tuple(assign)
    if key in _cache:
        return _cache[key]
    c = build(assign)
    checker.D_TEST = list(D_GRID)
    try:
        r = checker.analyse(c)
    except np.linalg.LinAlgError:
        r = {"works": False, "stage": 4}
    if not r["works"]:
        out = ("short/open", {}) if r.get("stage") == 4 else ("not a converter", {})
        if NO_OUTPUT and out[0] == "not a converter" and r.get("M_values") and \
                max(abs(v) for v in r["M_values"].values()) < 1e-9:
            out = ("no output", {})
    else:
        m = np.array([r["M_values"][d] for d in D_GRID])
        diff = m - M_TARGET                                    # the agent assigns both load ends: polarity counts
        hit = None
        for j in range(len(D_GRID) - 1):
            if diff[j] == 0 or diff[j] * diff[j + 1] < 0:
                d = D_GRID[j] - diff[j] * (D_GRID[j + 1] - D_GRID[j]) / (diff[j + 1] - diff[j])
                hit = float(d)
                break
        if hit is not None:
            # verify at the interpolated duty cycle: guards against a numerical glitch at one grid point
            checker.D_TEST = [hit, min(hit + 0.01, 0.99)]
            r2 = checker.analyse(c)
            if not (r2["works"] and abs(r2["M_values"][hit] - M_TARGET) < 0.02 * M_TARGET):
                hit = None
        if hit is None:
            out = ("misses spec", {"M": m.tolist()})
        else:
            out = ("meets spec", {"key": checker.canonical(c), "M": m.tolist(), "D": hit, "circuit": c})
    _cache[key] = out
    return out


REWARD = {"dangling": -1.0, "short/open": -1.0, "not a converter": -0.5, "misses spec": -0.2, "no output": -1.0}
NO_OUTPUT = os.environ.get("NO_OUTPUT", "0") == "1"   # optional: a solvable circuit whose output is always 0 V scores -1
                                                      # (a load floating behind a switch)
