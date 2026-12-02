"""General physics checker for switched dc-dc converters built from loose parts.

circ = {"switches": [(common, throw_D, throw_Dp), ...], "passives": [("L" or "C", a, b), ...],
        "load": (pos, neg)}
Every switch is a two-way (SPDT) switch and all switches share one drive: common -> throw_D during D*T,
common -> throw_Dp during (1-D)*T. Nodes: "0" (ground), "vin" (source), any other name is internal.

Per switch position: modified nodal analysis with the source and capacitors as voltage sources and the inductors
as current sources. A singular matrix means a short (a loop of voltage sources) or an open inductor (a cut-set of
current sources). Steady state: the average inductor voltage and the average capacitor current are zero (for the
output capacitor and every other capacitor), which gives V/Vg = M(D) on a grid of duty cycles.
"""
import itertools

import numpy as np
import sympy as sp

D_TEST = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
R_TEST = [1.0, 7.3]


G_LEAK = 1e-9     # tiny conductance from every node to ground: lets inductors in series share one current


def _state(circ, pos, R):
    """One switch position. Closed switches merge their two nodes (so parallel switches are harmless).
    Capacitors are fixed voltages, inductors fixed currents. Rejects (returns None):
      - a short: the source or a capacitor ends up across one node, or a loop of source/capacitors;
      - an open inductor: a part of the circuit that is connected to the rest only through ONE inductor.
    Several inductors forced into series may carry one current; the tiny G_LEAK keeps the maths solvable and
    the result is accepted only if the leak current stays negligible."""
    parent = {}

    def find(n):
        parent.setdefault(n, n)
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for com, td, tp in circ["switches"]:
        a, b = find(com), find(td if pos == "D" else tp)
        if a != b:
            parent[a] = b
    g = lambda n: "0" if find(n) == find("0") else find(n)
    ld_p, ld_n = g(circ["load"][0]), g(circ["load"][1])
    vs = [("Vg", g("vin"), "0"), ("Co", ld_p, ld_n)]
    for k, (t, a, b) in enumerate(circ["passives"]):
        if t == "C":
            vs.append((f"X{k}", g(a), g(b)))
    if any(a == b for _, a, b in vs):
        return None                                           # source or capacitor shorted
    inds = [(k, g(a), g(b)) for k, (t, a, b) in enumerate(circ["passives"]) if t == "L"]
    # open-inductor test: groups joined by source/capacitor/load edges; a group not containing ground that is
    # reached by exactly one inductor terminal leaves that inductor with no return path
    adj = {}
    for _, a, b in vs + [("R", ld_p, ld_n)]:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    nodes = {n for _, a, b in vs for n in (a, b)} | {n for _, a, b in inds for n in (a, b)}
    seen = set()
    for n0 in nodes:
        if n0 in seen:
            continue
        comp, stack = set(), [n0]
        while stack:
            n = stack.pop()
            if n in comp:
                continue
            comp.add(n); stack += list(adj.get(n, ()))
        seen |= comp
        if "0" in comp:
            continue
        crossing = sum((a in comp) != (b in comp) for _, a, b in inds)
        if crossing == 1:
            return None                                       # an inductor with no return path
    nlist = sorted(nodes - {"0"})
    idx = {n: i for i, n in enumerate(nlist)}
    nn, nv = len(nlist), len(vs)
    A = np.zeros((nn + nv, nn + nv))
    for i in range(nn):
        A[i, i] += G_LEAK
    for x, y, sgn in ((ld_p, ld_p, 1), (ld_n, ld_n, 1), (ld_p, ld_n, -1), (ld_n, ld_p, -1)):
        if x != "0" and y != "0":
            A[idx[x], idx[y]] += sgn / R
    for k, (_, a, b) in enumerate(vs):
        if a != "0":
            A[idx[a], nn + k] += 1; A[nn + k, idx[a]] += 1
        if b != "0":
            A[idx[b], nn + k] -= 1; A[nn + k, idx[b]] -= 1
    if np.linalg.matrix_rank(A) < A.shape[0]:
        return None                                           # loop of source and capacitors
    Ainv = np.linalg.inv(A)
    vrow = {name: nn + k for k, (name, _, _) in enumerate(vs)}
    npar = 2 + len(circ["passives"])
    B = np.zeros((nn + nv, npar))
    B[vrow["Vg"], 0] = 1
    B[vrow["Co"], 1] = 1
    for k, (t, a, b) in enumerate(circ["passives"]):
        if t == "C":
            B[vrow[f"X{k}"], 2 + k] = 1
    for k, a, b in inds:
        if a != "0":
            B[idx[a], 2 + k] -= 1
        if b != "0":
            B[idx[b], 2 + k] += 1
    X = Ainv @ B
    v = lambda n: np.zeros(npar) if n == "0" else X[idx[n]]
    rows = [X[vrow["Co"]]]
    for k, (t, a, b) in enumerate(circ["passives"]):
        rows.append(v(g(a)) - v(g(b)) if t == "L" else X[vrow[f"X{k}"]])
    leak = np.array([G_LEAK * X[idx[n]] for n in nlist]) if nlist else np.zeros((0, npar))
    return np.array(rows), leak


def merge_series_inductors(circ):
    """Two inductors that meet at a node touched by nothing else are always in series: same current, so they act
    as one inductor (L1 + L2). Merge them, repeatedly, before the analysis."""
    pas = list(circ["passives"])
    fixed = {"0", "vin", *circ["load"]} | {n for s in circ["switches"] for n in s}
    changed = True
    while changed:
        changed = False
        for node in {n for _, a, b in pas for n in (a, b)} - fixed:
            touching = [k for k, (t, a, b) in enumerate(pas) if node in (a, b)]
            if len(touching) == 2 and all(pas[k][0] == "L" for k in touching):
                (_, a1, b1), (_, a2, b2) = pas[touching[0]], pas[touching[1]]
                ends = [x for x in (a1, b1, a2, b2) if x != node]
                if len(ends) == 2 and ends[0] != ends[1]:
                    pas = [p for k, p in enumerate(pas) if k not in touching] + [("L", ends[0], ends[1])]
                    changed = True
                    break
    return {**circ, "passives": pas}


def analyse(circ):
    circ = merge_series_inductors(circ)
    Ms = {}
    for R in R_TEST:
        st2 = {p: _state(circ, p, R) for p in ("D", "Dp")}
        if st2["D"] is None or st2["Dp"] is None:
            return {"works": False, "stage": 4, "reason": "short circuit or open inductor in a switch position"}
        st = {p: st2[p][0] for p in st2}
        leaks = {p: st2[p][1] for p in st2}
        for d in D_TEST:
            avg = d * st["D"] + (1 - d) * st["Dp"]             # rows x params
            Amat, rhs = avg[:, 1:], -avg[:, 0]                  # Vg = 1
            if abs(np.linalg.det(Amat)) > 1e-9:
                sol = np.linalg.solve(Amat, rhs)
                full = np.concatenate([[1.0], sol])
                for pp in ("D", "Dp"):
                    if leaks[pp].size and np.max(np.abs(leaks[pp] @ full)) > 1e-6:
                        return {"works": False, "stage": 5, "reason": "inductors in series would need different currents"}
                Ms.setdefault(d, []).append(sol[0])
                continue
            # singular: still fine if the equations are consistent and V alone is fixed
            # (e.g. two identical inductors in parallel: V is fixed, only the current split is not)
            rk = np.linalg.matrix_rank(Amat, tol=1e-9)
            eV = np.zeros(Amat.shape[1]); eV[0] = 1
            if (np.linalg.matrix_rank(np.column_stack([Amat, rhs]), tol=1e-9) > rk
                    or np.linalg.matrix_rank(np.vstack([Amat, eV]), tol=1e-9) > rk):
                return {"works": False, "stage": 5, "reason": "no steady state, or output not fixed"}
            Ms.setdefault(d, []).append(np.linalg.lstsq(Amat, rhs, rcond=None)[0][0])
            sol = np.linalg.lstsq(Amat, rhs, rcond=None)[0]
            full = np.concatenate([[1.0], sol])
            for pp in ("D", "Dp"):
                if leaks[pp].size and np.max(np.abs(leaks[pp] @ full)) > 1e-6:
                    return {"works": False, "stage": 5, "reason": "inductors in series would need different currents"}
    vals = {d: m[0] for d, m in Ms.items()}
    if any(abs(m[0] - m[1]) > 1e-6 * max(1, abs(m[0])) for m in Ms.values()):
        return {"works": False, "stage": 5, "reason": "output depends on the load", "M_values": vals}
    if max(vals.values()) - min(vals.values()) < 1e-6:
        return {"works": False, "stage": 5, "reason": "output does not change with D", "M_values": vals}
    return {"works": True, "stage": 6, "reason": "working converter", "M_values": vals}


D = sp.Symbol("D")


def fit_M(vals, deg=3):
    """Exact M(D) as a ratio of integer-coefficient polynomials, from the numeric samples."""
    ds = sorted(vals)
    for dn in range(0, deg + 1):
        for dd in range(0, deg + 1):
            # M*Q - P = 0 with Q monic in its highest term: unknowns p0..p_dn, q0..q_{dd-1}
            rows, rhs = [], []
            for d in ds:
                m = vals[d]
                rows.append([d ** i for i in range(dn + 1)] + [-m * d ** j for j in range(dd)])
                rhs.append(m * d ** dd)
            A, b = np.array(rows), np.array(rhs)
            if A.shape[1] > len(ds) - 1:
                continue
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            if np.max(np.abs(A @ sol - b)) < 1e-8:
                P = sum(sp.nsimplify(round(c, 8), rational=True) * D ** i for i, c in enumerate(sol[:dn + 1]))
                Q = D ** dd + sum(sp.nsimplify(round(c, 8), rational=True) * D ** j
                                  for j, c in enumerate(sol[dn + 1:]))
                return sp.factor(sp.simplify(P / Q))
    return None


def canonical(circ):
    """Key independent of internal node names, switch order, order of same-type passives, passive direction."""
    sw, pas, ld = circ["switches"], circ["passives"], circ["load"]
    internal = sorted(({n for s in sw for n in s} | {n for p in pas for n in p[1:]} | set(ld)) - {"0", "vin"})
    best = None
    for perm in itertools.permutations(range(len(internal))):
        mp = {n: f"n{perm[i]}" for i, n in enumerate(internal)}
        g = lambda n: mp.get(n, n)
        s_key = tuple(sorted(tuple(g(x) for x in s) for s in sw))
        p_key = tuple(sorted((t, *sorted((g(a), g(b)))) for t, a, b in pas))
        key = (s_key, p_key, (g(ld[0]), g(ld[1])))
        if best is None or key < best:
            best = key
    return best
