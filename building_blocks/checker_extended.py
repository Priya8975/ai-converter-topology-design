"""Physics checker that allows capacitor loops (switched-capacitor stages). Same circuit format as checker_general:

circ = {"switches": [(common, throw_D, throw_Dp), ...], "passives": [("L" or "C", a, b), ...],
        "load": (pos, neg)}
All switches use the same drive: common -> throw_D during D*T, common -> throw_Dp during (1-D)*T.

Difference from checker_general. There, every capacitor is an ideal voltage source in each switch position, so two
capacitors in a loop (or a capacitor across the source) make the matrix singular and the circuit is rejected as a
short. Here each switch position is written as a tableau: node voltages AND the current through every capacitor
(and the source) are unknowns. A capacitor loop then gives
  - one KVL constraint among the dc capacitor voltages (they must agree), and
  - one free circulating current (how the charge splits is not fixed by that position alone).
Charge balance on every capacitor (average current = 0 over the period) and volt-second balance on every inductor
then fix the dc solution. This is the charge-balance analysis of switched-capacitor converters (Seeman & Sanders
2008) merged with the averaged model used for inductor converters.

Still rejected: a source or capacitor with both ends on ONE node (a wire straight across it), and an inductor with
no return path. A circuit whose ratio does not depend on D is accepted as a fixed-ratio converter (M != 0, 1).
"""
import numpy as np

import checker_general
from checker_general import merge_series_inductors, fit_M, canonical

D_TEST = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
R_TEST = [1.0, 7.3]
TOL = 1e-9


def _merge(circ, pos):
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
    return lambda n: "0" if find(n) == find("0") else find(n)


def _state(circ, pos, R):
    """One switch position as a tableau A y = B x.
    x = [Vg, V, p_0 .. p_{n-1}] with p_k = inductor current (L) or capacitor voltage (C) of passive k.
    y = [node voltages (not ground)] + [current through every voltage edge: source, Co, each capacitor].
    Returns None for a short (source/capacitor across one node) or an open inductor; otherwise a dict with, for
    every passive and for Co, the row of its inductor voltage / capacitor current as (coef on x, coef on the free
    directions lambda), plus the KVL/KCL consistency constraints C x = 0 of this position."""
    g = _merge(circ, pos)
    ldp, ldn = g(circ["load"][0]), g(circ["load"][1])
    vedges = [("Vg", g("vin"), "0"), ("Co", ldp, ldn)]
    col = {"Vg": 0, "Co": 1}
    for k, (t, a, b) in enumerate(circ["passives"]):
        if t == "C":
            vedges.append((f"X{k}", g(a), g(b)))
            col[f"X{k}"] = 2 + k
    if any(a == b for _, a, b in vedges):
        return None                                           # wire straight across a source or capacitor
    inds = [(k, g(a), g(b)) for k, (t, a, b) in enumerate(circ["passives"]) if t == "L"]
    # open inductor: a group of nodes (joined by source/capacitor/load edges) without ground that is reached by
    # exactly one inductor terminal
    adj = {}
    for _, a, b in vedges + [("R", ldp, ldn)]:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    nodes = {n for _, a, b in vedges for n in (a, b)} | {n for _, a, b in inds for n in (a, b)}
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
        if sum((a in comp) != (b in comp) for _, a, b in inds) == 1:
            return None
    nlist = sorted(nodes - {"0"})
    idx = {n: i for i, n in enumerate(nlist)}
    nn, nE = len(nlist), len(vedges)
    npar = 2 + len(circ["passives"])
    A = np.zeros((nE + nn, nn + nE))
    B = np.zeros((nE + nn, npar))
    for e, (name, a, b) in enumerate(vedges):                 # KVL: v_a - v_b = value
        if a != "0":
            A[e, idx[a]] += 1
        if b != "0":
            A[e, idx[b]] -= 1
        B[e, col[name]] = 1
    for e, (name, a, b) in enumerate(vedges):                 # KCL: current i_e flows through the edge a -> b
        if a != "0":
            A[nE + idx[a], nn + e] += 1
        if b != "0":
            A[nE + idx[b], nn + e] -= 1
    for k, a, b in inds:                                      # inductor current I_L flows a -> b (known: on x)
        if a != "0":
            B[nE + idx[a], 2 + k] -= 1
        if b != "0":
            B[nE + idx[b], 2 + k] += 1
    if ldp != "0":                                            # load resistor: V/R from pos to neg
        B[nE + idx[ldp], 1] -= 1 / R
    if ldn != "0":
        B[nE + idx[ldn], 1] += 1 / R
    U, s, Vt = np.linalg.svd(A)
    r = int(np.sum(s > TOL * max(1.0, s[0] if s.size else 1.0)))
    N = Vt[r:].T                                              # free directions of y (circulating currents, ...)
    C = U[:, r:].T @ B                                        # consistency: C x = 0
    Y = np.linalg.pinv(A, rcond=TOL) @ B                      # particular solution (valid when C x = 0)

    def vrow(a, b):
        xa, la = (Y[idx[a]], N[idx[a]]) if a != "0" else (np.zeros(npar), np.zeros(N.shape[1]))
        xb, lb = (Y[idx[b]], N[idx[b]]) if b != "0" else (np.zeros(npar), np.zeros(N.shape[1]))
        return xa - xb, la - lb

    rows = {"Co": (Y[nn + 1], N[nn + 1])}
    e = 2
    for k, (t, a, b) in enumerate(circ["passives"]):
        if t == "L":
            rows[k] = vrow(g(a), g(b))
        else:
            rows[k] = (Y[nn + e], N[nn + e]); e += 1
    return {"rows": rows, "C": C, "nfree": N.shape[1], "npar": npar}


def _solve(st, d, circ):
    """Averaged equations for duty cycle d: unknowns z = [V, p..., lambda_D, lambda_Dp]; Vg = 1."""
    npar = st["D"]["npar"]
    nfD, nfP = st["D"]["nfree"], st["Dp"]["nfree"]
    nz = (npar - 1) + nfD + nfP
    rows, rhs = [], []

    def add(xcoef, lD, lP):
        row = np.zeros(nz)
        row[:npar - 1] = xcoef[1:]
        row[npar - 1:npar - 1 + nfD] = lD
        row[npar - 1 + nfD:] = lP
        rows.append(row); rhs.append(-xcoef[0])

    keys = ["Co"] + list(range(len(circ["passives"])))
    for key in keys:                                          # volt-second (L) and charge (C) balance
        xD, lD = st["D"]["rows"][key]
        xP, lP = st["Dp"]["rows"][key]
        add(d * xD + (1 - d) * xP, d * lD, (1 - d) * lP)
    for pos, nf0, nf1 in (("D", nfD, 0), ("Dp", 0, nfP)):    # KVL/KCL consistency of each position
        for c in st[pos]["C"]:
            if np.max(np.abs(c)) > TOL:
                add(c, np.zeros(nfD), np.zeros(nfP))
    M = np.array(rows); b = np.array(rhs)
    rk = np.linalg.matrix_rank(M, tol=1e-9)
    if np.linalg.matrix_rank(np.column_stack([M, b]), tol=1e-9) > rk:
        return None, "no steady state"
    eV = np.zeros(nz); eV[0] = 1
    if np.linalg.matrix_rank(np.vstack([M, eV]), tol=1e-9) > rk:
        return None, "output not fixed"
    z = np.linalg.lstsq(M, b, rcond=None)[0]
    return float(z[0]), None


def analyse(circ):
    circ = merge_series_inductors(circ)
    Ms = {}
    for R in R_TEST:
        st = {p: _state(circ, p, R) for p in ("D", "Dp")}
        if st["D"] is None or st["Dp"] is None:
            return {"works": False, "stage": 4, "reason": "short circuit or open inductor in a switch position"}
        for d in D_TEST:
            m, why = _solve(st, d, circ)
            if m is None:
                return {"works": False, "stage": 5, "reason": why}
            Ms.setdefault(d, []).append(m)
    vals = {d: m[0] for d, m in Ms.items()}
    if any(abs(m[0] - m[1]) > 1e-6 * max(1, abs(m[0])) for m in Ms.values()):
        return {"works": False, "stage": 5, "reason": "output depends on the load", "M_values": vals}
    if max(vals.values()) - min(vals.values()) < 1e-6:
        m0 = next(iter(vals.values()))
        if abs(m0) < 1e-6 or abs(abs(m0) - 1) < 1e-6:          # no energy path, or the load straight across the source
            return {"works": False, "stage": 5, "reason": "output does not change with D", "M_values": vals}
        return {"works": True, "stage": 6, "reason": "fixed-ratio converter (switched-capacitor)",
                "M_values": vals, "fixed_ratio": True}
    return {"works": True, "stage": 6, "reason": "working converter", "M_values": vals, "fixed_ratio": False}
