"""Known-answer validation of the two checkers.

Twelve basic converters (Erickson and Maksimovic, Fundamentals of Power Electronics, 2nd ed., Figs. 6.14-6.15) and
four circuits with capacitor loops (two switched-capacitor cells, a 2:1 cell followed by a buck, and the hybrid
switched-capacitor buck converter), which need the extended checker.

Each circuit is written with two-way (SPDT) switches that share one duty cycle: (common, node during D, node during
1-D). A transistor or diode that has no partner is an SPDT whose other throw goes to an unused node (open). The
Watkins-Johnson converters are taken in their two-switch, single-inductor forms.
Writes results/validation/validate_checker.md and .json.  Run: python validate_checker.py
"""
import json
import os
import time

import sympy as sp

import checker_general
import checker_extended

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "validation")
os.makedirs(OUT, exist_ok=True)
D = sp.Symbol("D")
GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
GRID_NO_POLE = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]   # the bridge inversions have a pole at D = 0.5
sw = lambda common, during_D, during_Dp: (common, during_D, during_Dp)

# name, source, circuit, textbook M(D), needs capacitor loops?
TWELVE = [
    ("Buck", "Fig. 6.14(a)", {"switches": [sw("n0", "vin", "0")], "passives": [("L", "n0", "n1")], "load": ("n1", "0")}, D),
    ("Boost", "Fig. 6.14(b)", {"switches": [sw("n0", "0", "n1")], "passives": [("L", "vin", "n0")], "load": ("n1", "0")}, 1 / (1 - D)),
    ("Buck-boost", "Fig. 6.14(c)", {"switches": [sw("n0", "vin", "n1")], "passives": [("L", "n0", "0")], "load": ("n1", "0")}, -D / (1 - D)),
    ("Non-inverting buck-boost", "Fig. 6.14(d)",
     {"switches": [sw("n0", "vin", "0"), sw("n1", "0", "n2")], "passives": [("L", "n0", "n1")], "load": ("n2", "0")}, D / (1 - D)),
    ("Ćuk", "Fig. 6.14(e)", {"switches": [sw("0", "n1", "n2")],
                             "passives": [("L", "vin", "n1"), ("C", "n1", "n2"), ("L", "n2", "n3")], "load": ("n3", "0")}, -D / (1 - D)),
    ("SEPIC", "Fig. 6.14(f)", {"switches": [sw("n1", "0", "x1"), sw("n2", "x2", "n3")],
                               "passives": [("L", "vin", "n1"), ("C", "n1", "n2"), ("L", "n2", "0")], "load": ("n3", "0")}, D / (1 - D)),
    ("Inverse SEPIC (Zeta)", "Fig. 6.14(g)", {"switches": [sw("n1", "vin", "x1"), sw("n2", "x2", "0")],
                                               "passives": [("L", "n1", "0"), ("C", "n1", "n2"), ("L", "n2", "n3")], "load": ("n3", "0")}, D / (1 - D)),
    ("Buck²", "Fig. 6.14(h)", {"switches": [sw("n0", "vin", "0"), sw("n2", "n1", "0")],
                               "passives": [("L", "n0", "n1"), ("C", "n1", "0"), ("L", "n2", "n3")], "load": ("n3", "0")}, D ** 2),
    ("Full bridge", "Fig. 6.15(a)", {"switches": [sw("n0", "vin", "0"), sw("n1", "0", "vin")],
                                     "passives": [("L", "n0", "n2")], "load": ("n2", "n1")}, 2 * D - 1),
    ("Current-fed bridge", "Fig. 6.15(b)", {"switches": [sw("np", "nb", "0"), sw("nn", "0", "nb")],
                                            "passives": [("L", "vin", "nb")], "load": ("np", "nn")}, 1 / (2 * D - 1)),
    ("Watkins-Johnson", "Fig. 6.15(c)", {"switches": [sw("na", "vin", "0"), sw("nb", "n1", "vin")],
                                         "passives": [("L", "na", "nb")], "load": ("n1", "0")}, (2 * D - 1) / D),
    ("Inverse Watkins-Johnson", "Fig. 6.15(d)", {"switches": [sw("na", "n1", "0"), sw("nb", "vin", "n1")],
                                                 "passives": [("L", "na", "nb")], "load": ("n1", "0")}, D / (2 * D - 1)),
]
LOOPS = [
    ("2:1 switched-capacitor", "SC ladder cell", {"switches": [sw("nt", "vin", "n1"), sw("nb", "n1", "0")],
                                                  "passives": [("C", "nt", "nb")], "load": ("n1", "0")}, sp.Rational(1, 2)),
    ("SC doubler", "SC charge pump", {"switches": [sw("nt", "vin", "n1"), sw("nb", "0", "vin")],
                                      "passives": [("C", "nt", "nb")], "load": ("n1", "0")}, sp.Integer(2)),
    ("2:1 SC stage + buck", "hybrid", {"switches": [sw("nt", "vin", "n1"), sw("nb", "n1", "0"), sw("n2", "n1", "0")],
                                       "passives": [("C", "nt", "nb"), ("C", "n1", "0"), ("L", "n2", "n3")], "load": ("n3", "0")}, D / 2),
    ("HSCBC", "S1,S3 during D; S2,S4 during 1−D",
     {"switches": [sw("n2", "vin", "n3"), sw("n4", "n3", "0")],
      "passives": [("C", "n2", "n4"), ("C", "n3", "0"), ("L", "n4", "n6")], "load": ("n6", "0")}, D / 2),
]


def run(chk, c, grid=GRID):
    chk.D_TEST = list(grid)
    t0 = time.perf_counter()
    r = chk.analyse(c)
    dt = (time.perf_counter() - t0) * 1e3
    form = checker_general.fit_M(r["M_values"]) if r.get("works") else None
    return r, form, dt


def main():
    rows, ok = [], True
    print(f"{'circuit':<26}{'textbook M(D)':<16}{'checker_general':<22}{'checker_extended':<22}{'ms (general / extended)':>14}")
    for group, cases in (("twelve basic converters", TWELVE), ("capacitor loops", LOOPS)):
        for name, src, c, expect in cases:
            r2, f2, t2 = run(checker_general, c)
            r3, f3, t3 = run(checker_extended, c)
            pole = ""
            if not r2["works"] and not r3["works"]:                # retry on a grid that avoids D = 0.5
                r2, f2, t2 = run(checker_general, c, GRID_NO_POLE)
                r3, f3, t3 = run(checker_extended, c, GRID_NO_POLE)
                pole = " (grid without D = 0.5)"
            good2 = f2 is not None and sp.simplify(f2 - expect) == 0
            good3 = f3 is not None and sp.simplify(f3 - expect) == 0
            s2 = str(f2) if r2["works"] else "rejected: " + r2["reason"][:11]
            s3 = str(f3) if r3["works"] else "rejected: " + r3["reason"][:11]
            print(f"{name:<26}{str(expect):<16}{s2:<22}{s3:<22}{t2:>6.1f} / {t3:<6.1f}  "
                  f"{'ok' if (good2 or group == 'capacitor loops') and good3 else 'MISMATCH'}{pole}")
            ok &= good3 and (good2 or group == "capacitor loops")
            rows.append({"group": group, "name": name, "source": src, "textbook": str(expect),
                         "checker_general": s2, "general_ok": bool(good2), "checker_extended": s3, "extended_ok": bool(good3),
                         "ms_general": round(t2, 2), "ms_extended": round(t3, 2), "note": pole.strip(), "circuit": c})
    json.dump(rows, open(os.path.join(OUT, "validate_checker.json"), "w"), indent=1)
    md = ["| Circuit | Source | Textbook M(D) | checker_general | checker_extended | ms (general / extended) |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['name']}{' ' + r['note'] if r['note'] else ''} | {r['source']} | {r['textbook']} | {r['checker_general']} | "
                  f"{r['checker_extended']} | {r['ms_general']} / {r['ms_extended']} |")
    open(os.path.join(OUT, "validate_checker.md"), "w").write("\n".join(md) + "\n")
    print("\nALL MATCH" if ok else "\nSOME MISMATCH")


if __name__ == "__main__":
    main()
