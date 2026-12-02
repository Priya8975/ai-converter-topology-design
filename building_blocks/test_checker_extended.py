"""Known-answer tests for checker_extended (capacitor loops allowed). Run: python test_checker_extended.py
Every circuit below has a textbook conversion ratio; the switched-capacitor ones are the cases checker_general rejects."""
import sympy as sp

import checker_general
import checker_extended

D = sp.Symbol("D")
checker_general.D_TEST = checker_extended.D_TEST = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
sw = lambda common, during_D, during_Dp: (common, during_D, during_Dp)

CASES = [
    # name, circuit, expected M(D) (sympy), expected by checker_general?
    ("buck", {"switches": [sw("n0", "vin", "0")], "passives": [("L", "n0", "n1")], "load": ("n1", "0")}, D, True),
    ("boost", {"switches": [sw("n0", "0", "n1")], "passives": [("L", "vin", "n0")], "load": ("n1", "0")}, 1 / (1 - D), True),
    ("buck-boost", {"switches": [sw("n0", "vin", "n1")], "passives": [("L", "n0", "0")], "load": ("n1", "0")}, -D / (1 - D), True),
    ("Cuk", {"switches": [sw("0", "n1", "n2")], "passives": [("L", "vin", "n1"), ("C", "n1", "n2"), ("L", "n2", "n3")],
             "load": ("n3", "0")}, -D / (1 - D), True),
    ("buck^2", {"switches": [sw("n0", "vin", "0"), sw("n2", "n1", "0")],
                "passives": [("L", "n0", "n1"), ("C", "n1", "0"), ("L", "n2", "n3")], "load": ("n3", "0")}, D ** 2, True),
    ("buck + C across the source", {"switches": [sw("n0", "vin", "0")], "passives": [("L", "n0", "n1"), ("C", "vin", "0")],
                                    "load": ("n1", "0")}, D, False),
    ("2:1 switched-capacitor", {"switches": [sw("nt", "vin", "n1"), sw("nb", "n1", "0")], "passives": [("C", "nt", "nb")],
                                "load": ("n1", "0")}, sp.Rational(1, 2), False),
    ("SC doubler", {"switches": [sw("nt", "vin", "n1"), sw("nb", "0", "vin")], "passives": [("C", "nt", "nb")],
                    "load": ("n1", "0")}, sp.Integer(2), False),
    ("HSCBC (S1,S3 during D; S2,S4 during 1-D)", {"switches": [sw("n2", "vin", "n3"), sw("n4", "n3", "0")],
                                                 "passives": [("C", "n2", "n4"), ("C", "n3", "0"), ("L", "n4", "n6")],
                                                 "load": ("n6", "0")}, D / 2, False),
    ("2:1 SC stage + buck", {"switches": [sw("nt", "vin", "n1"), sw("nb", "n1", "0"), sw("n2", "n1", "0")],
                             "passives": [("C", "nt", "nb"), ("C", "n1", "0"), ("L", "n2", "n3")], "load": ("n3", "0")}, D / 2, False),
]
REJECT = [
    ("capacitor with both ends on one node during D", {"switches": [sw("n0", "vin", "0")],
                                                       "passives": [("L", "n0", "n1"), ("C", "n0", "0")], "load": ("n1", "0")}),
    ("source shorted by the switch", {"switches": [sw("vin", "0", "n1")], "passives": [("L", "n1", "n2")], "load": ("n2", "0")}),
    ("load straight across the source", {"switches": [sw("n0", "vin", "0")], "passives": [("L", "n0", "n1"), ("C", "n1", "0")],
                                         "load": ("vin", "0")}),
]


def main():
    ok = True
    for name, c, expect, old_ok in CASES:
        r3 = checker_extended.analyse(c)
        got = checker_extended.fit_M(r3["M_values"]) if r3.get("M_values") else None
        good = r3["works"] and got is not None and sp.simplify(got - expect) == 0
        r2 = checker_general.analyse(c)["works"]
        print(f"{'PASS' if good else 'FAIL'}  {name:42s} M = {got}  (checker_general: {'accepts' if r2 else 'rejects'})")
        ok &= good and (r2 == old_ok)
    for name, c in REJECT:
        r3 = checker_extended.analyse(c)
        good = not r3["works"]
        print(f"{'PASS' if good else 'FAIL'}  reject: {name:34s} -> {r3['reason']}")
        ok &= good
    print("ALL PASS" if ok else "SOME FAILED")


if __name__ == "__main__":
    main()
