"""LTspice simulation of every distinct circuit found for the chosen SPEC (all results_*.json in results/<SPEC>/).

Input voltage from the specification, a load resistor sized for P_OUT at the target output voltage, and the duty
cycle at which the ideal M(D) meets the target; no controller. 4,000 switching periods are simulated and the metrics
are averaged over the last 500, so slow ringing of idle branches does not bias them. Component values are in
ltspice_sim.py. Writes results/<SPEC>/ltspice_found.json.
Usage: SPEC=48to5 python simulate_found.py [P_OUT_W]      (MAX_SIM=n simulates at most n circuits)
"""
import glob
import json
import os
import sys

import env

HERE = os.path.dirname(os.path.abspath(__file__))
import checker_general
import ltspice_sim as spf
from ltspice_sim import add_leaks, to_spec

spf.VIN = env.VIN
spf.P_OUT = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
spf.N_CYCLES, spf.SAVE_CYCLES, spf.WINDOW_CYCLES, spf.PTS_PER_CYCLE = 4000, 1000, 500, 50
OUT_DIR = os.path.join(env.OUT_DIR, "ltspice_netlists")
os.makedirs(OUT_DIR, exist_ok=True)


def found_circuits():
    """Distinct spec-meeting circuits from every run file, with the runs that found each."""
    out = {}
    for f in sorted(glob.glob(os.path.join(env.OUT_DIR, "results_*.json")) +
                    glob.glob(os.path.join(env.OUT_DIR, "ground_truth.json"))):
        d = json.load(open(f))
        src = os.path.basename(f).replace("results_", "").replace(".json", "")
        for key, v in d.get("found", d.get("meeting_spec", {})).items():
            out.setdefault(key, {"circuit": v["circuit"], "D": v["D"], "found_by": []})["found_by"].append(src)
    return out


MAX_SIM = int(os.environ.get("MAX_SIM", "0"))        # > 0: simulate at most this many, round-robin over M(D) families


def as_circ(c):
    return {"switches": [tuple(s) for s in c["switches"]], "passives": [tuple(p) for p in c["passives"]],
            "load": tuple(c["load"])}


def family_of(circ):
    env.checker.D_TEST = list(env.D_GRID)
    return str(checker_general.fit_M(env.checker.analyse(circ)["M_values"]))


def select(found):
    items = sorted(found.items(), key=lambda kv: kv[1]["D"])
    if not MAX_SIM or len(items) <= MAX_SIM:
        return items
    by_fam = {}
    for key, v in items:
        by_fam.setdefault(family_of(as_circ(v["circuit"])), []).append((key, v))
    out, fams = [], sorted(by_fam.values(), key=len)
    while len(out) < MAX_SIM and any(fams):
        for lst in fams:
            if lst and len(out) < MAX_SIM:
                out.append(lst.pop(0))
    print(f"{len(items)} distinct circuits found; simulating {len(out)} spread over {len(by_fam)} families", flush=True)
    return out


def main():
    rows = []
    for k, (key, v) in enumerate(select(found_circuits()), 1):
        c = v["circuit"]
        circ = as_circ(c)
        form = family_of(circ)
        spec = to_spec(circ, "D")
        slug = f"T{k:02d}"
        cir = os.path.join(OUT_DIR, slug + ".cir")
        row = {"id": slug, "M": form, "D": v["D"], "circuit": c, "found_by": v["found_by"], "vin": env.VIN,
               "pout": spf.P_OUT}
        try:
            r_load = spf.write_netlist(slug, spec, v["D"], env.VOUT, cir)
            add_leaks(cir, spec)
            t, trace = spf.load_raw(spf.run_ltspice(cir))
            m = spf.compute_metrics(spec, t, trace, env.VOUT, r_load)
            row.update(vout=m["vout_avg_V"], eff=m["efficiency"], ripple=m["ripple_ratio"],
                       drift=m["steady_state_drift"], v_stress=m["v_stress_max_V"], i_rms=m["i_stress_rms_max_A"])
            print(f"{slug} M={form:<22} D={v['D']:.3f}  Vout={m['vout_avg_V']:7.2f} V  eff={100*m['efficiency']:5.1f}%  "
                  f"ripple={100*m['ripple_ratio']:.2f}%  Vstress={m['v_stress_max_V']:.0f} V  "
                  f"drift={m['steady_state_drift']:.4f}  by {v['found_by']}", flush=True)
        except Exception as e:
            row["error"] = str(e)
            print(slug, "FAILED", e, flush=True)
        rows.append(row)
    json.dump(rows, open(os.path.join(env.OUT_DIR, "ltspice_found.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
