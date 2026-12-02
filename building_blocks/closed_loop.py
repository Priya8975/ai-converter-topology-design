"""LTspice in the reward (closed loop). A circuit that meets the specification in the physics check is simulated
once (cached on disk by its canonical form, shared by all runs of a SPEC) and rewarded by its simulated efficiency:
    reward = 1 + EFF_GAIN * (efficiency - EFF_REF)      if Vout is within 10 % of the target
           = -0.2                                        otherwise (lossy circuit, or LTspice failed)
Same LTspice parts and 500-period averaging window as simulate_found.py."""
import hashlib
import json
import os
import sys

import env

HERE = os.path.dirname(os.path.abspath(__file__))
import ltspice_sim as spf
from ltspice_sim import add_leaks, to_spec

P_OUT = {"12to24": 100.0, "48to5": 50.0}[env.SPEC]
EFF_REF, EFF_GAIN = 0.90, float(os.environ.get("EFF_GAIN", "10"))   # reward = 1 + EFF_GAIN * (eff - EFF_REF)
spf.VIN, spf.P_OUT = env.VIN, P_OUT
spf.N_CYCLES, spf.SAVE_CYCLES, spf.WINDOW_CYCLES, spf.PTS_PER_CYCLE = 4000, 1000, 500, 50
CACHE = os.path.join(env.OUT_DIR, "ltspice_cache")
os.makedirs(CACHE, exist_ok=True)
_mem = {}


def simulate(key, circuit, D):
    """LTspice result for one spec-meeting circuit: {"vout", "eff", "v_stress", "ok"} or {"error", "ok": False}."""
    h = hashlib.md5(str(key).encode()).hexdigest()[:12]
    if h in _mem:
        return _mem[h]
    f = os.path.join(CACHE, h + ".json")
    if os.path.exists(f):
        _mem[h] = json.load(open(f))
        return _mem[h]
    circ = {"switches": [tuple(s) for s in circuit["switches"]],
            "passives": [tuple(p) for p in circuit["passives"]], "load": tuple(circuit["load"])}
    try:
        spec = to_spec(circ, "D")
        cir = os.path.join(CACHE, h + ".cir")
        r_load = spf.write_netlist(h, spec, D, env.VOUT, cir)
        add_leaks(cir, spec)
        raw = spf.run_ltspice(cir, timeout=180)
        t, trace = spf.load_raw(raw)
        m = spf.compute_metrics(spec, t, trace, env.VOUT, r_load)
        for g in (raw, raw.replace(".raw", ".op.raw")):          # waveforms are ~20 MB each: keep only the numbers
            if os.path.exists(g):
                os.remove(g)
        res = {"vout": m["vout_avg_V"], "eff": m["efficiency"], "v_stress": m["v_stress_max_V"],
               "drift": m["steady_state_drift"], "D": D,
               "ok": bool(abs(m["vout_avg_V"] - env.VOUT) <= 0.1 * env.VOUT and 0 < m["efficiency"] <= 1.0)}
    except Exception as e:
        res = {"error": str(e)[:200], "ok": False}
    res["circuit"] = circuit
    json.dump(res, open(f, "w"))
    _mem[h] = res
    return res


def reward(res):
    if not res.get("ok"):
        return -0.2
    return float(min(5.0, 1.0 + EFF_GAIN * (res["eff"] - EFF_REF)))
