"""LTspice helper: netlist writer, batch run, waveform reader and metrics for a circuit made of two-way switches,
inductors and capacitors.

Every two-way switch becomes two ideal switches, common-throw_D (on during D) and common-throw_Dp (on during 1-D),
with 1 ns edges. Generic parts, the same for every circuit: 100 uH inductors with 10 mOhm series resistance, 10 uF
capacitors (47 uF for the output capacitor and for a capacitor tied to ground) with 10 mOhm series resistance,
switches with 20 mOhm on-resistance and a 220 pF + 10 Ohm snubber, 100 kHz switching frequency.
Needs LTspice (path in the environment variable LTSPICE_EXE) and the PyLTSpice package.
"""
import os
import subprocess

import numpy as np

LTSPICE_EXE = os.environ.get("LTSPICE_EXE", "/Applications/LTspice.app/Contents/MacOS/LTspice")

VIN = 12.0                    # V, set by the caller
P_OUT = 10.0                  # W, set by the caller: the load resistor draws this power at the target voltage
FSW = 100e3                   # Hz
L_VAL, L_DCR = "100u", "10m"
C_OUT, C_MID, C_ESR = "47u", "10u", "10m"
C_SNUB, R_SNUB = "220p", "10"  # RC snubber across every switch
MODELS = [".model SWi SW(Ron=20m Roff=1Meg Vt=2.5 Vh=0.5)",
          ".model Dsch D(Ron=20m Roff=1Meg Vfwd=0.4)"]
N_CYCLES, SAVE_CYCLES, WINDOW_CYCLES, PTS_PER_CYCLE = 4000, 1000, 500, 50


def to_spec(c, M):
    """Circuit in the checker's format -> component list for the netlist writer."""
    comps, on_D, on_Dp = [], [], []
    for k, (com, td, tp) in enumerate(c["switches"], 1):
        comps += [[f"S{k}a", "switch", com, td], [f"S{k}b", "switch", com, tp]]
        on_D.append(f"S{k}a")
        on_Dp.append(f"S{k}b")
    for k, (t, a, b) in enumerate(c["passives"], 1):
        comps.append([f"{t}{k}", "inductor" if t == "L" else "capacitor", a, b])
    pos, neg = c["load"]
    comps += [["Co", "capacitor", pos, neg], ["R1", "resistor", pos, neg]]
    return {"components": comps, "output": {"pos": pos, "neg": neg},
            "switching_states": [{"duty": "D", "on": on_D}, {"duty": "D'", "on": on_Dp}],
            "expected_M": M.replace("^", "**")}


def _n(node):
    return "0" if node.upper() in ("GND", "0") else node


def write_netlist(name, spec, D, target, path):
    out = spec["output"]
    pos, neg = _n(out["pos"]), _n(out["neg"])
    r_load = target ** 2 / P_OUT
    states = {st["duty"]: set(st["on"]) for st in spec["switching_states"]}
    L = [f"* {name}",
         f"* D={D:.5f}  Vout_target={target} V  Rload={r_load:.4f} ohm  (Vin={VIN} V, Pout={P_OUT} W, fsw={FSW:g} Hz)",
         f"V1 Vin 0 {VIN}"]
    for cname, ctype, a, b in spec["components"]:
        a, b = _n(a), _n(b)
        if ctype == "switch":
            if cname in states["D"]:
                pulse = "PULSE(0 5 0 1n 1n {D/fsw-1n} {1/fsw})"
            elif cname in states["D'"]:
                pulse = "PULSE(0 5 {D/fsw} 1n 1n {(1-D)/fsw-1n} {1/fsw})"
            else:
                raise ValueError(f"{name}: switch {cname} is in no switching state")
            L += [f"{cname} {a} {b} g_{cname} 0 SWi",
                  f"Csn_{cname} {a} sn_{cname} {C_SNUB}", f"Rsn_{cname} sn_{cname} {b} {R_SNUB}",
                  f"Vg_{cname} g_{cname} 0 {pulse}"]
        elif ctype == "inductor":
            L.append(f"{cname} {a} {b} {L_VAL} Rser={L_DCR}")
        elif ctype == "capacitor":
            is_output = {a, b} == {pos, neg}
            val = C_OUT if (is_output or "0" in (a, b)) else C_MID  # filter to ground vs. coupling capacitor
            L.append(f"{cname} {a} {b} {val} Rser={C_ESR}")
        elif ctype == "resistor":
            L.append(f"{cname} {a} {b} {r_load:.6g}")
        else:
            raise ValueError(f"{name}: unsupported component type {ctype}")
    L += MODELS
    L += [f".param fsw={FSW:g} D={D:.6f}",
          f".tran 0 {{{N_CYCLES}/fsw}} {{{N_CYCLES - SAVE_CYCLES}/fsw}} {{1/(fsw*{PTS_PER_CYCLE})}} startup",
          ".option plotwinsize=0",
          ".end"]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    return r_load


def add_leaks(cir, spec):
    """A 1 GOhm resistor from every node to ground, so that a floating node has a dc path."""
    nodes = {n for _, _, a, b in spec["components"] for n in (a, b)} - {"0"}
    lines = open(cir).read().splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith(".model"))
    lines[k:k] = [f"Rleak_{n} {n} 0 1G" for n in sorted(nodes)]
    open(cir, "w").write("\n".join(lines) + "\n")


def run_ltspice(cir_path, timeout=600):
    subprocess.run([LTSPICE_EXE, "-b", os.path.abspath(cir_path)], check=True, timeout=timeout,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = cir_path[:-4] + ".log"
    txt = ""
    for enc in ("utf-8", "utf-16", "utf-16le"):
        try:
            txt = open(log, encoding=enc, errors="strict").read()
            break
        except Exception:
            continue
    if "Fatal Error" in txt:
        raise RuntimeError(txt.strip().splitlines()[-1])
    return cir_path[:-4] + ".raw"


def load_raw(raw_path):
    from PyLTSpice import RawRead
    raw = RawRead(raw_path)
    names = {str(n).lower(): str(n) for n in raw.get_trace_names()}

    def trace(kind, arg):
        key = f"{kind}({arg})".lower()
        if key not in names:
            raise KeyError(f"trace {kind}({arg}) not in the raw file")
        return np.asarray(raw.get_trace(names[key]).get_wave(), dtype=float)
    t = np.asarray(raw.get_trace(names["time"]).get_wave(), dtype=float)
    return t, trace


_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy >= 2 vs 1.x


def avg(t, y):
    """Time-weighted mean."""
    return float(_trapz(y, t) / (t[-1] - t[0]))


def compute_metrics(spec, t, trace, target, r_load):
    out = spec["output"]
    pos, neg = _n(out["pos"]), _n(out["neg"])
    v = lambda n: np.zeros_like(t) if n == "0" else trace("V", n)

    T = 1.0 / FSW
    win = t >= t[-1] - WINDOW_CYCLES * T                    # averaging window
    prev = (t >= t[-1] - 2 * WINDOW_CYCLES * T) & ~win      # the window before it (drift check)
    tw = t[win]

    vout = v(pos) - v(neg)
    i_load = trace("I", "R1")
    vin = v("Vin")
    i_src = trace("I", "V1")

    vout_avg = avg(tw, vout[win])
    vout_prev = avg(t[prev], vout[prev])
    p_out = avg(tw, (vout * i_load)[win])
    p_in = avg(tw, (vin * -i_src)[win])
    raw_eff = p_out / p_in if p_in > 1e-3 and p_out > 0 else 0.0
    eff = raw_eff if raw_eff <= 1.0 else 0.0                # above 100 %: not in steady state
    ripple = float(vout[win].max() - vout[win].min())

    stress = {}
    for cname, ctype, a, b in spec["components"]:
        if ctype == "switch":
            vd = (v(_n(a)) - v(_n(b)))[win]
            idev = trace("I", cname)[win]
            stress[cname] = {"v_max": float(np.abs(vd).max()),
                             "i_rms": float(np.sqrt(avg(tw, idev ** 2))),
                             "i_max": float(np.abs(idev).max())}

    return {
        "vin_V": VIN, "vout_target_V": target, "rload_ohm": r_load, "fsw_Hz": FSW, "pout_target_W": P_OUT,
        "vout_avg_V": vout_avg, "vout_error_V": abs(vout_avg - target),
        "ripple_vout_pp_V": ripple, "ripple_ratio": ripple / max(abs(vout_avg), 1e-12),
        "p_in_W": p_in, "p_out_W": p_out, "efficiency": eff,
        "steady_state_drift": abs(vout_avg - vout_prev) / max(abs(vout_avg), 1e-12),
        "device_stress": stress,
        "v_stress_max_V": max(s["v_max"] for s in stress.values()),
        "i_stress_rms_max_A": max(s["i_rms"] for s in stress.values()),
        "i_stress_max_A": max(s["i_max"] for s in stress.values()),
    }
