"""The same enumeration with the extended checker (capacitor loops allowed); reports the circuits that are new
with respect to the general checker.
Usage: CHECKER=extended SPEC=12to24 python enumerate_spec_extended.py   -> results/<SPEC>/ground_truth_extended.json
"""
import json, os, time
from collections import Counter
from multiprocessing import Pool
import env, enumerate_spec as gt
assert os.environ.get("CHECKER") == "extended"

def work(prefix):
    counts, meets, newly = Counter(), {}, Counter()
    for a in gt.gen(prefix):
        cls, info = env.evaluate(list(a))
        counts[cls] += 1
        if cls == "meets spec":
            meets[str(info["key"])] = {"circuit": info["circuit"], "D": info["D"], "M": info["M"]}
    return counts, meets

def main():
    t0 = time.time()
    with Pool() as pool:
        parts = pool.map(work, gt.prefixes(), chunksize=1)
    counts, meets = Counter(), {}
    for c, m in parts:
        counts.update(c); meets.update(m)
    old = json.load(open(os.path.join(env.OUT_DIR, "ground_truth.json")))
    new_keys = sorted(set(meets) - set(old["meeting_spec"]))
    res = {"checker": "extended", "connections_by_outcome": dict(counts), "total_connections": sum(counts.values()),
           "distinct_meeting_spec": len(meets), "new_vs_general": len(new_keys),
           "new_circuits": {k: meets[k] for k in new_keys}, "meeting_spec": meets, "seconds": round(time.time() - t0)}
    json.dump(res, open(os.path.join(env.OUT_DIR, "ground_truth_extended.json"), "w"), indent=1)
    print({k: v for k, v in res.items() if k not in ("meeting_spec", "new_circuits")})

if __name__ == "__main__":
    main()
