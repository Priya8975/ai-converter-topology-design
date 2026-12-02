"""Exhaustive enumeration for a specification: every wiring of the bag is evaluated with env.evaluate; outcomes are
counted and the distinct circuits that meet the specification are stored.
Usage: SPEC=12to24 python enumerate_spec.py   -> results/<SPEC>/ground_truth.json
"""
import json
import os
import time
from collections import Counter
from multiprocessing import Pool

import env

HERE = os.path.dirname(os.path.abspath(__file__))


def gen(prefix):
    out, a = [], list(prefix)

    def rec():
        if len(a) == env.NT:
            out.append(tuple(a))
            return
        for x in [i for i, ok in enumerate(env.valid_actions(a)) if ok]:
            a.append(x); rec(); a.pop()
    rec()
    return out


def prefixes(depth=3):
    out, a = [], []

    def rec():
        if len(a) == depth:
            out.append(tuple(a)); return
        for x in [i for i, ok in enumerate(env.valid_actions(a)) if ok]:
            a.append(x); rec(); a.pop()
    rec()
    return out


def work(prefix):
    counts, meets = Counter(), {}
    for a in gen(prefix):
        cls, info = env.evaluate(list(a))
        counts[cls] += 1
        if cls == "meets spec":
            meets[str(info["key"])] = {"circuit": info["circuit"], "D": info["D"], "M": info["M"]}
    return counts, meets


def main():
    t0 = time.time()
    with Pool() as pool:
        parts = pool.map(work, prefixes(), chunksize=1)
    counts, meets = Counter(), {}
    for c, m in parts:
        counts.update(c); meets.update(m)
    res = {"connections_by_outcome": dict(counts), "total_connections": sum(counts.values()),
           "distinct_meeting_spec": len(meets), "meeting_spec": meets, "seconds": round(time.time() - t0)}
    json.dump(res, open(os.path.join(env.OUT_DIR, "ground_truth.json"), "w"), indent=1)
    print({k: v for k, v in res.items() if k != "meeting_spec"})


if __name__ == "__main__":
    main()
