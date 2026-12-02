"""Size of the search space for the chosen SPEC (exact count of valid terminal assignments, by dynamic
programming) and the share of each outcome, estimated from random valid circuits.
Usage: SPEC=48to5 python count_space.py [n_samples]  -> OUT_DIR/space.json"""
import json
import os
import sys
import time
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

import env


@lru_cache(maxsize=None)
def count(i, k, used):
    """Assignments for terminals i.. given k internal nodes used and the labels `used` by the current part."""
    if i == env.NT:
        return 1
    if i == env.SLICES[env.PART_OF[i]][1]:
        used = frozenset()
    total = 0
    for x in range(0, 2 + min(k + 1, env.MAX_INTERNAL)):
        if x in used:
            continue
        total += count(i + 1, max(k, x - 1) if x >= 2 else k, used | {x})
    return total


def sample(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    c, meets = Counter(), {}
    for _ in range(n):
        a = []
        while len(a) < env.NT:
            a.append(int(rng.choice(np.flatnonzero(env.valid_actions(a)))))
        cls, info = env.evaluate(a)
        c[cls] += 1
        if cls == "meets spec":
            meets[str(info["key"])] = {"circuit": info["circuit"], "D": info["D"]}
    return c, meets


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    total = count(0, 0, frozenset())
    print(f"SPEC {env.SPEC}: {env.NT} terminals, up to {env.MAX_INTERNAL} internal nodes: {total:,} valid "
          f"assignments")
    t0 = time.time()
    jobs = 8
    with Pool(jobs) as pool:
        parts = pool.map(sample, [(s, n // jobs) for s in range(jobs)])
    c, meets = Counter(), {}
    for a, b in parts:
        c.update(a); meets.update(b)
    tot = sum(c.values())
    print(f"{tot:,} random circuits in {time.time() - t0:.0f} s:")
    for k, v in c.most_common():
        print(f"  {k:<16} {v:8d}  {100 * v / tot:7.3f}%")
    print(f"  distinct meeting spec: {len(meets)}")
    json.dump({"spec": env.SPEC, "terminals": env.NT, "max_internal": env.MAX_INTERNAL, "valid_assignments": total,
               "samples": tot, "outcomes": dict(c), "distinct_meeting_spec": len(meets), "meeting_spec": meets},
              open(os.path.join(env.OUT_DIR, "space.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
