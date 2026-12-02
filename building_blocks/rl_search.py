"""Reinforcement-learning search for a specification, compared with random building.

Agent (after Dong et al., IEEE TPEL 2023): an actor and a critic, each a multilayer perceptron with two hidden layers
of 64 neurons (ReLU), trained with proximal policy optimization: batches of 128 episodes, generalized advantage
estimation (lambda 0.95), clipped policy update (0.2), four epochs per batch, discount 0.99, Adam with learning rate
1e-3, and an entropy bonus.
State: the nodes chosen so far for every terminal (one-hot) and which terminal is next. Action: the node for the next
terminal (choices that break the building rules are masked). Reward only for the finished circuit (env.REWARD):
+1 when it meets the specification for the first time in the run, REPEAT (default 0) when it is found again.
Random baseline: the same building process with uniformly random allowed choices.

Options (environment variables): SPEC, CHECKER (see env.py); ENT entropy bonus; TAG suffix of the result file;
GRADED=1 graded reward for a wrong ratio; NOV novelty bonus NOV/sqrt(visits); RESTART share of episodes restarted
from a found circuit; ELITE=1 restarts weighted toward the best circuits; MODE=flat or loop with NOVEL first-time
bonus and EFF_GAIN (efficiency in the reward, see closed_loop.py); NO_OUTPUT=1 zero-output penalty.
Usage: python rl_search.py [budget] [seed]   -> results/<SPEC>/results_<method><TAG>_seed<k>.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import env

HERE = os.path.dirname(os.path.abspath(__file__))
REPEAT = float(os.environ.get("REPEAT", "0"))       # reward for re-finding a circuit
ENT = float(os.environ.get("ENT", "0.03"))           # entropy bonus (exploration)
TAG = os.environ.get("TAG", "")
MODE = os.environ.get("MODE", "")                    # "": +1 first time / REPEAT after;  "flat": +1 every time (+NOVEL
NOVEL = float(os.environ.get("NOVEL", "0"))          # first time);  "loop": LTspice efficiency reward every time (+NOVEL)
if MODE == "loop":
    import closed_loop
# discovery changes (all off by default):
GRADED = os.environ.get("GRADED", "0") == "1"       # "misses spec" scored by how close the ratio is: -0.5 .. 0
NOV = float(os.environ.get("NOV", "0"))              # novelty bonus NOV / sqrt(visits) for every converter built
RESTART = float(os.environ.get("RESTART", "0"))      # share of episodes that start from a prefix of a found circuit
ELITE = os.environ.get("ELITE", "0") == "1"          # pick the restart circuit with probability ~ exp(2 * its reward)
CLOSE = np.log(1.5)                                  # a "close" circuit: ratio within 1.5x of the target
torch.set_num_threads(1)
OBS = env.NT * env.NL + env.NT
NA = env.NL                                          # number of actions (node labels)


def done(a):
    return len(a) >= env.NT


def observe(assign):
    o = np.zeros(OBS, dtype=np.float32)
    for i, x in enumerate(assign):
        o[i * env.NL + x] = 1
    if len(assign) < env.NT:
        o[env.NT * env.NL + len(assign)] = 1
    return o



def mlp(out):
    return nn.Sequential(nn.Linear(OBS, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, out))


class Tracker:
    """Counts evaluated circuits and records when each new spec-meeting circuit is first found."""

    def __init__(self):
        self.n, self.found, self.curve, self.classes = 0, {}, [], {}
        self.hits = []                                  # (circuit number, index of the found circuit) per spec hit
        self.visits, self.keys = {}, {}                 # canonical key -> times built; assignment -> key
        self.archive, self.close = [], {}               # restart prefixes: spec-meeting and close assignments
        self.archive_w = []                             # restart weights (exp(2 * reward)), used when ELITE

    def key_of(self, assign, info):
        t = tuple(assign)
        if t not in self.keys:
            self.keys[t] = str(info["key"]) if "key" in info else str(env.checker.canonical(env.build(assign)))
        return self.keys[t]

    def novelty(self, key):
        self.visits[key] = self.visits.get(key, 0) + 1
        return NOV / np.sqrt(self.visits[key]) if NOV else 0.0

    @staticmethod
    def distance(M):
        """How far the ratio curve stays from the target, in log units (0 = reaches it)."""
        m = np.abs(np.array(M)); m = m[m > 1e-9]
        return float(np.log(10)) if m.size == 0 else float(np.min(np.abs(np.log(m / env.M_TARGET))))

    def score(self, assign):
        cls, info = env.evaluate(assign)
        self.n += 1
        self.classes[cls] = self.classes.get(cls, 0) + 1
        if cls == "meets spec":
            key = str(info["key"])
            first = key not in self.found
            if first:
                self.found[key] = {"circuit": info["circuit"], "D": info["D"], "M": info["M"], "at": self.n,
                                   "index": len(self.found), "visits": 0}
                self.curve.append(self.n)
                if MODE == "loop":
                    res = closed_loop.simulate(info["key"], info["circuit"], info["D"])
                    self.found[key]["ltspice"] = {k: v for k, v in res.items() if k != "circuit"}
            self.found[key]["visits"] += 1
            self.hits.append((self.n, self.found[key]["index"]))
            bonus = self.novelty(key)
            if MODE == "loop":
                base = closed_loop.reward(self.found[key]["ltspice"])
            elif MODE == "flat":
                base = 1.0
            else:
                base = 1.0 if first else REPEAT
            if first:
                self.archive.append(list(assign))
                self.archive_w.append(float(np.exp(2.0 * base)))
            return base + (NOVEL if first else 0.0) + bonus
        if cls == "misses spec" and (GRADED or NOV):
            r = env.REWARD[cls]
            key = self.key_of(assign, info)
            if GRADED:
                d = self.distance(info["M"])
                r = -0.5 + 0.5 * (1.0 - min(1.0, d / np.log(10)))
                if d < CLOSE and key not in self.close:
                    self.close[key] = d
                    self.archive.append(list(assign))
                    self.archive_w.append(float(np.exp(2.0 * r)))
            return r + self.novelty(key)
        return env.REWARD[cls]


def run_random(budget, seed):
    rng = np.random.default_rng(seed)
    tr = Tracker()
    while tr.n < budget:
        a = []
        while not done(a):
            a.append(int(rng.choice(np.flatnonzero(env.valid_actions(a)))))
        tr.score(a)
    return tr


def run_ppo(budget, seed, batch=128, epochs=4, clip=0.2, gamma=0.99, lam=0.95, ent=None):
    ent = ENT if ent is None else ent
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor, critic = mlp(NA), mlp(1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    tr = Tracker()
    while tr.n < budget:
        obs, acts, masks, logps, rets, advs = [], [], [], [], [], []
        for _ in range(batch):
            a, ep_obs, ep_act, ep_mask, ep_logp = [], [], [], [], []
            if RESTART and tr.archive and rng.random() < RESTART:
                if ELITE:                                                   # mostly from the best circuits found
                    w = np.array(tr.archive_w); idx = int(rng.choice(len(w), p=w / w.sum()))
                else:
                    idx = int(rng.integers(len(tr.archive)))
                base = tr.archive[idx]                                      # restart from a found circuit's prefix
                a = list(base[:int(rng.integers(3, len(base) - 2))])
            while not done(a):
                o = observe(a); m = env.valid_actions(a)
                with torch.no_grad():
                    logits = actor(torch.from_numpy(o))
                    logits[~torch.from_numpy(m)] = -1e9
                    p = torch.softmax(logits, -1).numpy().astype(np.float64)
                x = int(rng.choice(NA, p=p / p.sum()))
                ep_obs.append(o); ep_act.append(x); ep_mask.append(m); ep_logp.append(float(np.log(p[x] + 1e-12)))
                a.append(x)
            r = tr.score(a)
            with torch.no_grad():
                v = critic(torch.from_numpy(np.stack(ep_obs))).squeeze(-1).numpy()
            T = len(ep_obs)
            rew = np.zeros(T); rew[-1] = r                         # reward only for the finished circuit
            adv, last = np.zeros(T), 0.0
            for t in reversed(range(T)):
                nv = v[t + 1] if t + 1 < T else 0.0
                delta = rew[t] + gamma * nv - v[t]
                last = delta + gamma * lam * last
                adv[t] = last
            obs += ep_obs; acts += ep_act; masks += ep_mask; logps += ep_logp
            advs += list(adv); rets += list(adv + v)
        O = torch.from_numpy(np.stack(obs)); A = torch.tensor(acts); Mk = torch.from_numpy(np.stack(masks))
        LP = torch.tensor(logps, dtype=torch.float32); R = torch.tensor(rets, dtype=torch.float32)
        AD = torch.tensor(advs, dtype=torch.float32); AD = (AD - AD.mean()) / (AD.std() + 1e-8)
        for _ in range(epochs):
            logits = actor(O).masked_fill(~Mk, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(A) - LP)
            loss_pi = -torch.min(ratio * AD, torch.clamp(ratio, 1 - clip, 1 + clip) * AD).mean()
            loss_v = ((critic(O).squeeze(-1) - R) ** 2).mean()
            loss = loss_pi + 0.5 * loss_v - ent * dist.entropy().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return tr


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    wanted = os.environ.get("METHODS", "ppo" if TAG else "random,ppo").split(",")
    methods = [(m, fn) for m, fn in (("random", run_random), ("ppo", run_ppo)) if m in wanted]
    for method, fn in methods:
        t0 = time.time()
        tr = fn(budget, seed)
        res = {"method": method, "seed": seed, "budget": budget, "spec": env.SPEC, "mode": MODE,
               "repeat_reward": REPEAT, "novel_bonus": NOVEL, "entropy": ENT, "graded": GRADED, "nov": NOV,
               "restart": RESTART, "elite": ELITE, "eff_gain": os.environ.get("EFF_GAIN", "10"), "seconds": round(time.time() - t0, 1),
               "distinct_meeting_spec": len(tr.found), "distinct_close": len(tr.close), "curve": tr.curve,
               "outcomes": tr.classes, "found": tr.found, "hits": tr.hits}
        json.dump(res, open(os.path.join(env.OUT_DIR, f"results_{method}{TAG}_seed{seed}.json"), "w"), indent=1)
        print(f"{method+TAG:<12} seed {seed}: {len(tr.found)} distinct circuits meet the spec in {tr.n} built "
              f"({res['seconds']} s); first at circuit {tr.curve[0] if tr.curve else '-'}; outcomes {tr.classes}",
              flush=True)


if __name__ == "__main__":
    main()
