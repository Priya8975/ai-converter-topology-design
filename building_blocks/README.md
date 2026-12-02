# Building-block synthesis of converters

A converter is built from a bag of loose parts (two-way switches, inductors, capacitors) by choosing a node for every
part terminal. A physics checker decides, without simulation, whether the wiring is a converter and what its
conversion ratio M(D) is. A reinforcement-learning agent searches for wirings that meet a specification; random
building and exhaustive enumeration are the baselines; the circuits found are simulated in LTspice.
Thesis Chapters 6 (method) and 7 (experiments).

## Files

| File | Purpose |
|---|---|
| `checker_general.py` | General checker: nodal analysis in both switch positions, volt-second and charge balance, M(D) on a duty-cycle grid, closed form by rational fit, canonical form of a circuit |
| `checker_extended.py` | Extended checker: the same with capacitor loops allowed (switched-capacitor stages) |
| `validate_checker.py`, `test_checker_extended.py` | Known-answer validation and tests |
| `env.py` | Specifications, bags of parts, building rules, the specification test and the reward classes |
| `rl_search.py` | The agent (PPO actor and critic) and random building |
| `enumerate_spec.py`, `enumerate_spec_extended.py` | Every wiring of a specification's bag through the checker (one-switch bag) |
| `enumerate_bag.py` | Exhaustive enumeration of any bag in parallel, with the complete answer for a specification; exact count of wirings |
| `count_space.py` | Number of wirings of a specification's bag and outcome shares of random building |
| `reduce_idle.py` | Functional circuits: idle parts removed |
| `families.py` | Closed forms of M(D) found by a group of runs |
| `ltspice_sim.py`, `simulate_found.py` | LTspice simulation of the circuits found |
| `closed_loop.py`, `analyze_build.py` | Simulated efficiency in the reward, and what the agent builds under it |
| `plot_runs.py`, `plot_discovery.py`, `plot_switch.py` | Figures 7.1, 7.3, 7.5 and 7.6 |

A circuit is written as

```python
{"switches": [(common, node_during_D, node_during_1_minus_D), ...],
 "passives": [("L" or "C", a, b), ...],
 "load": (pos, neg)}          # nodes: "0" ground, "vin" source, any other name internal
```

## Reproducing the thesis

All commands are run in this folder. Results are written to `results/<SPEC>/`; the saved files there are the runs
reported in the thesis.

**Checker validation (Table 7.1)**

```
python validate_checker.py
python test_checker_extended.py
```

**12 V to 24 V, one switch, two inductors, one capacitor (Tables 7.2 and 7.3, Figure 7.1)**

```
MAX_INTERNAL=5 python enumerate_bag.py count 1,2,1                 # 6,331,328 wirings
SPEC=12to24 python enumerate_spec.py                               # complete answer: 444 distinct circuits
CHECKER=extended SPEC=12to24 python enumerate_spec_extended.py     # with capacitor loops: 516
SPEC=12to24 ENT=0.03 TAG=_explore METHODS=ppo python rl_search.py 30000 0      # seeds 0, 1, 2
SPEC=12to24 METHODS=random python rl_search.py 30000 0                         # seeds 0, 1, 2
SPEC=12to24 RANDOM_PAT="results_random_seed*.json" PPO_PAT="results_ppo_explore_seed*.json" python plot_runs.py fig_7_1.png
```

**48 V to 5 V, two switches, two inductors, one capacitor (Tables 7.4 to 7.7, Figures 7.3 and 7.5)**

```
python enumerate_bag.py count 2,2,1                                            # 1,819,305,568 wirings
SPEC=48to5 ENT=0.03 TAG=_explore python rl_search.py 60000 0                   # agent and random, seeds 0 to 4
SPEC=48to5 ENT=0.10 TAG=_ent10 METHODS=ppo python rl_search.py 60000 0         # seeds 0 to 4
SPEC=48to5 ENT=0.10 GRADED=1 NOV=0.3 TAG=_gn METHODS=ppo python rl_search.py 60000 0
SPEC=48to5 ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 TAG=_disc METHODS=ppo python rl_search.py 60000 0
GT_SPEC=48to5 LIMIT=2000000000 python enumerate_bag.py run 2,2,1               # complete answer, about ten hours on eight cores
SPEC=48to5 python plot_discovery.py fig_7_5.png "no changes=results_ppo_ent10_seed*.json" \
    "graded ratio + novelty bonus=results_ppo_gn_seed*.json" "+ restarts from found circuits=results_ppo_disc_seed*.json"
```

**Efficiency in the reward (Section 7.4, Figure 7.6); needs LTspice**

```
SPEC=48to5 ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 MODE=flat NOVEL=0.5 TAG=_discflat METHODS=ppo python rl_search.py 60000 0
SPEC=48to5 ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 MODE=loop NOVEL=0.5 TAG=_discloop METHODS=ppo python rl_search.py 60000 0
SPEC=48to5 ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 MODE=loop NOVEL=0.5 EFF_GAIN=40 TAG=_loop40 METHODS=ppo python rl_search.py 60000 0
SPEC=48to5 ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 MODE=loop NOVEL=0.5 EFF_GAIN=40 ELITE=1 TAG=_elite40 METHODS=ppo python rl_search.py 60000 0   # seeds 0 to 9
SPEC=48to5 python analyze_build.py discflat discloop loop40 elite40
SPEC=48to5 python plot_switch.py fig_7_6.png 3 "control: +1 for any working circuit=discflat" \
    "efficiency in the reward (weight 10)=discloop" "weight 40 + restarts from the best circuits=elite40"
```

The 12 V to 24 V control and loop runs use `SPEC=12to24 ENT=0.03 MODE=flat` (or `loop`) `NOVEL=0.5` with tags `_flat`
and `_loop`.

**48 V to 1 V and the search with capacitor loops (Section 7.6, Table 7.9)**

```
SPEC=48to1 ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 NOVEL=0.5 TAG=_disc METHODS=ppo python rl_search.py 60000 0     # seeds 0 to 4
CHECKER=extended NO_OUTPUT=1 SPEC=48to5_h ENT=0.10 GRADED=1 NOV=0.3 RESTART=0.3 NOVEL=0.5 TAG=_loops METHODS=ppo python rl_search.py 60000 0
```

and the same with `SPEC=48to5_x` and `SPEC=48to1_x`. `CHECKER=extended python enumerate_bag.py run 2,1,2` samples two
million wirings of the bag of the hybrid switched-capacitor buck converter.

**LTspice simulation of the circuits found (Tables 7.5 and 7.9, Figures 7.2 and 7.4)**

```
SPEC=12to24 python simulate_found.py 100        # load sized for 100 W
SPEC=48to5  python simulate_found.py 50
SPEC=48to1  python simulate_found.py 10
```

**Functional circuits (Table 7.8)**

```
python reduce_idle.py 12to24 48to5 48to1
```

## Saved results

| Folder | Files |
|---|---|
| `results/12to24/` | `ground_truth.json` (444 circuits), `ground_truth_extended.json` (516), the three agent and three random runs, the control and loop runs, `ltspice_found.json` (all 444), `ltspice_found_extended.json` (the 72 added by the extended checker) |
| `results/48to5/` | runs tagged `explore` and `ent10` (basic), `gn` and `disc` (discovery changes), `discflat`, `discloop`, `loop40`, `elite40`, `elite40long` (efficiency in the reward), `random_explore`; `ltspice_found.json`; `ltspice_cache/` (simulations made inside the loop) |
| `results/48to1/`, `results/48to5_h/`, `results/48to5_x/`, `results/48to1_x/` | runs and LTspice results of Section 7.6 |
| `results/enumeration/` | `1S2L1C_mi5_gt12to24.json`, `2S2L1C_gt48to5.json` (complete answers), `2S1L2C_extended.json` (two-million sample) |
| `results/functional/`, `results/validation/` | functional counts and checker validation |

## Notes

- **Specification test.** A circuit meets the specification if M(D) = Vout/Vin for a duty cycle inside the allowed
  range. The crossing is found by linear interpolation between grid points 0.05 apart and accepted if the ratio there
  is within 2 % of the target. The test is conservative: a ratio that is strongly curved between two grid points can
  reach the target and still fail. The search and the enumeration use the same test.
- **Reward.** -1 loose end, short or open inductor; -0.5 solvable circuit that is not a converter; -0.2 converter with
  the wrong ratio; +1 the first time a circuit meets the specification and 0 for a repeat. `NOVEL` adds a first-time
  bonus; it is 0 in the basic and discovery runs for 48 V to 5 V and 12 V to 24 V, and 0.5 in the runs with efficiency
  in the reward, for 48 V to 1 V and with capacitor loops.
- **Runs are deterministic** for a given seed and settings, so the commands above reproduce the saved result files.
