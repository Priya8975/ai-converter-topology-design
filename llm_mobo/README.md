# Topology-Performance Table

`tpt_utils.py` is the Topology-Performance Table (TPT) module of the LLM-guided design framework of Chapter 4
(published at IEEE MWSCAS 2026, "Automated Design of Hybrid Switched-Capacitor Converters via Bayesian-Optimized LLM
Prompting"). It has no simulator dependency: pass it your own simulation function.

| Function | What it does | Thesis section |
|---|---|---|
| `generate_global_tpt` | For every parameter and metric: the direction (Spearman rank correlation over the trials) and, when an Optuna study is given, the fANOVA importance | 4.7.2 to 4.7.4 |
| `generate_tpt` | Local table: each parameter is raised by 5 % of its range around the best design and the change of each metric is marked | 4.7.6 |
| `check_requirements_and_suggest_prompt` | Checks the best design against the requirements and writes the feedback prompt for the language model | 4.7.6 |

The optimization scripts, netlists and trial logs of that work are not part of this repository; the paper describes
them.
