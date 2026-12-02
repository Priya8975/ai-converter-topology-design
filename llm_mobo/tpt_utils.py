"""
TPT Utilities — Topology-Performance Table
==========================================
Standalone module. No LTspice dependency.

Import and pass in your own simulate_fn callable.
"""


def generate_tpt(
    best_params: dict,
    param_bounds: dict,
    simulate_fn,
    delta_frac: float = 0.05,
) -> list[dict]:
    print("\n" + "=" * 60)
    print("TOPOLOGY-PERFORMANCE TABLE (TPT)")
    print("=" * 60)
    print("(Effect of increasing each parameter on each metric)\n")

    baseline = simulate_fn(best_params)
    if baseline is None:
        print("[Error] Baseline simulation failed. Cannot generate TPT.")
        return []

    metric_names = list(baseline.keys())

    header = f"{'Parameter':<20}" + "".join(f"{m:>15}" for m in metric_names)
    print(header)
    print("-" * len(header))

    tpt_data = []

    for pname, pval in best_params.items():
        if pname not in param_bounds:
            continue
        lo, hi = param_bounds[pname]
        delta = delta_frac * (hi - lo)
        perturbed_val = min(pval + delta, hi)

        perturbed_params = dict(best_params)
        perturbed_params[pname] = perturbed_val

        perturbed_metrics = simulate_fn(perturbed_params)
        if perturbed_metrics is None:
            print(f"  {pname:<20} [simulation failed]")
            continue

        row = {"param": pname}
        line = f"{pname:<20}"

        for metric in metric_names:
            base_val = baseline[metric]
            pert_val = perturbed_metrics[metric]
            diff = pert_val - base_val
            threshold = 0.01 * abs(base_val) if base_val != 0 else 0.01

            if diff > threshold:
                symbol = "↑"
            elif diff < -threshold:
                symbol = "↓"
            else:
                symbol = "−"

            row[metric] = symbol
            line += f"{symbol:>15}"

        tpt_data.append(row)
        print(line)

    print()
    print("↑ = increases with parameter | ↓ = decreases | − = negligible")
    return tpt_data


def _spearman(x, y):
    import numpy as np
    n = len(x)
    if n < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    d = rx - ry
    return float(1 - 6 * np.sum(d ** 2) / (n * (n ** 2 - 1)))


def generate_global_tpt(
    trials: list[dict],
    param_names: list[str],
    metric_names: list[str],
    study=None,
) -> list[dict]:
    import numpy as np

    importances_by_metric = {}
    if study is not None:
        try:
            import optuna
            for i, metric in enumerate(metric_names):
                imps = optuna.importance.get_param_importances(
                    study, target=lambda t, i=i: t.values[i]
                )
                importances_by_metric[metric] = imps
        except Exception:
            pass

    print("\n" + "=" * 60)
    print("GLOBAL TOPOLOGY-PERFORMANCE TABLE (TPT)")
    print("=" * 60)
    print("(Spearman correlation direction" + (", fANOVA importance magnitude" if importances_by_metric else "") + ")\n")

    col_w = 22 if importances_by_metric else 15
    header = f"{'Parameter':<20}" + "".join(f"{m:>{col_w}}" for m in metric_names)
    print(header)
    print("-" * len(header))

    tpt_data = []

    for pname in param_names:
        param_vals = np.array([float(t[pname]) for t in trials])
        row  = {"param": pname}
        line = f"{pname:<20}"

        for metric in metric_names:
            metric_vals = np.array([float(t[metric]) for t in trials])
            r = _spearman(param_vals, metric_vals)

            if r > 0.1:
                symbol = "↑"
            elif r < -0.1:
                symbol = "↓"
            else:
                symbol = "−"

            if metric in importances_by_metric:
                imp = importances_by_metric[metric].get(pname, 0.0)
                cell = f"{symbol} ({imp:.2f})"
            else:
                cell = symbol

            row[metric] = symbol
            row[f"{metric}_corr"] = round(r, 3)
            line += f"{cell:>{col_w}}"

        tpt_data.append(row)
        print(line)

    print()
    print("↑ = positive correlation | ↓ = negative | − = negligible (|r| < 0.1)")
    if importances_by_metric:
        print("Values in parentheses = fANOVA importance (0–1)")
    return tpt_data


def check_requirements_and_suggest_prompt(
    best_params: dict,
    param_bounds: dict,
    requirements: dict,
    simulate_fn,
    tpt_data: list[dict],
) -> str | None:
    metrics = simulate_fn(best_params)
    if metrics is None:
        print("[Error] Cannot check requirements — simulation failed.")
        return None

    print("\n" + "=" * 60)
    print("REQUIREMENTS CHECK")
    print("=" * 60)

    unmet = []
    for metric, (op, target) in requirements.items():
        actual = metrics.get(metric)
        if actual is None:
            print(f"  {metric}: not measured  [SKIP]")
            continue

        if op == ">=" and actual < target:
            met = False
        elif op == "<=" and actual > target:
            met = False
        else:
            met = True

        status = "PASS" if met else "FAIL"
        print(f"  {metric}: {actual:.6g} (target {op} {target})  [{status}]")
        if not met:
            unmet.append((metric, actual, op, target))

    if not unmet:
        print("\nAll requirements met!")
        return None

    print("\n" + "=" * 60)
    print("SUGGESTED LLM FEEDBACK PROMPT")
    print("=" * 60)

    param_str = ", ".join(f"{k} = {v:.6g}" for k, v in best_params.items())
    prompt = (
        f"The current power converter circuit has the following optimized parameters:\n"
        f"  {param_str}\n\n"
        f"After Bayesian optimization, the following requirements are NOT met:\n"
    )
    for metric, actual, op, target in unmet:
        prompt += f"  - {metric}: achieved {actual:.6g}, required {op} {target}\n"

    prompt += "\nFrom the Topology-Performance Table (sensitivity analysis):\n"
    for metric, actual, op, target in unmet:
        related = [
            f"    - {row['param']}: {row[metric]}"
            for row in tpt_data
            if metric in row and row[metric] != "−"
        ]
        if related:
            prompt += f"\n  {metric} is affected by:\n" + "\n".join(related) + "\n"

    prompt += (
        "\nSuggest incremental circuit topology modifications to improve "
        "the unmet performance metrics. Only suggest small changes — "
        "do not redesign the entire topology."
    )

    print(prompt)
    return prompt
