"""
benchmark_runner.py - Task 2.3 model-comparison benchmark
CSE 445 Assignment 3, Problem 2 | Khondker Tamzidur Rahman (2221969642)

1. Gives the ReAct agent ONE natural-language prompt asking it to evaluate
   3 algorithms x 2 datasets with 5-fold cross-validation and to write a
   Markdown summary table.
2. Collects every cross_validate_model observation the agent produced and
   rebuilds the table from those raw numbers (so the report never depends on
   numbers the LLM may have mistyped), then checks the LLM's own numbers.
3. Adds the statistics: mean, sample std, 95% t-interval, and paired tests on
   the identical folds (plain paired t-test and Nadeau-Bengio corrected t-test).

Output: logs/benchmark_trace.txt, benchmark_results.md, benchmark_results.json
"""

import json
import math
import re
from itertools import product

import numpy as np
from scipy import stats

from react_agent import run_agent_loop

DATASETS = ["iris", "wine"]
MODELS = ["svc", "random_forest", "decision_tree"]
NAMES = {"svc": "SVC (RBF kernel)", "random_forest": "Random Forest", "decision_tree": "Decision Tree"}

BENCHMARK_PROMPT = (
    "Benchmark three algorithms (svc, random_forest, decision_tree) on two datasets (iris, wine). "
    "Call cross_validate_model with cv 5 once for each of the 6 dataset/algorithm combinations. "
    "After all 6 results, write the Final Answer as a Markdown table with the columns "
    "| Dataset | Algorithm | Mean CV accuracy | Std | 95% CI |, then state the best algorithm "
    "for each dataset and whether the gaps are larger than the standard deviations."
)


def corrected_paired_t(a, b, k=5):
    """Nadeau & Bengio (2003) corrected resampled t-test for k-fold CV.
    With k folds the test/train size ratio is 1/(k-1)."""
    d = np.asarray(a) - np.asarray(b)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / math.sqrt((1 / k + 1 / (k - 1)) * var)
    return t, 2 * stats.t.sf(abs(t), k - 1)


def main():
    res = run_agent_loop(BENCHMARK_PROMPT, max_iterations=14, log_path="logs/benchmark_trace.txt")

    cv = {}
    for r in res["records"]:
        if r["tool"] == "cross_validate_model" and r["ok"]:
            o = r["result"]
            cv[(o["dataset"], o["model"])] = o
    missing = [c for c in product(DATASETS, MODELS) if c not in cv]

    lines = ["# Benchmark results: 3 algorithms x 2 datasets (5-fold stratified CV)", "",
             "Prompt given to the agent:", "", f"> {BENCHMARK_PROMPT}", "",
             f"Agent: {len(res['llm_stats'])} LLM calls, {len(res['records'])} tool calls, "
             f"{res['errors']} tool errors, {res['recoveries']} self-healed retries.",
             f"Combinations completed by the agent: {6 - len(missing)}/6"
             + (f" (missing: {missing})" if missing else ""), "",
             "## 1. Table written by the agent (raw LLM output)", "",
             res["final_answer"] or "_The agent did not produce a Final Answer._", "",
             "## 2. Verified table (rebuilt from the tool observations)", "",
             "| Dataset | Algorithm | Fold accuracies | Mean | Std (ddof=1) | 95% CI |",
             "|---|---|---|---|---|---|"]
    for d, m in product(DATASETS, MODELS):
        if (d, m) in cv:
            o = cv[(d, m)]
            lines.append(f"| {d} | {NAMES[m]} | {', '.join(f'{v:.3f}' for v in o['fold_scores'])} | "
                         f"**{o['mean_accuracy'] * 100:.2f}%** | {o['std'] * 100:.2f}% | "
                         f"[{o['ci95'][0] * 100:.1f}%, {o['ci95'][1] * 100:.1f}%] |")

    # ---- check numbers quoted by the LLM against the observations
    quoted = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", res["final_answer"] or "")]
    def _quoted(mean):
        return any(abs(q - mean) < 6e-4 or abs(q - mean * 100) < 0.06 for q in quoted)
    means_found = sum(_quoted(o["mean_accuracy"]) for o in cv.values())
    lines += ["", f"Number check: {means_found}/{len(cv)} verified mean accuracies appear in the "
              "agent's own table (as a fraction or a percentage).", ""]

    # ---- paired comparisons on identical folds
    lines += ["## 3. Paired comparison against the best model on each dataset", "",
              "| Dataset | Best | vs | Mean gap | paired t (p) | corrected t (p) |",
              "|---|---|---|---|---|---|"]
    summary = {}
    for d in DATASETS:
        avail = [m for m in MODELS if (d, m) in cv]
        if len(avail) < 2:
            continue
        best = max(avail, key=lambda m: cv[(d, m)]["mean_accuracy"])
        summary[d] = best
        for m in avail:
            if m == best:
                continue
            a, b = cv[(d, best)]["fold_scores"], cv[(d, m)]["fold_scores"]
            t1, p1 = stats.ttest_rel(a, b) if np.any(np.subtract(a, b)) else (0.0, 1.0)
            t2, p2 = corrected_paired_t(a, b)
            gap = (np.mean(a) - np.mean(b)) * 100
            lines.append(f"| {d} | {NAMES[best]} | {NAMES[m]} | {gap:+.2f} pp | "
                         f"{t1:.2f} ({p1:.3f}) | {t2:.2f} ({p2:.3f}) |")
    lines += ["", "pp = percentage points. p < 0.05 would mean the gap is unlikely to be fold noise; "
              "the corrected test (Nadeau & Bengio, 2003) widens the variance because CV training "
              "sets overlap, so it is the more honest of the two.", ""]

    with open("benchmark_results.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    with open("benchmark_results.json", "w") as f:
        json.dump({"prompt": BENCHMARK_PROMPT, "final_answer": res["final_answer"],
                   "cv": {f"{d}/{m}": o for (d, m), o in cv.items()}, "missing": missing,
                   "best": summary, "errors": res["errors"], "recoveries": res["recoveries"]},
                  f, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
