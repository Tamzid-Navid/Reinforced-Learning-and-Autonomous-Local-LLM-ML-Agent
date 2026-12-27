"""
latency_benchmark.py - local LLM latency benchmark for the report
CSE 445 Assignment 3, Problem 2 | Khondker Tamzidur Rahman (2221969642)

Measures, for llama3.2:3b served by Ollama:
  * cold start  : first request after the model is unloaded (includes loading weights)
  * warm, short : 5 requests with a one-line prompt
  * warm, ReAct : 5 requests with the full ReAct system prompt + a user query
Ollama reports load / prompt-eval / generation durations in nanoseconds; those
are converted to seconds and tokens per second.
Output: latency_results.md, latency_results.json
"""
import json
import platform
import statistics as st
import subprocess
import time

import requests

from react_agent import MODEL_NAME, SYSTEM_PROMPT

URL = "http://127.0.0.1:11434/api/chat"


def ask(messages, keep_alive="10m"):
    t0 = time.perf_counter()
    r = requests.post(URL, json={"model": MODEL_NAME, "messages": messages, "stream": False,
                                 "keep_alive": keep_alive,
                                 "options": {"temperature": 0.1, "seed": 42, "num_ctx": 8192,
                                             "num_predict": 64}}, timeout=600).json()
    wall = time.perf_counter() - t0
    return {"wall_s": wall, "load_s": r["load_duration"] / 1e9,
            "prompt_tokens": r.get("prompt_eval_count", 0),
            "prompt_tok_s": r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1) / 1e9, 1e-9),
            "gen_tokens": r.get("eval_count", 0),
            "gen_tok_s": r.get("eval_count", 0) / max(r.get("eval_duration", 1) / 1e9, 1e-9)}


def row(name, runs):
    f = lambda k: f"{st.mean(r[k] for r in runs):.2f}" + (  # noqa: E731
        f" ± {st.stdev(r[k] for r in runs):.2f}" if len(runs) > 1 else "")
    return (f"| {name} | {len(runs)} | {f('wall_s')} | {f('load_s')} | "
            f"{st.mean(r['prompt_tokens'] for r in runs):.0f} | {f('prompt_tok_s')} | {f('gen_tok_s')} |")


if __name__ == "__main__":
    short = [{"role": "user", "content": "In one sentence, what is cross-validation?"}]
    react = [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": "User Query: Summarize the iris dataset."}]

    requests.post(URL, json={"model": MODEL_NAME, "messages": [], "keep_alive": 0})  # unload
    time.sleep(3)
    cold = [ask(short)]
    warm_short = [ask(short) for _ in range(5)]
    warm_react = [ask(react) for _ in range(5)]

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                          text=True).stdout.strip() if platform.system() == "Darwin" else platform.processor()
    ver = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    lines = [f"# Local LLM latency ({MODEL_NAME}, Q4_K_M, Ollama)", "",
             f"Host: {platform.system()} {platform.release()} {platform.machine()}, {chip}; {ver}", "",
             "| Scenario | Runs | Wall time (s) | Load (s) | Prompt tokens | Prompt eval (tok/s) | Generation (tok/s) |",
             "|---|---|---|---|---|---|---|",
             row("Cold start (model not in memory)", cold),
             row("Warm, short prompt", warm_short),
             row("Warm, full ReAct system prompt", warm_react), "",
             "Generation capped at 64 tokens per request; values are mean ± sample std."]
    open("latency_results.md", "w").write("\n".join(lines) + "\n")
    json.dump({"cold": cold, "warm_short": warm_short, "warm_react": warm_react},
              open("latency_results.json", "w"), indent=2)
    print("\n".join(lines))
