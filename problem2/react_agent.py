"""
react_agent.py - local-LLM ReAct controller with self-healing tool calls
CSE 445 Assignment 3, Problem 2 | Khondker Tamzidur Rahman (2221969642)

Loop:  Thought -> Action -> Action Input -> Observation -> ... -> Final Answer

The LLM (llama3.2:3b served by Ollama on http://127.0.0.1:11434) writes the
Thought / Action / Action Input text. This controller
  1. parses the Action and its JSON arguments (tolerant to small format slips),
  2. runs the matching Python tool from ml_tools.AVAILABLE_TOOLS,
  3. feeds the result back as an "Observation:" line, and
  4. when a tool fails, classifies the failure (NaN loss, shape mismatch,
     invalid parameter, unknown tool, bad JSON) and returns a recovery hint,
     so the LLM can reason about the error and retry with corrected arguments.

Usage:
    python react_agent.py                          # the assignment's default task
    python react_agent.py "your question" --log logs/my_trace.txt
"""

import argparse
import ast
import difflib
import inspect
import json
import platform
import re
import sys
import time
from datetime import datetime

import requests

import ml_tools
from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"   # role-separated turns work better for a 3B model
MODEL_NAME = "llama3.2:3b"
MAX_ACTIONS_PER_STEP = 6     # cap on Action blocks executed from one LLM reply

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems by thinking step by step and calling tools.
Datasets available: iris, wine, breast_cancer.

TOOLS (call exactly one tool per step):
1. load_dataset_summary(dataset_name) -> samples, features, classes, class balance.
2. train_sklearn_model(dataset_name, model_type, test_size=0.2) -> test accuracy + 5-fold CV.
   model_type: decision_tree | logistic_regression | random_forest | svc | knn
3. train_pytorch_mlp(dataset_name, hidden_dim=32, epochs=50, lr=0.01) -> baseline PyTorch MLP.
4. tune_hyperparameters(dataset_name, model_type="svc", search="grid", cv=5, n_iter=20)
   model_type: svc | decision_tree ; search: grid (GridSearchCV) | random (RandomizedSearchCV).
5. reduce_features(dataset_name, method="pca", n_components=2, classifier="logistic_regression")
   method: pca | sfs (sequential feature selection). Compares against using all features.
6. train_deep_pytorch(dataset_name, hidden_dims=[64, 32], dropout=0.3, lr=0.001, epochs=100,
   batch_size=32, scheduler="step", optimizer="adam", batchnorm=true, input_dim=null)
   Deep MLP with BatchNorm1d, Dropout and a learning-rate scheduler (step | cosine | plateau).
7. cross_validate_model(dataset_name, model_type, cv=5) -> fold scores, mean, std, 95% CI.
8. predict_sample(dataset_name, model_type="random_forest", sample=[...]) -> predicted class.

FORMAT. To use a tool write exactly:
Thought: your reasoning about what to do next
Action: tool_name
Action Input: {"param_name": "value"}

Then STOP and wait. The system will reply with "Observation: ...".
Action Input must be valid JSON with double quotes.

If an Observation says TOOL ERROR, read the error and the recovery hint, explain the cause
in your next Thought, and call the tool again with corrected arguments. Never repeat the
exact same failing call.

When all needed observations are collected, write:
Thought: I have gathered all necessary experimental data.
Final Answer: your analysis. Use ONLY numbers that appear in the Observations.

RULES: never call the same tool with the same arguments twice; after each Observation move
on to the next part of the user's task; finish with a Final Answer once every part is done.

EXAMPLE (iris, not the real task):
Thought: I need the k-NN accuracy on iris.
Action: train_sklearn_model
Action Input: {"dataset_name": "iris", "model_type": "knn"}
(system) Observation: {"model": "knn", "test_accuracy": 0.9333, ...}
Thought: I have gathered all necessary experimental data.
Final Answer: k-NN reaches 93.33% test accuracy on iris.
"""

DEFAULT_TASK = ("Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
                "compare their accuracies, and recommend the best model for clinical screening.")


# ======================================================================= LLM
def query_local_llm(messages: list, stats: list) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.1, "seed": 42, "num_ctx": 8192, "num_predict": 512,
                    "stop": ["Observation:", "\nObservation"]},
    }
    t0 = time.perf_counter()
    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    wall = time.perf_counter() - t0
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")
    data = response.json()
    s = {"wall_s": wall,
         "load_s": data.get("load_duration", 0) / 1e9,
         "prompt_tokens": data.get("prompt_eval_count", 0),
         "prompt_s": data.get("prompt_eval_duration", 0) / 1e9,
         "gen_tokens": data.get("eval_count", 0),
         "gen_s": data.get("eval_duration", 0) / 1e9}
    s["tok_per_s"] = s["gen_tokens"] / s["gen_s"] if s["gen_s"] else 0.0
    stats.append(s)
    return data.get("message", {}).get("content", "")


# ======================================================================= parsing
# the tool name must be the only word on the Action line (or be followed by "(")
ACTION_RE = re.compile(r"Action[ \t]*:[ \t]*`*[ \t]*([A-Za-z_][A-Za-z0-9_]*)`*[ \t]*(?=\(|\r?\n|$)")
INPUT_RE = re.compile(r"Action\s*Input\s*:", re.IGNORECASE)


def _balanced_json(text: str, start: int):
    """Return the {...} block that starts at or after `start` (handles nesting)."""
    i = text.find("{", start)
    if i < 0:
        return None
    depth, in_str, esc = 0, False, False
    for j in range(i, len(text)):
        ch = text[j]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return None


def parse_arguments(raw: str) -> dict:
    """json.loads first; fall back to Python-literal syntax (single quotes, True/None)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", raw)))
    value = ast.literal_eval(fixed)          # raises ValueError/SyntaxError if hopeless
    if not isinstance(value, dict):
        raise ValueError("Action Input is not a JSON object")
    return value


def _call_to_json(line: str):
    """Small models often write `Action: tool(dataset_name="iris", cv=5)`.
    Convert the keyword arguments of that call into a JSON string."""
    try:
        call = ast.parse(line.split(":", 1)[1].strip().strip("`"), mode="eval").body
        if isinstance(call, ast.Call):
            return json.dumps({k.arg: ast.literal_eval(k.value) for k in call.keywords})
    except (SyntaxError, ValueError):
        pass
    return None


def parse_llm_output(text: str):
    """Returns ("final", answer) | ("actions", [(name, raw_args_or_None), ...]) | ("none",).

    A 3B model sometimes writes several Thought/Action blocks in one reply instead of
    stopping after the first. Every Action written before any "Final Answer" is
    collected and executed in order; text after it (an invented answer) is ignored."""
    fa = text.find("Final Answer:")
    acts = [m for m in ACTION_RE.finditer(text) if fa < 0 or m.start() < fa]
    if acts:
        found = []
        for i, act in enumerate(acts):
            end = acts[i + 1].start() if i + 1 < len(acts) else (fa if fa >= 0 else len(text))
            seg = text[act.end():end]
            m = INPUT_RE.search(seg)
            raw = _balanced_json(seg, m.end()) if m else None
            if raw is None and seg[:1] == "(":
                raw = _call_to_json(text[act.start():].split("\n")[0])
            found.append((act.group(1), raw))
        return ("actions", found[:MAX_ACTIONS_PER_STEP])
    if fa >= 0:
        return ("final", text[fa + len("Final Answer:"):].strip())
    return ("none",)


# ======================================================================= self-healing
def _n_features(args):
    try:
        _, data = ml_tools._load(args.get("dataset_name", ""))
        return data.data.shape[1]
    except Exception:
        return None


def classify_error(tool: str, args: dict, exc: Exception):
    """Map an exception to (category, recovery hint)."""
    msg = f"{type(exc).__name__}: {exc}"
    low = msg.lower()
    if isinstance(exc, FloatingPointError) or "nan" in low or "inf " in low:
        lr = float(args.get("lr", 0.001) or 0.001)
        return "NAN_LOSS", (f"Training diverged. Lower the learning rate at least 100x "
                            f"(lr={lr} -> try lr={min(lr / 1000, 0.01):g}), or set batchnorm=true / "
                            f"optimizer=\"adam\" to stabilise the gradients.")
    if "shape" in low or "cannot be multiplied" in low or "features, but" in low:
        p = _n_features(args)
        extra = f"Dataset '{args.get('dataset_name')}' has {p} features. " if p else ""
        return "SHAPE_MISMATCH", (extra + "The input width does not match the data. Remove "
                                  "input_dim (it is inferred automatically) or set it to the "
                                  "feature count; a sample must contain exactly that many values. "
                                  "Call load_dataset_summary if you need the feature names.")
    if isinstance(exc, TypeError) and "argument" in low:
        params = list(inspect.signature(AVAILABLE_TOOLS[tool]).parameters)
        return "INVALID_ARGUMENT", f"Valid parameters for {tool} are: {params}."
    if isinstance(exc, ValueError):
        mt = str(args.get("model_type", "")).lower()
        if "model_type" in low and any(w in mt for w in ("mlp", "pytorch", "deep", "neural", "nn")):
            return "INVALID_PARAMETER", ("Neural networks are not sklearn models: their accuracy comes "
                                         "from train_deep_pytorch / train_pytorch_mlp (already reported "
                                         "as test_accuracy). Do not cross-validate them; use the "
                                         "existing result.")
        return "INVALID_PARAMETER", ("A parameter value is outside its allowed range. Use one of "
                                     "the valid values listed in the error message.")
    return "TOOL_EXCEPTION", "Check the arguments against the tool description and retry."


# ======================================================================= agent loop
class Tee:
    """Print to the terminal and to a log file at the same time."""

    def __init__(self, path=None):
        self.f = open(path, "w", encoding="utf-8") if path else None

    def __call__(self, *parts, end="\n"):
        text = " ".join(str(p) for p in parts) + end
        sys.stdout.write(text)
        sys.stdout.flush()
        if self.f:
            self.f.write(text)
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


class ToolRunner:
    """Executes tool calls and owns the self-healing state of one agent run."""

    def __init__(self, user_query, out):
        self.q, self.out = user_query, out
        self.records, self.errors, self.recoveries = [], 0, 0
        self.failed, self.done = set(), {}
        self.duplicates = 0
        self.last_error_tool = None

    def _error(self, category, text):
        self.errors += 1
        self.out(f"Observation: TOOL ERROR [{category}] {text}")
        return f"TOOL ERROR [{category}] {text}"

    def run(self, tool, raw):
        """Returns (observation_text, succeeded, healed)."""
        try:
            if raw is None:
                raise ValueError("no JSON object after 'Action Input:'")
            kwargs = parse_arguments(raw)
        except (ValueError, SyntaxError) as e:
            return self._error("BAD_JSON", f"Could not parse Action Input ({e}). Recovery hint: "
                               'write it as JSON, e.g. {"dataset_name": "iris"}.'), False, False

        if tool not in AVAILABLE_TOOLS:
            guess = difflib.get_close_matches(tool, AVAILABLE_TOOLS, n=1)
            return self._error("UNKNOWN_TOOL", f"'{tool}' does not exist. Recovery hint: "
                               f"{'did you mean ' + guess[0] + '? ' if guess else ''}"
                               f"Valid tools: {list(AVAILABLE_TOOLS)}."), False, False

        sig = tool + json.dumps(kwargs, sort_keys=True)
        if sig in self.failed:                      # identical retry of a failed call
            self.out("[self-healing] blocked an identical retry of a failed call")
            self.duplicates += 1
            extra = (" If you cannot fix it, skip this step and write the Final Answer with the "
                     "results you already have." if self.duplicates >= 2 else "")
            return self._error("REPEATED_FAILURE", "This exact call already failed and was not "
                               "executed again. Recovery hint: change the arguments as the "
                               "previous hint suggested." + extra), False, False
        if sig in self.done:                        # loop guard for successful calls
            self.duplicates += 1
            self.out("[loop guard] duplicate call skipped; re-showing the stored result")
            ran = [r["tool"] for r in self.records if r["ok"]]
            text = (f"You already ran this exact call, so it was not run again. Its result was: "
                    f"{self.done[sig]} . Tools already completed: {ran}. Do NOT repeat calls.")
            text += (" You have repeated calls several times, which means you already have the "
                     "data: write the Final Answer NOW." if self.duplicates >= 2 else
                     " Continue with the NEXT part of the task, or give the Final Answer if every "
                     "part is done.")
            self.out(f"Observation: {text}")
            return text, False, False

        t0 = time.perf_counter()
        try:
            result = AVAILABLE_TOOLS[tool](**kwargs)
        except Exception as e:  # noqa: BLE001 - every tool failure becomes an observation
            self.failed.add(sig)
            self.last_error_tool = tool
            category, hint = classify_error(tool, kwargs, e)
            self.records.append({"tool": tool, "args": kwargs, "ok": False, "error": str(e),
                                 "category": category})
            self.out(f"[self-healing] caught {category}; returning the error to the LLM")
            return self._error(category, f"{type(e).__name__}: {e}\nRecovery hint: {hint}"), False, False

        self.records.append({"tool": tool, "args": kwargs, "ok": True, "result": json.loads(result)})
        self.done[sig] = result
        healed = self.last_error_tool == tool
        if healed:
            self.recoveries += 1
            self.last_error_tool = None
            self.out(f"[self-healing] retry of {tool} succeeded with corrected arguments")
        self.out(f"Observation: {result}")
        self.out(f"[tool {tool} ran in {time.perf_counter() - t0:.2f}s]")
        return result, True, healed


def run_agent_loop(user_query: str, max_iterations: int = 10, log_path: str = None,
                   quiet_header: bool = False):
    out = Tee(log_path)
    llm_stats, final_answer = [], None
    runner = ToolRunner(user_query, out)

    if not quiet_header:
        out(f"=== Local ReAct ML Agent | model={MODEL_NAME} via Ollama | "
            f"{platform.system()} {platform.machine()} | Python {platform.python_version()} ===")
        out(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
    out(f"\nUser Query: {user_query}")

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"User Query: {user_query}"}]
    for step in range(1, max_iterations + 1):
        out(f"\n--- ReAct Step {step} ---")
        llm_output = query_local_llm(messages, llm_stats).strip()
        s = llm_stats[-1]
        parsed = parse_llm_output(llm_output)
        if parsed[0] == "actions":                  # drop an invented answer after the actions
            cut = llm_output.find("Final Answer:")
            if cut > 0:
                llm_output = llm_output[:cut].rstrip()
        out(llm_output)
        out(f"[LLM {s['wall_s']:.2f}s | prompt {s['prompt_tokens']} tok | "
            f"generated {s['gen_tokens']} tok @ {s['tok_per_s']:.1f} tok/s]")
        messages.append({"role": "assistant", "content": llm_output})

        if parsed[0] == "final":
            if not any(r["ok"] for r in runner.records):
                obs = ("Observation: You have not run any tool yet. Do not answer from memory; "
                       "call a tool first.")
                out(obs)
                messages.append({"role": "user", "content": obs})
                continue
            final_answer = parsed[1]
            out("\n>>> Task Completed Successfully!")
            break

        if parsed[0] == "none":
            obs = ("Observation: FORMAT ERROR - no tool call found. If every part of the task is "
                   "done, write 'Final Answer:' followed by your answer. Otherwise write "
                   "'Action:' and 'Action Input:'.")
            out(obs)
            messages.append({"role": "user", "content": obs})
            continue

        actions = parsed[1]
        if len(actions) > 1:
            out(f"[controller] the reply contains {len(actions)} actions; executing them in order")
        parts, any_ok, any_healed = [], False, False
        for i, (tool, raw) in enumerate(actions, 1):
            if len(actions) > 1:
                out(f"[action {i}/{len(actions)}: {tool}]")
            text, ok, healed = runner.run(tool, raw)
            any_ok, any_healed = any_ok or ok, any_healed or healed
            label = f"Observation {i} ({tool} {raw})" if len(actions) > 1 else "Observation"
            parts.append(f"{label}: {text}")
        obs = "\n".join(parts)
        # Small models drift after a success, so tell them how to proceed.
        if any_healed:
            obs += ("\n(Self-healing: the corrected retry SUCCEEDED, so the step that failed is now "
                    "complete. Do not go back to the failed arguments. If nothing else is required, "
                    "write the Final Answer now using this result.)")
        elif any_ok:
            obs += (f"\n(Task reminder: {user_query} If the observations so far cover every part "
                    "of this task, write the Final Answer now.)")
        messages.append({"role": "user", "content": obs})
    else:
        out(f"\n>>> Stopped after {max_iterations} steps without a Final Answer.")

    total = sum(x["wall_s"] for x in llm_stats)
    gen = sum(x["gen_tokens"] for x in llm_stats)
    gen_s = sum(x["gen_s"] for x in llm_stats)
    out(f"\n[summary] LLM calls={len(llm_stats)} | LLM time={total:.1f}s | "
        f"avg {gen / gen_s if gen_s else 0:.1f} tok/s | tool calls={len(runner.records)} | "
        f"tool errors={runner.errors} | self-healed retries={runner.recoveries}")
    out.close()
    return {"final_answer": final_answer, "records": runner.records, "llm_stats": llm_stats,
            "errors": runner.errors, "recoveries": runner.recoveries}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Local LLM ReAct ML agent")
    ap.add_argument("query", nargs="?", default=DEFAULT_TASK)
    ap.add_argument("--log", default=None, help="also write the trace to this file")
    ap.add_argument("--max-steps", type=int, default=10)
    a = ap.parse_args()
    run_agent_loop(a.query, a.max_steps, a.log)
