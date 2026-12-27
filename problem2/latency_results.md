# Local LLM latency (llama3.2:3b, Q4_K_M, Ollama)

Host: Darwin 27.2.0 arm64, Apple M1; ollama version is 0.40.26

| Scenario | Runs | Wall time (s) | Load (s) | Prompt tokens | Prompt eval (tok/s) | Generation (tok/s) |
|---|---|---|---|---|---|---|
| Cold start (model not in memory) | 1 | 3.63 | 1.61 | 34 | 150.51 | 25.79 |
| Warm, short prompt | 5 | 2.25 ± 0.31 | 0.00 ± 0.00 | 34 | 728.04 ± 121.75 | 21.38 ± 3.21 |
| Warm, full ReAct system prompt | 5 | 2.22 ± 1.72 | 0.01 ± 0.01 | 670 | 10114.95 ± 5619.99 | 19.75 ± 0.72 |

Generation capped at 64 tokens per request; values are mean ± sample std.
