# CSE 445 – Assignment 3: Reinforcement Learning & an Autonomous Local-LLM ML Agent

**Khondker Tamzidur Rahman** · ID 2221969642 · CSE445 Section 6 · North South University (Fall 2025)

| Part | What it is | Where |
|---|---|---|
| Problem 1 | Tabular Q-learning on the 2×2 GridWorld (500 episodes, α = 0.1, γ = 0.9, decaying ε) | [`problem1/`](problem1) · [Colab notebook](https://colab.research.google.com/drive/1wlfM6HqUXwNqI52oVPBMyF7sNASSuGdC) |
| Problem 2 | ReAct agent driven by a local **llama3.2:3b** model in Ollama. It calls Scikit-Learn and PyTorch tools and recovers from its own tool errors | [`problem2/`](problem2) |
| Report | Word report with screenshots | [`report/CSE445_Assignment3_Khondker_Tamzidur_Rahman.docx`](report) |

## Repository layout

```
problem1/
  q_learning_gridworld.py   # Q-learning agent, Q-table print-out, check against the theoretical Q* = gamma^k
  plot_learning_curve.py    # steps-per-episode / epsilon plot (Colab cell 2)
problem2/
  ml_tools.py               # 8 tools: 3 baseline + tuning, PCA/SFS, deep PyTorch, CV, predict
  react_agent.py            # ReAct controller (Ollama /api/chat), parser, self-healing layer, logging
  run_traces.py             # produces the multi-step and self-healing traces in logs/
  benchmark_runner.py       # 3 algorithms x 2 datasets benchmark, Markdown table, paired tests
  latency_benchmark.py      # cold/warm LLM latency and tokens/s
  demo_tools.py             # runs each Task 2.2 tool directly, without the LLM
  logs/                     # execution traces (plain text)
  benchmark_results.md      # benchmark output (agent table + verified table + statistics)
  latency_results.md        # LLM latency table
report/                     # .docx report, screenshots, figures
requirements.txt
```

## Problem 2 tools (`ml_tools.py`)

| Tool | What it does |
|---|---|
| `load_dataset_summary` | samples, features, classes, class balance, feature scales |
| `train_sklearn_model` | decision tree, logistic regression, random forest, SVC or kNN; reports test accuracy and 5-fold CV |
| `train_pytorch_mlp` | the assignment's baseline 1-hidden-layer MLP |
| `tune_hyperparameters` | **GridSearchCV / RandomizedSearchCV** for SVC (C, kernel, γ) and Decision Tree (criterion, depth, splits, leaves). Searches the training split only |
| `reduce_features` | **PCA** or **Sequential Feature Selection** inside a `Pipeline`, compared against using all features |
| `train_deep_pytorch` | deep MLP with **BatchNorm1d + Dropout**, Adam or SGD with weight decay, a **StepLR / Cosine / ReduceLROnPlateau** schedule, a validation split and early stopping. Raises an error on NaN loss |
| `cross_validate_model` | stratified 5-fold CV: fold scores, mean, std and 95% t-interval |
| `predict_sample` | classifies one raw feature vector; raises a shape-mismatch error if its length is wrong |

## Self-healing

Each tool exception is classified as one of `NAN_LOSS`, `SHAPE_MISMATCH`, `INVALID_PARAMETER`, `INVALID_ARGUMENT`, `BAD_JSON`, `UNKNOWN_TOOL` or `REPEATED_FAILURE`. It goes back to the LLM as an observation that includes a concrete recovery hint, for example *"dataset 'wine' has 13 features; remove input_dim"*. The LLM then reasons about the error and retries with corrected arguments.

The controller has three further safeguards:
- A failed call is never re-run with identical arguments.
- A successful call is never re-run; it is answered from cache, which stops the small model from looping.
- When the model writes several actions in one reply, all of them are executed in order.

## How to run

### Windows 11 + WSL2 (the setup in the assignment)

```powershell
wsl --install -d Ubuntu-22.04
```

```bash
# inside Ubuntu
sudo apt update && sudo apt install -y python3-venv git curl
git clone https://github.com/Tamzid-Navid/Reinforced-Learning-and-Autonomous-Local-LLM-ML-Agent.git
cd Reinforced-Learning-and-Autonomous-Local-LLM-ML-Agent
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu126
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &                            # REST API on 127.0.0.1:11434
ollama pull llama3.2:3b
```

### macOS (the machine these logs were produced on)

```bash
brew install ollama && ollama serve &
ollama pull llama3.2:3b
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```

### Run

```bash
python problem1/q_learning_gridworld.py           # Problem 1

cd problem2
python react_agent.py                              # the assignment's default task
python react_agent.py "Tune an SVC on wine" --log logs/my_trace.txt
python run_traces.py                               # all traces -> logs/
python benchmark_runner.py                         # -> benchmark_results.md
python latency_benchmark.py                        # -> latency_results.md
python demo_tools.py all                           # every Task 2.2 tool, no LLM
```

## Environment used for the submitted logs

The logs were produced on **macOS 27 (Apple M1, 8 GB)** with Ollama 0.40 and llama3.2:3b (Q4_K_M, Metal GPU), using Python 3.15, PyTorch 2.16 (CPU) and scikit-learn 1.10. A Windows/WSL2 machine was not available. The code is OS-independent: Ollama exposes the same REST API on WSL2, and the WSL2 steps above have been documented but not executed.

## References

- S. Raschka, Y. Liu, V. Mirjalili, *Machine Learning with PyTorch and Scikit-Learn*, Packt, 2022.
- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
- S. Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023.
- C. Nadeau, Y. Bengio, "Inference for the Generalization Error", *Machine Learning* 52, 2003.
- Ollama API documentation: https://github.com/ollama/ollama/blob/main/docs/api.md
- scikit-learn and PyTorch documentation.
- An AI coding assistant (Claude) helped draft the code and the report text. All results come from actually running the code.
