"""Builds report/CSE445_Assignment3_Khondker_Tamzidur_Rahman.docx from the real outputs."""
import inspect
import json
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.expanduser("~/src/cse445-assignment3")
sys.path.insert(0, os.path.join(ROOT, "problem2"))
import ml_tools  # noqa: E402
import react_agent  # noqa: E402

SS = os.path.join(ROOT, "report/screenshots")
FIG = os.path.join(ROOT, "report/figures")
OUT = os.path.join(ROOT, "report/CSE445_Assignment3_Khondker_Tamzidur_Rahman.docx")
REPO = "https://github.com/Tamzid-Navid/Reinforced-Learning-and-Autonomous-Local-LLM-ML-Agent"
COLAB = "https://colab.research.google.com/drive/1wlfM6HqUXwNqI52oVPBMyF7sNASSuGdC?usp=sharing"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.0)
sec.top_margin = sec.bottom_margin = Cm(1.8)
WIDTH = Cm(17)

st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.1
for lvl, size in ((1, 15), (2, 13), (3, 11.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
    h.font.bold = True
    h.paragraph_format.space_before = Pt(10 if lvl > 1 else 14)
    h.paragraph_format.space_after = Pt(4)


# ------------------------------------------------------------------ helpers
def shade(cell_or_par, color):
    el = cell_or_par._tc if hasattr(cell_or_par, "_tc") else cell_or_par._p
    pr = el.get_or_add_tcPr() if hasattr(cell_or_par, "_tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    pr.append(shd)


def P(text="", bold=False, italic=False, size=None, align=None, after=None, color=None):
    """Paragraph; **bold** segments inside text are rendered bold."""
    p = doc.add_paragraph()
    for i, part in enumerate(re.split(r"(\*\*[^*]+\*\*)", text)):
        if not part:
            continue
        b = part.startswith("**") and part.endswith("**")
        r = p.add_run(part[2:-2] if b else part)
        r.bold = bold or b
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def B(text, level=0):
    p = P(text)
    p.style = doc.styles["List Bullet" if level == 0 else "List Bullet 2"]
    return p


def N(text):
    p = P(text)
    p.style = doc.styles["List Number"]
    return p


def H(text, lvl=1):
    return doc.add_heading(text, level=lvl)


def code(src, size=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(src.rstrip("\n"))
    r.font.name = "Consolas"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    r.font.size = Pt(size)
    shade(p, "F3F4F6")
    return p


def img(path, width=WIDTH, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=width)
    if caption:
        c = P(caption, italic=True, size=9, align="center", after=8, color="475569")
        return c
    return p


def table(rows, header=True, widths=None, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            for part in re.split(r"(\*\*[^*]+\*\*)", str(val)):
                if not part:
                    continue
                b = part.startswith("**") and part.endswith("**")
                run = par.add_run(part[2:-2] if b else part)
                run.font.size = Pt(size)
                run.bold = b or (header and i == 0)
            if header and i == 0:
                shade(cell, "DCE6F2")
            if widths:
                cell.width = widths[j]
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def src(fn):
    return inspect.getsource(fn)


def file_slice(path, start_pat, end_pat=None):
    text = open(path).read()
    a = text.index(start_pat)
    b = text.index(end_pat, a) if end_pat else len(text)
    return text[a:b]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ title block
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(os.path.join(FIG, "nsu_logo.png"), width=Cm(3.2))
P("NORTH SOUTH UNIVERSITY", bold=True, size=18, align="center", after=0, color="1F3A68")
P("DEPARTMENT OF ELECTRICAL & COMPUTER ENGINEERING", bold=True, size=12, align="center", after=14)
table([["Name", "Khondker Tamzidur Rahman"],
       ["Student ID", "2221969642"],
       ["Email", "tamzidur.rahman3@northsouth.edu"],
       ["Course", "CSE445: Machine Learning"],
       ["Section", "6"],
       ["Instructor", "Dr. Mohammad Abdul Qayum"],
       ["Semester", "Fall 2025"]], header=False, widths=[Cm(4), Cm(10)], size=11)
P("Assignment 3: Reinforced Learning and Autonomous Local LLM ML Agent", bold=True, size=14,
  align="center", after=4)
P(f"GitHub repository: {REPO}", align="center", size=10, after=0)
P(f"Colab notebook (Problem 1): {COLAB}", align="center", size=10)

# ================================================================== PROBLEM 1
H("Problem #1: Reinforcement Learning — Q-Learning in a 2×2 GridWorld")

H("Answer to the Question (a)", 2)
P("**i. State.** A state is a description of where the agent is, and everything about its "
  "situation it needs to decide what to do next. In this GridWorld the state is the cell the "
  "agent is standing in, e.g. (0, 0) is the start state and (1, 1) is the goal.")
P("**ii. Action.** An action is one of the choices the agent can make in a state. Doing it "
  "moves the environment to a (possibly new) state. Here the agent has four actions: UP, DOWN, "
  "LEFT and RIGHT. A move into a wall leaves the agent where it is.")
P("**iii. Reward.** A reward is the number the environment returns after each action to say how "
  "good that step was. The agent's goal is to collect as much (discounted) reward as possible. "
  "Here a move into the goal (1, 1) gives +1, and every other move gives 0.")
P("**iv. Policy.** A policy π(s) is the agent's rule for choosing an action in each state, i.e. "
  "a mapping from states to actions (or to action probabilities). The optimal policy π* picks, "
  "in every state, the action with the highest long-term return. Here π*(1, 0) = UP, because "
  "one step up reaches the goal.")

H("Answer to the Question (b)", 2)
P("The grid has 2 rows × 2 columns, so the number of states is **|S| = 2 × 2 = 4**: "
  "(0, 0), (0, 1), (1, 0) and (1, 1). Each state has the same **|A| = 4** actions "
  "(UP, DOWN, LEFT, RIGHT).")
P("The Q-table stores one value per state–action pair, so its dimension is "
  "**|S| × |A| = 4 × 4 = 16 entries**. It starts at zero because the agent knows nothing yet. "
  "The row for the terminal state (1, 1) stays 0, because no action is ever taken from it.")
table([["State", "UP", "DOWN", "LEFT", "RIGHT"]] +
      [[s, "0", "0", "0", "0"] for s in ["(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"]],
      widths=[Cm(3)] + [Cm(2.5)] * 4)

H("Answer to the Question (c)", 2)
P("Q-learning update rule (Bellman optimality backup with a learning rate):")
P("Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ′ Q(s′, a′) − Q(s, a) ]", bold=True, align="center",
  size=12)
table([["Term", "Meaning / role"],
       ["Q(s, a)", "Current estimate of the expected discounted return from taking action a in state s "
                   "and acting optimally afterwards."],
       ["s, a", "The state the agent was in and the action it chose (by ε-greedy)."],
       ["r", "Immediate reward returned for that transition (+1 when entering (1, 1), otherwise 0)."],
       ["s′", "The next state the environment moved to."],
       ["maxₐ′ Q(s′, a′)", "Value of the best action available from s′. Using the max (not the action "
                          "actually taken next) makes Q-learning off-policy. It is defined as 0 when s′ is "
                          "terminal."],
       ["r + γ maxₐ′ Q(s′, a′)", "The TD target: a one-step-lookahead estimate of what Q(s, a) should be."],
       ["[ … − Q(s, a) ]", "The temporal-difference (TD) error δ: how wrong the current estimate is."],
       ["α (learning rate, 0.1)", "Step size: the fraction of the TD error applied in each update. With α = 0.1 "
                                  "the estimate moves 10% of the way towards the target. A small α is stable but "
                                  "slow; a large α is fast but noisy."],
       ["γ (discount factor, 0.9)", "How much future reward is worth now. A reward k steps later is weighted by "
                                    "γᵏ. γ = 0.9 makes the agent prefer the shortest path to the goal."],
       ["ε (exploration rate)", "Not in the equation, but it decides which a is tried: with probability ε a "
                                "random action, otherwise argmaxₐ Q(s, a)."]],
      widths=[Cm(4.3), Cm(12.7)])

H("Answer to the Question (d)", 2)
P("**Coordinate convention.** I followed the grid exactly as drawn in the assignment: (0, 0) is the "
  "bottom-left Start, (0, 1) is above it, (1, 0) is to its right and (1, 1) is the top-right Goal. "
  "So UP adds 1 to the second number and RIGHT adds 1 to the first. A move off the grid keeps the "
  "agent in place.")
P("**Settings:** Q-table initialised with zeros (4 × 4); ε-greedy with ε decaying from 1.0 to 0.05 "
  "(× 0.99 per episode, so it explores a lot at first); α = 0.1; γ = 0.9; 500 episodes; random seed 7. "
  "Ties between equal Q-values are broken at random. Steps and reward are logged for every episode.")
P("**Source code** (problem1/q_learning_gridworld.py, also run in Colab):", after=2)
code(open(os.path.join(ROOT, "problem1/q_learning_gridworld.py")).read(), size=7.5)
P("**Output.** The code was run in Google Colab:")
P(COLAB, size=9, color="1D4ED8")
img(os.path.join(SS, "p1_colab_code.png"), caption="Figure 1 – Problem 1 code in the Colab notebook")
img(os.path.join(SS, "p1_colab_output.png"),
    caption="Figure 2 – Colab output: final learned Q-table, training progress and comparison with Q*")
P("Final learned Q-table after 500 episodes:")
table([["State", "UP", "DOWN", "LEFT", "RIGHT"],
       ["(0, 0)", "0.8609", "0.7904", "0.7710", "**0.9000**"],
       ["(0, 1)", "0.4026", "0.5489", "0.3855", "**0.9892**"],
       ["(1, 0)", "**1.0000**", "0.8606", "0.7995", "0.8604"],
       ["(1, 1)", "0.0000", "0.0000", "0.0000", "0.0000"]], widths=[Cm(3)] + [Cm(2.5)] * 4)
P("The agent reached the goal in all 500 episodes (total reward = 500). The average episode length "
  "fell from 4.65 steps (episodes 1–100, mostly random) to about 2.1 steps once ε reached 0.05. "
  "The optimal path length is 2; the small excess comes from the 5% random moves that remain.")
img(os.path.join(SS, "p1_colab_plot.png"),
    caption="Figure 3 – Learning curve: steps per episode (20-episode moving average) and the ε schedule")

H("Answer to the Question (e)", 2)
P("The greedy policy is π*(s) = argmaxₐ Q(s, a) from the learned table:")
table([["State", "Learned Q-values (UP, DOWN, LEFT, RIGHT)", "π*(s)", "Moves to goal d",
        "Theoretical γᵏ, k = d − 1", "Learned max Q", "|error|"],
       ["(0, 0)", "0.861, 0.790, 0.771, 0.900", "**RIGHT** (UP is optimal too)", "2", "0.9¹ = 0.9000", "0.9000", "0.0000"],
       ["(0, 1)", "0.403, 0.549, 0.386, 0.989", "**RIGHT**", "1", "0.9⁰ = 1.0000", "0.9892", "0.0108"],
       ["(1, 0)", "1.000, 0.861, 0.800, 0.860", "**UP**", "1", "0.9⁰ = 1.0000", "1.0000", "0.0000"]],
      widths=[Cm(1.6), Cm(4.2), Cm(2.6), Cm(1.6), Cm(2.6), Cm(2.0), Cm(1.6)], size=8.5)
P("**Why γᵏ.** The only non-zero reward is +1 on the move into (1, 1). If the agent takes its first "
  "action now and then needs k more moves to reach the goal, the return is "
  "G = 0 + γ·0 + … + γᵏ·1 = **γᵏ**. In other words, k counts the moves left after the first one "
  "(k = d − 1, where d is the shortest number of moves to the goal). So:")
B("(1, 0) and (0, 1) are one move from the goal (k = 0): Q*(s, best a) = γ⁰ = 1.0.")
B("(0, 0) is two moves away (k = 1): Q*(s, best a) = γ¹ = 0.9. It goes either RIGHT → (1, 0) → UP, "
  "or UP → (0, 1) → RIGHT, so Q*((0,0), UP) and Q*((0,0), RIGHT) are tied at 0.9.")
B("Non-optimal actions are worth one or two extra discount factors, e.g. Q*((0,0), DOWN) = 0.9² = 0.81, "
  "because a wall bump wastes a move.")
P("**Verification.** I computed the exact Q* table by value iteration (last table in Figure 2) and "
  "compared it entry by entry. On the greedy actions the learned values match γᵏ almost exactly: "
  "mean absolute error **0.0036** (0.9000 vs 0.9, 1.0000 vs 1.0 and 0.9892 vs 1.0). "
  "So the policy and its values have converged. Averaged over all 12 non-terminal entries the error "
  "is larger (0.1226). This is expected: once ε has decayed to 0.05, non-greedy actions such as "
  "Q((0,1), UP) are tried only rarely. Each update closes just 10% of the remaining gap "
  "(error ∝ (1 − α)ⁿ after n visits), so 500 episodes are not enough for those entries. "
  "Q((0,0), UP) = 0.861 has not yet reached its tied value of 0.9 for the same reason. Because the "
  "greedy action is always correct, the extracted policy is optimal: π*(0,0) = RIGHT (or UP), "
  "π*(0,1) = RIGHT, π*(1,0) = UP.")
P("Note on the convention: if the grid is instead read as (row, column) with UP = row − 1, the same "
  "agent simply relabels the moves (my RIGHT becomes DOWN and my UP becomes RIGHT). The Q-values "
  "γ⁰ = 1.0 and γ¹ = 0.9 do not change, because they depend only on the distance to the goal.",
  italic=True, size=9.5)

page_break()
# ================================================================== PROBLEM 2
H("Problem #2: Building an Autonomous Local LLM Machine Learning Agent")
H("Introduction", 2)
P("I built a fully local, privacy-preserving machine-learning agent. A quantized Llama 3.2 3B model "
  "served by Ollama reads a natural-language request and reasons in the ReAct format "
  "(Thought → Action → Action Input → Observation → … → Final Answer). It calls Python tools that "
  "run Scikit-Learn and PyTorch experiments. When a tool fails (NaN loss, shape mismatch, invalid "
  "parameter), the controller returns the error with a recovery hint, and the LLM retries with "
  "corrected arguments. No paid API is used; everything runs on the local machine.")

H("Task 2.1: Environment Setup and Baseline ReAct Engine", 2)
H("Development environment", 3)
P("**Honest note on the platform:** the assignment targets Windows 11 + WSL2. I did all my work on an "
  "Apple-silicon MacBook, where WSL is not available, so I ran the same stack natively on macOS. "
  "Ollama serves the identical REST API (port 11434) on both, and none of the Python code is "
  "OS-specific. The exact WSL2 commands are documented in the repository README so the project can "
  "be reproduced on Windows.", size=10.5)
table([["Component", "Configuration used for the submitted results"],
       ["Operating system", "macOS 27.2.1 (Darwin arm64). Target in the brief: Windows 11 + WSL2 Ubuntu 22.04"],
       ["Hardware", "Apple M1, 8 GB unified memory, Metal GPU (used by Ollama)"],
       ["Programming language", "Python 3.15.3 in a virtual environment (venv)"],
       ["Local LLM runtime", "Ollama 0.40.26, REST API on http://127.0.0.1:11434"],
       ["LLM model", "llama3.2:3b (Q4_K_M quantization, 2.0 GB)"],
       ["Deep learning", "PyTorch 2.16.0 (CPU for the tiny tabular models; MPS available)"],
       ["ML / data libraries", "scikit-learn 1.10.0, SciPy 1.18.1, NumPy 2.5.5, pandas 3.1.2, requests, pydantic"]],
      widths=[Cm(4.2), Cm(12.8)])
P("Setup commands (macOS, as executed). The WSL2 equivalents from the brief are listed after them:", after=2)
code("""# macOS (executed)
brew install ollama
ollama serve &                       # local REST server on :11434
ollama pull llama3.2:3b
mkdir -p ~/src/cse445-assignment3 && cd ~/src/cse445-assignment3
python3 -m venv venv && source venv/bin/activate
pip install torch scikit-learn pandas numpy requests pydantic matplotlib

# Windows 11 / WSL2 equivalent (from the assignment brief)
wsl --install -d Ubuntu-22.04
curl -fsSL https://ollama.com/install.sh | sh && ollama serve & && ollama pull llama3.2:3b
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt""")
img(os.path.join(SS, "p2_env_setup.png"),
    caption="Figure 4 – Environment check: OS, Python, Ollama server and model, library versions")

H("ReAct architecture", 3)
P("The controller (react_agent.py) keeps the conversation as chat messages: the system prompt, the "
  "user query, then alternating assistant and observation turns. Each step works as follows:")
N("**Thought** – the LLM reasons about what to do next.")
N("**Action / Action Input** – it names one of 8 tools and gives JSON arguments. The parser also accepts "
  "small slips that a 3B model makes, such as single quotes, `tool(arg=…)` call syntax or several actions in one reply.")
N("**Observation** – the controller runs the Python tool and returns its JSON result, or a classified "
  "error with a recovery hint.")
N("**Final Answer** – when the LLM has enough evidence it answers. The controller refuses a Final Answer "
  "given before any tool has run, so the model cannot answer from memory.")
img(os.path.join(FIG, "react_diagram.png"), caption="Figure 5 – Architecture of the ReAct controller loop")
P("I moved from /api/generate (one growing prompt string) to Ollama's /api/chat with "
  "role-separated turns. In early tests the 3B model often repeated the same call when its own earlier "
  "output was mixed into one long user prompt; separate turns reduced this noticeably. Temperature is "
  "0.1 with a fixed seed, generation is capped at 512 tokens, and \"Observation:\" is a stop sequence "
  "so the model cannot invent tool results.")
P("**ReAct execution loop (source code, excerpt):**", after=2)
code(file_slice(os.path.join(ROOT, "problem2/react_agent.py"),
                "    for step in range(1, max_iterations + 1):", "    else:\n        out(f\"\\n>>> Stopped"),
     size=7.2)

H("Single-tool and multi-tool execution traces", 3)
img(os.path.join(SS, "p2_trace1_single_tool.png"),
    caption="Figure 6 – Trace 1 (single tool): the agent summarizes the wine dataset with one tool call")
P("**Trace 2 (multi-tool, the assignment's default task).** The agent loaded the breast_cancer "
  "summary, trained a Random Forest (test 95.61%, 5-fold CV 95.61% ± 1.23%) and the baseline PyTorch "
  "MLP (test 94.74%), then cross-validated the Random Forest. It next tried to cross-validate "
  "\"pytorch_mlp\" and to grid-search a random forest. Both requests were rejected by the tools, and "
  "the agent recovered by tuning an SVC instead. It recommended a linear SVC "
  "(C = 0.1, test 98.25%, CV 97.58% ± 1.08%).")
img(os.path.join(SS, "p2_trace2_multi_tool_a.png"), caption="Figure 7a – Trace 2 (multi-tool), steps 1–4")
img(os.path.join(SS, "p2_trace2_multi_tool_b.png"),
    caption="Figure 7b – Trace 2, steps 5–9: two tool errors, self-healed retry and Final Answer")
img(os.path.join(SS, "p2_react_live.png"),
    caption="Figure 8 – A live run started from the terminal (python react_agent.py \"…\")")

H("Task 2.2: Advanced Machine Learning Tools", 2)
P("Five tools were added to ml_tools.py on top of the three baseline tools. Every tool validates its "
  "arguments and raises a descriptive exception, which feeds the self-healing loop in Task 2.3.")
table([["Tool", "Purpose"],
       ["tune_hyperparameters", "GridSearchCV / RandomizedSearchCV for SVC (kernel SVM) and Decision Tree"],
       ["reduce_features", "PCA or Sequential Feature Selection inside a Pipeline, compared with using all features"],
       ["train_deep_pytorch", "Deep MLP with BatchNorm1d, Dropout, weight decay, StepLR / Cosine / ReduceLROnPlateau and early stopping"],
       ["cross_validate_model", "Stratified 5-fold CV: fold scores, mean, std, 95% t-interval (used by the benchmark)"],
       ["predict_sample", "Classifies one raw feature vector; a wrong length raises a shape mismatch"]],
      widths=[Cm(4.2), Cm(12.8)])

H("1. Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)", 3)
P("For the SVC the estimator is a Pipeline(StandardScaler → SVC), so scaling is re-fitted inside every "
  "CV fold and no information leaks from the validation fold. Search spaces: C ∈ {0.1, 1, 10, 100}, "
  "kernel ∈ {linear, rbf}, γ ∈ {scale, 0.01, 0.1, 1} for the grid; log-uniform C ∈ [10⁻², 10³] and "
  "γ ∈ [10⁻⁴, 10] for the randomized search. For the Decision Tree: criterion (gini/entropy), "
  "max_depth, min_samples_split and min_samples_leaf. The search uses stratified 5-fold CV on the 80% "
  "training split only, and the held-out 20% test split is scored once at the end.")
code(file_slice(os.path.join(ROOT, "problem2/ml_tools.py"), "    if m == \"svc\":",
                "    best = {k.replace"), size=7.2)
table([["Dataset / model", "Search", "Candidates", "Best parameters", "Best CV acc.", "Held-out test"],
       ["wine / SVC", "Grid", "32", "C=10, kernel=rbf, γ=scale", "99.31% ± 1.38", "94.44%"],
       ["breast_cancer / SVC", "Random (30)", "30", "C=492.9, kernel=rbf, γ=1e-4", "97.58% ± 1.08", "98.25%"],
       ["iris / Decision Tree", "Grid", "90", "gini, max_depth=3, leaf=1, split=2", "95.83% ± 2.64", "96.67%"]],
      widths=[Cm(3.3), Cm(2), Cm(1.8), Cm(4.6), Cm(2.6), Cm(2.4)], size=8.5)
P("The wine SVC shows a real CV-vs-test gap (99.31% vs 94.44%). The test split has only 36 samples, "
  "so one sample is 2.8 points; the best CV score is also optimistically biased, because it is the "
  "maximum over 32 candidates.")
img(os.path.join(SS, "p2_tool_tuning.png"), caption="Figure 9 – Hyperparameter-tuning tool output")

H("2. Feature selection and dimensionality reduction (PCA and SFS)", 3)
P("PCA projects the standardized data onto the k directions of largest variance (the top eigenvectors "
  "of the covariance matrix Σ = XᵀX / n). The explained-variance ratio of component i is λᵢ / Σⱼ λⱼ. "
  "Sequential Feature Selection is a greedy wrapper method: forward SFS starts empty and repeatedly "
  "adds the feature that most improves the CV score of the classifier. Both run inside a Pipeline that "
  "is evaluated with stratified 5-fold CV, next to a baseline that uses all features.")
code(file_slice(os.path.join(ROOT, "problem2/ml_tools.py"), "    if method == \"pca\":",
                "    red_cv = cross_val_score"), size=7.2)
table([["Dataset", "Method", "Kept", "Variance kept / features selected", "CV acc. reduced", "CV acc. all features"],
       ["wine", "PCA + LogReg", "5 of 13", "80.16% variance (10 PCs needed for 95%)", "97.78%", "98.33%"],
       ["breast_cancer", "PCA + SVC", "2 of 30", "63.24% variance", "93.32%", "97.72%"],
       ["iris", "SFS fwd + LogReg", "2 of 4", "sepal length, petal width", "95.33%", "95.33%"],
       ["wine", "SFS fwd + kNN", "4 of 13", "total_phenols, flavanoids, color_intensity, proline", "93.86%", "97.17%"]],
      widths=[Cm(2.4), Cm(2.6), Cm(1.6), Cm(5.4), Cm(2.4), Cm(2.6)], size=8.5)
P("Interpretation: wine keeps almost all its accuracy with 5 principal components (−0.56 pp), and "
  "iris loses nothing with 2 selected features, so these datasets are highly redundant. Compressing "
  "breast_cancer to 2 PCs costs 4.4 pp, because 37% of the variance (and some class information) "
  "is discarded.")
img(os.path.join(SS, "p2_tool_pca.png"), caption="Figure 10 – PCA tool output")
img(os.path.join(SS, "p2_tool_sfs.png"), caption="Figure 11 – Sequential feature selection tool output")

H("3. Deep PyTorch classifier with regularization", 3)
P("The configurable network stacks [Linear → BatchNorm1d → ReLU → Dropout] blocks. BatchNorm "
  "normalizes each mini-batch's activations, which stabilizes and speeds up training. Dropout "
  "randomly zeroes activations with probability p, so the network cannot rely on single units, which "
  "reduces overfitting. Adam/SGD with weight decay adds an L2 penalty. A learning-rate scheduler "
  "(StepLR, CosineAnnealingLR or ReduceLROnPlateau) shrinks the step size over time. 20% of the "
  "training split is held out for validation; the best-validation-loss weights are restored "
  "(early stopping, patience 20).")
code(src(ml_tools.DeepClassifier), size=7.2)
code(file_slice(os.path.join(ROOT, "problem2/ml_tools.py"), "    optimizer = str(optimizer).lower()",
                "    loss_fn = nn.CrossEntropyLoss()"), size=7.2)
table([["Dataset", "Architecture", "Scheduler", "Best epoch / run", "Val. accuracy", "Test accuracy"],
       ["breast_cancer", "30-64-32-2, p=0.3", "StepLR", "39 / 59", "97.80%", "94.74%"],
       ["wine", "13-128-64-3, p=0.2, lr=0.01", "Cosine", "21 / 41", "100.00%", "94.44%"],
       ["iris", "4-64-32-3, p=0.3", "ReduceLROnPlateau", "21 / 41", "95.83%", "96.67%"]],
      widths=[Cm(2.6), Cm(4.2), Cm(3.0), Cm(2.4), Cm(2.4), Cm(2.4)], size=8.5)
img(os.path.join(SS, "p2_tool_deep.png"), caption="Figure 12 – Deep PyTorch classifier outputs")

H("The agent using the new tools", 3)
img(os.path.join(SS, "p2_trace3_tuning_pca.png"),
    caption="Figure 13 – Trace 3: GridSearchCV on wine, then PCA to 5 components, then Final Answer")
img(os.path.join(SS, "p2_trace4_deep_sfs.png"),
    caption="Figure 14 – Trace 4: deep PyTorch classifier (cosine schedule) and SFS on breast_cancer")
P("In trace 4 the network scored 93.86% (cosine schedule) and SFS with 5 features scored 96.31% CV. "
  "The model then made an extra call with the default step scheduler, and its Final Answer quoted "
  "that second run (94.74%). The conclusion (SFS + logistic regression is higher) is unchanged, but "
  "this is an example of the small model mixing up two observations, discussed under Limitations.")

H("Task 2.3: Self-Correction and Model Comparison Benchmark", 2)
H("Self-healing mechanism", 3)
P("In a normal script an exception stops the program. Here every tool call goes through "
  "ToolRunner.run(), which catches the exception, classifies it and sends it back to the LLM as an "
  "observation with a concrete hint. The controller also enforces three rules:")
B("A failed call is never re-run with identical arguments (REPEATED_FAILURE).")
B("A successful call is never re-run; its stored result is shown again instead (loop guard).")
B("After a successful corrected retry the LLM is told explicitly that the failed step is now complete. "
  "Without this the 3B model sometimes went back to the original failing arguments.")
code(src(react_agent.classify_error), size=7.2)
table([["Category", "Detected from", "Recovery hint given to the LLM"],
       ["NAN_LOSS", "FloatingPointError raised when the training loss is NaN/inf",
        "lower lr ≥ 100× (a concrete value), or enable batchnorm / Adam"],
       ["SHAPE_MISMATCH", "PyTorch \"mat1 and mat2 shapes cannot be multiplied\", sklearn \"X has N features\"",
        "the dataset's true feature count (looked up), remove input_dim"],
       ["INVALID_PARAMETER", "ValueError from argument validation", "the valid values (listed in the error)"],
       ["INVALID_ARGUMENT", "TypeError: unexpected keyword", "the tool's real parameter list (via inspect)"],
       ["BAD_JSON / UNKNOWN_TOOL", "parser / registry", "JSON example; closest tool name (difflib)"]],
      widths=[Cm(3.4), Cm(6.6), Cm(7.0)], size=8.5)

H("Experiment 1 – NaN loss recovery", 3)
P("Request: train the deep network on breast_cancer with SGD, lr = 50 and BatchNorm off. The loss "
  "became NaN in epoch 1 and the tool raised FloatingPointError. The agent read the hint, explained "
  "that the learning rate was too high, and retried with lr = 0.01, BatchNorm on and Adam. The retry "
  "succeeded with 94.74% test accuracy, 3 LLM calls in total.")
img(os.path.join(SS, "p2_selfheal_nan.png"), caption="Figure 15 – Self-healing from a NaN loss")
H("Experiment 2 – Tensor shape-mismatch recovery", 3)
P("Request: train the deep network on wine with input_dim = 4. PyTorch raised a real shape error "
  "(\"mat1 and mat2 shapes cannot be multiplied (32x13 and 4x64)\"). The hint said wine has 13 "
  "features. The agent first called load_dataset_summary to confirm this, then retried with "
  "input_dim = 13 and succeeded (test accuracy 100% on the 36-sample test split).")
img(os.path.join(SS, "p2_selfheal_shape.png"), caption="Figure 16 – Self-healing from a shape mismatch")
H("Experiment 3 – Invalid parameter recovery", 3)
P("Request: tune a decision tree on iris with search = \"bayesian\" and cv = 1. The agent fixed the "
  "two errors one at a time: cv must be ≥ 2, then search must be grid or random. The third call "
  "succeeded (best: gini, max_depth = 2; CV 95.83%; test 93.33%).")
img(os.path.join(SS, "p2_selfheal_invalid.png"), caption="Figure 17 – Self-healing from invalid parameters")

H("Model comparison benchmark (3 algorithms × 2 datasets)", 3)
P("benchmark_runner.py gives the agent a single prompt:")
code(open(os.path.join(ROOT, "problem2/benchmark_runner.py")).read().split("BENCHMARK_PROMPT = (")[1]
     .split("\n)\n")[0].strip(), size=7.5)
P("The agent wrote all six cross_validate_model calls in its replies. It first wrongly tried "
  "tune_hyperparameters with random_forest; that was rejected and self-healed. It then produced the "
  "Markdown table. benchmark_runner.py rebuilds the table from the raw tool observations and checks "
  "every number the LLM typed. In this run 6/6 mean accuracies in the agent's table matched the "
  "observations.")
img(os.path.join(SS, "p2_benchmark_trace_a.png"), caption="Figure 18a – Benchmark trace (agent calls)")
img(os.path.join(SS, "p2_benchmark_trace_b.png"), caption="Figure 18b – Benchmark trace (Markdown table written by the agent)")
bench = json.load(open(os.path.join(ROOT, "problem2/benchmark_results.json")))
names = {"svc": "SVC (RBF)", "random_forest": "Random Forest", "decision_tree": "Decision Tree"}
rows = [["Dataset", "Algorithm", "Fold accuracies", "Mean", "Std", "95% CI"]]
for d in ["iris", "wine"]:
    for m in ["svc", "random_forest", "decision_tree"]:
        o = bench["cv"][f"{d}/{m}"]
        rows.append([d, names[m], ", ".join(f"{v:.3f}" for v in o["fold_scores"]),
                     f"**{o['mean_accuracy'] * 100:.2f}%**", f"{o['std'] * 100:.2f}%",
                     f"[{o['ci95'][0] * 100:.1f}, {o['ci95'][1] * 100:.1f}]"])
P("**Verified experimental summary** (stratified 5-fold CV, identical folds for every model):", after=2)
table(rows, widths=[Cm(1.6), Cm(3.0), Cm(5.4), Cm(2.0), Cm(1.8), Cm(3.2)], size=8.5)
img(os.path.join(SS, "p2_benchmark_results.png"),
    caption="Figure 19 – benchmark_results.md: verified table and paired significance tests")

H("Statistical analysis of the cross-validation results", 3)
P("Because all models use the same five folds, the fold scores are paired. I compared the best model "
  "on each dataset with the others in two ways:")
B("**Paired t-test** on the five fold differences dᵢ: t = d̄ / (s_d / √k).")
B("**Nadeau–Bengio corrected resampled t-test**: t = d̄ / √((1/k + n_test/n_train) · s_d²), with "
  "n_test/n_train = 1/4. This corrects for the overlap of CV training sets, which makes the plain "
  "test over-confident.")
table([["Dataset", "Comparison", "Mean gap", "Paired t (p)", "Corrected t (p)", "Conclusion"],
       ["iris", "SVC vs Random Forest", "+1.33 pp", "1.00 (0.374)", "0.67 (0.541)", "not significant"],
       ["iris", "SVC vs Decision Tree", "+0.67 pp", "0.53 (0.621)", "0.36 (0.740)", "not significant"],
       ["wine", "SVC vs Random Forest", "+0.59 pp", "0.42 (0.695)", "0.28 (0.793)", "not significant"],
       ["wine", "SVC vs Decision Tree", "+10.12 pp", "4.38 (0.012)", "2.92 (0.043)", "significant (p < 0.05)"]],
      widths=[Cm(1.6), Cm(4.0), Cm(2.0), Cm(2.6), Cm(2.8), Cm(4.0)], size=8.5)
P("**Findings.** SVC has the highest mean on both datasets (96.00% iris, 98.33% wine). On iris, "
  "though, all three models lie within one fold standard deviation (≈ 3–4 pp) of each other. A single "
  "iris fold holds 30 flowers, so one misclassified flower is 3.3 pp, which is the same size as the "
  "gaps. These differences are noise, not evidence. On wine, SVC and Random Forest are statistically "
  "tied (0.59 pp), and both clearly beat the single Decision Tree by about 10 pp (corrected p = 0.043). "
  "The tree is also the least stable model (std 4.21%). The 3B model's own commentary on the gaps "
  "(Figure 18b) was numerically muddled, so these conclusions come from the verified statistics, not "
  "from the LLM.")

H("Mathematical comparison of the evaluated models (CO1 & CO2)", 3)
P("**Support Vector Machine.** The SVM finds the maximum-margin hyperplane by solving "
  "min ½‖w‖² + C Σ ξᵢ subject to yᵢ(wᵀφ(xᵢ) + b) ≥ 1 − ξᵢ. In the dual form only kernel values "
  "K(xᵢ, xⱼ) are needed. The RBF kernel K(x, x′) = exp(−γ‖x − x′‖²) gives smooth nonlinear boundaries; "
  "C trades margin width against training errors, and γ sets how local each support vector's "
  "influence is. Because it depends on distances, standardization is essential. This explains why "
  "the scaled SVC is the best model on wine, whose feature scales range from 0.12 to 315.")
P("**Decision Tree.** The tree splits the data recursively, choosing each split to maximize the "
  "impurity decrease ΔI = I(parent) − Σ (n_child/n) I(child). The impurity is either "
  "Gini, I = 1 − Σ pₖ², or entropy, I = −Σ pₖ log₂ pₖ. Splits are axis-aligned and greedy, so the "
  "tree has low bias but high variance: small changes in the training fold change the splits. That is "
  "the larger fold-to-fold std we measured (3.80% iris, 4.21% wine) and the poor wine score, where the "
  "class boundaries are oblique combinations of features.")
P("**Random Forest.** A forest averages B trees grown on bootstrap samples with random feature subsets. "
  "If each tree has variance σ² and pairwise correlation ρ, the ensemble variance is "
  "ρσ² + (1 − ρ)σ²/B. Averaging removes most of the (1 − ρ) part, which is why the forest "
  "(97.75% on wine) closes almost the entire gap between the single tree (88.21%) and the SVC "
  "(98.33%), at the cost of interpretability and more compute.")
P("**Trade-offs.** The SVC is the most accurate here but needs scaling and tuning of C and γ. The "
  "Random Forest is nearly as accurate with no scaling and little tuning. The Decision Tree is the "
  "most interpretable but the least accurate and least stable. For clinical screening (trace 2), "
  "accuracy alone is not enough: a missed malignant tumour (false negative) costs far more than a "
  "false alarm. A deployment should therefore pick the decision threshold for high malignant-class "
  "recall rather than maximum accuracy.")

H("WSL2/local LLM latency benchmark", 3)
P("latency_benchmark.py measures llama3.2:3b on the local machine. Ollama reports the load, "
  "prompt-evaluation and generation durations for each request; generation was capped at 64 tokens.")
table([["Scenario", "Runs", "Wall time (s)", "Load (s)", "Prompt tokens", "Prompt eval (tok/s)", "Generation (tok/s)"],
       ["Cold start (model unloaded first)", "1", "3.63", "1.61", "34", "150.5", "25.8"],
       ["Warm, short prompt", "5", "2.25 ± 0.31", "0.00", "34", "728 ± 122", "21.4 ± 3.2"],
       ["Warm, full ReAct system prompt", "5", "2.22 ± 1.72", "0.01", "670", "10 115 ± 5 620", "19.8 ± 0.7"]],
      widths=[Cm(4.6), Cm(1.2), Cm(2.2), Cm(1.6), Cm(2.0), Cm(2.6), Cm(2.8)], size=8.5)
img(os.path.join(SS, "p2_latency.png"), caption="Figure 20 – Latency benchmark output")
P("Interpretation: on the M1 the 3B model generates about 20–25 tokens/s, so a typical ReAct step "
  "(40–120 generated tokens) takes 2–6 s. Across all agent traces the LLM time was 13–30 s per "
  "completed task. The tools themselves are fast (< 1 s); only grid search takes several seconds. "
  "The cold start was only 1.6 s here because the model file was still in the OS page cache; a true "
  "first load from disk is slower. The very high prompt-eval rate for the repeated ReAct prompt shows "
  "Ollama reusing its KV cache for the identical system-prompt prefix, which is why later ReAct "
  "steps cost little prompt time even as the history grows.")

H("Observed limitations of the 3B model and how the controller handles them", 3)
table([["Behaviour observed in the logs", "Mitigation in react_agent.py"],
       ["Wrote `Action: tool(arg=…)` instead of JSON", "Call syntax converted to JSON with ast"],
       ["Wrote several Thought/Action blocks in one reply (benchmark)", "All actions executed in order, observations numbered"],
       ["Repeated an identical call several times", "Loop guard: cached result re-shown, Final Answer requested"],
       ["Went back to the original failing arguments after a successful fix", "Explicit \"corrected retry succeeded\" note"],
       ["Invented a result in its table for a call it never ran (early benchmark run)",
        "benchmark_runner rebuilds the table from observations and checks every number"],
       ["Runaway generation (> 5 000 tokens) in one early run", "num_predict = 512, step limit"],
       ["Mixed up two runs in a Final Answer (trace 4)", "Documented; a larger model (e.g. Mistral 7B) would reduce it"]],
      widths=[Cm(8.5), Cm(8.5)], size=8.5)

H("GitHub repository and project structure", 2)
table([["File", "Purpose"],
       ["problem1/q_learning_gridworld.py", "Q-learning agent, Q-table, verification against γᵏ"],
       ["problem2/ml_tools.py", "8 ML tools (baseline + tuning, PCA/SFS, deep PyTorch, CV, predict)"],
       ["problem2/react_agent.py", "ReAct controller, parser, self-healing layer, logging"],
       ["problem2/benchmark_runner.py", "3 × 2 benchmark, Markdown table, paired tests"],
       ["problem2/latency_benchmark.py", "LLM latency / tokens-per-second measurement"],
       ["problem2/run_traces.py, demo_tools.py", "Reproduce all logs and tool demonstrations"],
       ["problem2/logs/", "8 execution traces (4 multi-step, 3 self-healing, 1 benchmark)"],
       ["benchmark_results.md, latency_results.md", "Experimental results"],
       ["requirements.txt, README.md", "Dependencies and reproduction steps (macOS and WSL2)"]],
      widths=[Cm(6.5), Cm(10.5)])
P(f"**GitHub repository:** {REPO}")

H("Conclusion", 2)
P("Problem 1: tabular Q-learning learned the optimal GridWorld policy within 500 episodes. The greedy "
  "Q-values match the theoretical discounted returns γᵏ (1.0 one move from the goal, 0.9 two moves "
  "away) to within 0.004.")
P("Problem 2: a local Llama 3.2 3B model, served by Ollama with no external API, drove a ReAct agent "
  "that loads data, tunes SVC and Decision Tree models, applies PCA and sequential feature selection, "
  "trains a regularized deep PyTorch network, and benchmarks three algorithms on two datasets with "
  "cross-validation. Its self-healing layer recovered from NaN losses, tensor shape mismatches and "
  "invalid parameters without manual intervention. The benchmark found SVC best on both datasets, "
  "but only its advantage over the Decision Tree on wine is statistically significant. The main "
  "engineering lesson is that a small local LLM is a capable orchestrator only when the controller "
  "is defensive: it should validate, cache and verify everything the model reports.")

H("References", 2)
for ref in [
    "S. Raschka, Y. Liu, V. Mirjalili, Machine Learning with PyTorch and Scikit-Learn, Packt, 2022 (Ch. 3, 5, 6, 7, 12–13).",
    "R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed., MIT Press, 2018 (Ch. 6.5, Q-learning).",
    "S. Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” ICLR, 2023.",
    "C. Nadeau and Y. Bengio, “Inference for the Generalization Error,” Machine Learning, 52(3), 2003.",
    "Ollama REST API documentation, https://github.com/ollama/ollama/blob/main/docs/api.md",
    "scikit-learn 1.10 and PyTorch 2.16 official documentation.",
    "AI assistance: Claude (Anthropic) was used to help write and debug the code and draft this report. "
    "All numbers and screenshots come from actually running the code.",
]:
    p = P(ref, size=10)
    p.style = doc.styles["List Number 2"]

doc.save(OUT)
print("saved", OUT)
