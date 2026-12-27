"""
run_traces.py - produces the execution logs required by the assignment
(multi-step reasoning traces + self-healing traces) in problem2/logs/.

    python run_traces.py            # all traces
    python run_traces.py nan shape  # only traces whose key contains these words
"""
import sys

from react_agent import run_agent_loop, DEFAULT_TASK

TRACES = {
    # ---- Task 2.1: single-tool and multi-tool execution
    "trace1_single_tool":
        "Give me a summary of the wine dataset: how many samples, features and classes does it "
        "have, and are the classes balanced?",
    "trace2_multi_tool": DEFAULT_TASK,
    # ---- Task 2.2: the new tools
    "trace3_tuning_and_pca":
        "Tune an SVC on the wine dataset with GridSearchCV. Then check whether reducing wine to "
        "5 PCA components keeps the accuracy. Report the best SVC parameters, the variance kept "
        "by PCA and the accuracy change.",
    "trace4_deep_pytorch_and_sfs":
        "On the breast_cancer dataset, train the deep PyTorch classifier with hidden_dims [64, 32], "
        "dropout 0.3 and a cosine scheduler. Then run sequential feature selection (sfs) with 5 "
        "features and logistic_regression. These two tool calls are all you need: then write the "
        "Final Answer with the network's test_accuracy, the SFS cv_accuracy_reduced, the selected "
        "features, and which approach scored higher.",
    # ---- Task 2.3: self-healing
    "selfheal_nan_loss":
        "Call train_deep_pytorch on breast_cancer with exactly these arguments: optimizer \"sgd\", "
        "lr 50, batchnorm false. If training fails, work out why, fix the arguments and retry, then report the test "
        "accuracy.",
    "selfheal_shape_mismatch":
        "Train the deep PyTorch classifier on wine with input_dim 4. If it fails, work out why, "
        "fix the arguments and retry, then report the test accuracy.",
    "selfheal_invalid_parameter":
        "Tune a decision tree on iris using search \"bayesian\" and cv 1. If the tool rejects the "
        "arguments, correct them and retry, then report the best parameters.",
}

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for key, query in TRACES.items():
        if wanted and not any(w in key for w in wanted):
            continue
        print(f"\n\n################ {key} ################")
        run_agent_loop(query, max_iterations=10, log_path=f"logs/{key}.txt")
