# Learning curve for Problem 1(d): steps per episode and epsilon schedule
import matplotlib.pyplot as plt
import numpy as np

window = 20
smooth = np.convolve(steps, np.ones(window) / window, mode="valid")
fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.plot(steps, color="#cbd5e1", lw=0.8, label="steps per episode")
ax1.plot(range(window - 1, len(steps)), smooth, color="#2563eb", lw=2, label=f"{window}-episode moving average")
ax1.axhline(2, color="#16a34a", ls="--", lw=1.2, label="optimal path length = 2")
ax1.set_xlabel("Episode"); ax1.set_ylabel("Steps to reach goal (1, 1)")
ax2 = ax1.twinx(); ax2.plot(eps, color="#f97316", lw=1.5, label="epsilon"); ax2.set_ylabel("epsilon")
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right"); ax1.set_title("Q-learning on 2x2 GridWorld (alpha=0.1, gamma=0.9, 500 episodes)")
plt.tight_layout(); plt.savefig("learning_curve.png", dpi=150); plt.show()
