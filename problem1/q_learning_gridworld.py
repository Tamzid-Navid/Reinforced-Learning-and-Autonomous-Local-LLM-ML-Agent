"""
CSE 445 - Assignment 3, Problem 1(d)
Tabular Q-learning agent for the 2x2 GridWorld.

Author : Khondker Tamzidur Rahman (ID 2221969642)

Grid layout (exactly as drawn in the assignment):

        +---------+---------+
        | (0, 1)  | (1, 1)  |  <- Goal (+1)
        +---------+---------+
        | (0, 0)  | (1, 0)  |
        |  Start  |         |
        +---------+---------+

Reading the picture, the first number grows to the RIGHT and the second
number grows UPWARD. So:
    UP    -> (a, b + 1)        DOWN  -> (a, b - 1)
    RIGHT -> (a + 1, b)        LEFT  -> (a - 1, b)
A move that would leave the grid keeps the agent where it is.
"""

import random

import numpy as np

# ---------------------------------------------------------------- environment
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
S_IDX = {s: i for i, s in enumerate(STATES)}
START, GOAL = (0, 0), (1, 1)
GRID = 2


def step(state, action):
    """Apply one action. Returns (next_state, reward, done)."""
    dx, dy = MOVES[action]
    nx, ny = state[0] + dx, state[1] + dy
    if not (0 <= nx < GRID and 0 <= ny < GRID):  # wall -> stay in place
        nx, ny = state
    nxt = (nx, ny)
    done = nxt == GOAL
    return nxt, (1.0 if done else 0.0), done


# ---------------------------------------------------------------- agent
def epsilon_greedy(q_row, epsilon, rng):
    """Explore with probability epsilon, otherwise pick a best action
    (ties broken at random so no action is favoured by its index)."""
    if rng.random() < epsilon:
        return rng.randrange(len(ACTIONS))
    best = np.flatnonzero(np.isclose(q_row, q_row.max()))
    return int(rng.choice(list(best)))


def train(episodes=500, alpha=0.1, gamma=0.9,
          eps_start=1.0, eps_min=0.05, eps_decay=0.99,
          max_steps=100, seed=7):
    rng = random.Random(seed)
    Q = np.zeros((len(STATES), len(ACTIONS)))          # 1. zero-initialised Q-table
    steps_log, reward_log, eps_log = [], [], []
    epsilon = eps_start

    for ep in range(episodes):                          # 3. 500 training episodes
        s, done, steps, ep_reward = START, False, 0, 0.0
        while not done and steps < max_steps:
            si = S_IDX[s]
            ai = epsilon_greedy(Q[si], epsilon, rng)    # 2. epsilon-greedy choice
            s2, r, done = step(s, ACTIONS[ai])
            # Bellman / Q-learning update. The goal is terminal, so it has no future value.
            target = r if done else r + gamma * Q[S_IDX[s2]].max()
            Q[si, ai] += alpha * (target - Q[si, ai])
            s, steps, ep_reward = s2, steps + 1, ep_reward + r
        steps_log.append(steps)
        reward_log.append(ep_reward)
        eps_log.append(epsilon)
        epsilon = max(eps_min, epsilon * eps_decay)     # decaying exploration
    return Q, steps_log, reward_log, eps_log


# ---------------------------------------------------------------- theory
def optimal_q(gamma=0.9, sweeps=100):
    """Exact Q* by value iteration, used to check what Q-learning found."""
    Q = np.zeros((len(STATES), len(ACTIONS)))
    for _ in range(sweeps):
        for s in STATES:
            if s == GOAL:
                continue
            for ai, a in enumerate(ACTIONS):
                s2, r, done = step(s, a)
                Q[S_IDX[s], ai] = r if done else r + gamma * Q[S_IDX[s2]].max()
    return Q


def print_q(Q, title):
    print(title)
    head = f"{'State':<8}|" + "|".join(f"{a:>9}" for a in ACTIONS)
    print(head)
    print("-" * len(head))
    for s in STATES:
        print(f"{str(s):<8}|" + "|".join(f"{v:9.4f}" for v in Q[S_IDX[s]]))
    print()


if __name__ == "__main__":
    ALPHA, GAMMA, EPISODES = 0.1, 0.9, 500
    Q, steps, rewards, eps = train(EPISODES, ALPHA, GAMMA)

    print(f"Q-learning on 2x2 GridWorld | episodes={EPISODES}, alpha={ALPHA}, "
          f"gamma={GAMMA}, epsilon 1.0 -> 0.05 (x0.99 per episode)\n")
    print_q(Q, "FINAL LEARNED Q-TABLE  (4 states x 4 actions)")   # 4. print Q-table

    print("Training progress (blocks of 100 episodes):")
    print(f"{'Episodes':<10}{'avg steps':>10}{'goal rate':>11}{'epsilon':>9}")
    for b in range(0, EPISODES, 100):
        print(f"{b + 1:>4}-{b + 100:<5}{np.mean(steps[b:b + 100]):>10.2f}"
              f"{np.mean(rewards[b:b + 100]):>11.2f}{eps[b + 99]:>9.3f}")
    print(f"Total reward collected over {EPISODES} episodes: {sum(rewards):.0f}\n")

    Qs = optimal_q(GAMMA)
    # The +1 arrives on the move INTO the goal. If the agent is d moves away,
    # the reward comes d-1 moves after the first one, so the best return is
    # gamma^k with k = d - 1 (k = moves still left after the first action).
    print("Greedy policy pi*(s) = argmax_a Q(s,a) and check against gamma^k:")
    print(f"{'State':<8}{'pi*(s)':<9}{'d':>2}{'k=d-1':>7}{'gamma^k':>9}"
          f"{'max Q':>9}{'|error|':>9}")
    for s in STATES[:-1]:
        row = Q[S_IDX[s]]
        best = ACTIONS[int(row.argmax())]
        d = (GOAL[0] - s[0]) + (GOAL[1] - s[1])      # moves needed to reach the goal
        k = d - 1
        print(f"{str(s):<8}{best:<9}{d:>2}{k:>7}{GAMMA ** k:>9.4f}"
              f"{row.max():>9.4f}{abs(row.max() - GAMMA ** k):>9.4f}")
    print()
    print_q(Qs, "THEORETICAL Q*(s,a) = gamma^k  (value iteration)")
    err = np.abs(Q - Qs)[:-1]
    print(f"Mean |Q - Q*| over the 12 non-terminal entries: {err.mean():.4f}")
    print(f"|Q - Q*| on the greedy (optimal) actions:      "
          f"{np.mean([err[i, Q[i].argmax()] for i in range(3)]):.4f}")
