import matplotlib.pyplot as plt
import numpy as np

"""
TD learning code for a basic problem setup
- 2 states (A and B)
- R(A) = 1, R(B) = 0
- P(A|A) = 0.5, P(B|A) = 0.5
- P(A|B) = 1.0, P(B|B) = 0.0
- discount factor = 0.5

When you solve the system, you find V(A) = 1.6 and V(B) = 0.8
"""

r = {"A": 1, "B": 0}
discount_factor = 0.5
true_V = {"A": 1.6, "B": 0.8}

def get_next_state(state, rng):
    if state == "B":
        return "A"
    return "A" if rng.random() < 0.5 else "B"

def run_td(step_size, num_steps, seed=None):
    rng = np.random.default_rng(seed)
    V = {"A": 0.0, "B": 0.0}                # initial guesses
    hist = {"A": [V["A"]], "B": [V["B"]]}
    state = "A"                             # initial state
    for step in range(num_steps):
        reward = r[state]
        next_state = get_next_state(state, rng)
        td_error = reward + discount_factor * V[next_state] - V[state]
        V[state] = V[state] + step_size * td_error
        hist[state].append(V[state])
        state = next_state
    return hist

def late_average(values):
    # average of the second half, after the estimate has settled
    return np.mean(values[len(values) // 2:])

def plot_histories(alphas, num_steps, seed=0):
    fig, axes = plt.subplots(len(alphas), 2, figsize=(10, 3 * len(alphas)), squeeze=False)
    for row, alpha in enumerate(alphas):
        hist = run_td(alpha, num_steps, seed)
        for col, s in enumerate(["A", "B"]):
            ax = axes[row][col]
            ax.plot(hist[s], linewidth=0.8, label=f"TD estimate of V({s})")
            ax.axhline(true_V[s], color="red", linestyle="--", label="true value")
            ax.set_xlabel(f"number of updates to {s}")
            ax.set_ylabel(f"V({s})")
            ax.set_title(f"State {s}, alpha = {alpha}")
            ax.legend(loc="lower right")
    plt.tight_layout()

step_sizes = [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
num_steps = 200_000
num_seeds = 5   # repeat each alpha with different random seeds and average

def analytic_A(alpha): 
    return (8 - alpha) / (5 - 0.5 * alpha)

def analytic_B(alpha):
    return 3 * analytic_A(alpha) - 4

alpha_grid = np.linspace(0, 1, 200)   # 200 points for a smooth curve
analytic = {"A": analytic_A(alpha_grid), "B": analytic_B(alpha_grid)}

avg_A, avg_B = [], []
for alpha in step_sizes:
    a_runs, b_runs = [], []
    for seed in range(num_seeds):
        hist = run_td(alpha, num_steps, seed)
        a_runs.append(late_average(hist["A"]))
        b_runs.append(late_average(hist["B"]))
    avg_A.append(np.mean(a_runs))
    avg_B.append(np.mean(b_runs))
    print(f"alpha={alpha:<5}  avg V(A)={avg_A[-1]:.4f}  avg V(B)={avg_B[-1]:.4f}")

plot_histories([1, 0.1, 0.01], num_steps=5000)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, s, avgs in zip(axes, ["A", "B"], [avg_A, avg_B]):
    ax.plot(alpha_grid, analytic[s], color="black", label="analytic steady state")
    ax.plot(step_sizes, avgs, "o", color="tab:blue", label="simulation (avg of 5 seeds)")
    ax.axhline(true_V[s], color="red", linestyle="--", label="true value")
    ax.set_xlabel("step size alpha")
    ax.set_ylabel(f"long-run average V({s})")
    ax.set_title(f"State {s}")
    ax.legend()
plt.tight_layout()
plt.show()