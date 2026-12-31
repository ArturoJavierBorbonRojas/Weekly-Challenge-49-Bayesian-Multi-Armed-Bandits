import numpy as np
import math
import matplotlib.pyplot as plt

# Week 49: New Year's Special - Bayesian Multi-Armed Bandits (Thompson Sampling)
# Author: Ing. Arturo Javier Borbon Rojas

print("🎆 Initializing 2027 New Year's Resolution Optimizer (Thompson Sampling)...")
print("-" * 65)

class ThompsonSamplingBandit:
    def __init__(self, n_arms):
        self.n_arms = n_arms
        # Initialize Beta(alpha=1, beta=1) -> Uniform prior (complete uncertainty on Jan 1)
        self.alphas = np.ones(n_arms)
        self.betas = np.ones(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)

    def select_arm(self):
        # Sample a random probability from each resolution's current Beta distribution
        sampled_theta = np.random.beta(self.alphas, self.betas)
        return int(np.argmax(sampled_theta))

    def update(self, arm, reward):
        # Conjugate Bayesian Update: Success -> alpha + 1, Failure -> beta + 1
        self.counts[arm] += 1
        if reward == 1:
            self.alphas[arm] += 1
        else:
            self.betas[arm] += 1

def beta_pdf_log_stable(x, a, b):
    """Numerically stable Beta PDF using log-gamma (avoids overflow for large a+b)."""
    log_const = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    log_pdf = log_const + (a - 1) * np.log(x) + (b - 1) * np.log(1 - x)
    return np.exp(log_pdf)

# --- 2027 New Year's Resolutions Environment ---
np.random.seed(2027)

resolutions = [
    "Daily Workout & Yoga",
    "Deep Work (Thesis)",
    "Music / Hobby Practice",
    "Reading 30 min/day",
    "Extreme 5 AM Routine"
]

# Unknown true daily consistency/fulfillment probabilities
true_probs = np.array([0.82, 0.74, 0.58, 0.45, 0.20])
optimal_prob = np.max(true_probs)
n_days = 365

ts_agent = ThompsonSamplingBandit(len(resolutions))

ts_regret = np.zeros(n_days)
random_regret = np.zeros(n_days)
cum_ts_regret = 0.0
cum_rand_regret = 0.0

print(f"⚙️ Simulating {n_days} days of 2027 to optimize daily habit selection:")

for day in range(n_days):
    # 1. Thompson Sampling chooses a resolution
    chosen_arm = ts_agent.select_arm()
    reward = 1 if np.random.rand() < true_probs[chosen_arm] else 0
    ts_agent.update(chosen_arm, reward)
    
    # Track cumulative regret (difference vs. always picking the best resolution)
    cum_ts_regret += (optimal_prob - true_probs[chosen_arm])
    ts_regret[day] = cum_ts_regret

    # 2. Baseline: Random daily choice (no learning)
    rand_arm = np.random.randint(len(resolutions))
    cum_rand_regret += (optimal_prob - true_probs[rand_arm])
    random_regret[day] = cum_rand_regret

print("-" * 65)
print("🥂 END OF 2027 SUMMARY (Bayesian Posterior Estimates):")
for i, name in enumerate(resolutions):
    est_mean = ts_agent.alphas[i] / (ts_agent.alphas[i] + ts_agent.betas[i])
    print(f"   {name:<24} | Days Chosen: {ts_agent.counts[i]:3d} | Est. Prob: {est_mean:.3f} (True: {true_probs[i]:.2f})")

print("-" * 65)
print(f"📉 Total Regret (Thompson Sampling): {cum_ts_regret:.2f} vs. Random: {cum_rand_regret:.2f}")

# --- Dual-Panel New Year Visualization ---
print("\n🎨 Generating 2027 Posterior Beta Distributions & Regret Curves...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel 1: Learned Beta Distributions on Dec 31, 2027
x_vals = np.linspace(0.01, 0.99, 400)
colors = ['#2ca02c', '#1f77b4', '#9467bd', '#ff7f0e', '#d62728']

for i, (name, col) in enumerate(zip(resolutions, colors)):
    y_pdf = beta_pdf_log_stable(x_vals, ts_agent.alphas[i], ts_agent.betas[i])
    ax1.plot(x_vals, y_pdf, color=col, linewidth=2.2, label=f"{name} (n={ts_agent.counts[i]})")
    ax1.fill_between(x_vals, y_pdf, color=col, alpha=0.15)
    ax1.axvline(true_probs[i], color=col, linestyle='--', alpha=0.6, linewidth=1)

ax1.set_title("Learned Beta Distributions by Dec 31, 2027", fontsize=12, fontweight='bold')
ax1.set_xlabel("Estimated Success Probability (θ)")
ax1.set_ylabel("Probability Density")
ax1.legend(loc='upper left', fontsize=8.5)
ax1.grid(True, linestyle='--', alpha=0.5)

# Panel 2: Cumulative Regret over 365 Days
days_axis = np.arange(1, n_days + 1)
ax2.plot(days_axis, random_regret, color='#d62728', linestyle='--', linewidth=2, label="Random Strategy (No Learning)")
ax2.plot(days_axis, ts_regret, color='#2ca02c', linewidth=2.5, label="Thompson Sampling (Bayesian RL)")
ax2.fill_between(days_axis, ts_regret, random_regret, color='#2ca02c', alpha=0.1, label="Saved Regret in 2027")

ax2.set_title("Cumulative Regret Across the 365 Days of 2027", fontsize=12, fontweight='bold')
ax2.set_xlabel("Day of the Year (2027)")
ax2.set_ylabel("Cumulative Regret")
ax2.legend(loc='upper left')
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()