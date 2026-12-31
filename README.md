# Weekly Challenge 49: New Year's Special — Bayesian Multi-Armed Bandits (Thompson Sampling from Scratch)

## Description
To celebrate the arrival of **2027** in Week 49 of my 52-week challenge, I implemented **Thompson Sampling**—a Bayesian Reinforcement Learning algorithm for the Multi-Armed Bandit problem—entirely from scratch using pure Python, NumPy, and Matplotlib.

Every New Year, we set multiple resolutions with limited daily time and unknown long-term consistency rates. Thompson Sampling treats each habit as a stochastic arm with an unknown reward probability $\theta_k$, dynamically balancing **exploration** (trying new habits) and **exploitation** (focusing on the highest-return routines) across all 365 days of the year.

## How it works (The Math)
1. **Beta Conjugate Prior:** Each resolution starts on January 1 with a uniform prior $\text{Beta}(\alpha_k = 1, \beta_k = 1)$.
2. **Stochastic Sampling:** Each day, the algorithm draws a sample $\hat{\theta}_k \sim \text{Beta}(\alpha_k, \beta_k)$ for every resolution and selects the arm with the highest sampled value:
   $$a_t = \arg\max_k \hat{\theta}_k$$
3. **Bayesian Posterior Update:** After observing a binary outcome $r_t \in \{0, 1\}$ (habit completed or missed), the Beta parameters update analytically:
   $$\alpha_k \leftarrow \alpha_k + r_t, \qquad \beta_k \leftarrow \beta_k + (1 - r_t)$$
4. **Log-Space Stability:** To plot the final Beta PDFs after 365 days without floating-point overflow from $\Gamma(\alpha + \beta)$, the density is computed in log-space via `math.lgamma`.

## Technical Highlights
* **Zero SciPy/RL Dependencies:** Both Bayesian sampling and log-gamma probability density visualizations are built natively.
* **Regret Minimization:** Demonstrates sublinear cumulative regret over 365 days compared to a naive random baseline.

## Dependencies
* Python 3.14.3
* NumPy
* Matplotlib
