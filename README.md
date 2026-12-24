# Offline RL: Conservative Q-Learning (CQL) vs. Standard Q-Learning

A from-scratch **Offline Reinforcement Learning** workstation built with **Python**, **NumPy**, **Matplotlib**, and **Streamlit** implementing **Conservative Q-Learning (CQL)** against standard **Offline Q-Learning** on a fixed logged dataset from a stochastic 5×5 MDP, analyzing **out-of-distribution (OOD) action value overestimation**, real evaluation return, and learned greedy policy maps.

🚀 **Live Demo:** [Try the Offline RL CQL Lab Here](https://oscar-offline-rl-cql.streamlit.app/)

## Modular Offline RL Architecture
```mermaid
flowchart LR
    A["Stochastic 5×5 MDP<br/>Hazards, Slip Noise & Goal"] --> B["Fixed Logged Dataset<br/>Suboptimal ε-Behavior Policy"]
    B --> C["Standard Offline Q-Learning<br/>Unregularized TD Updates"]
    B --> D["Conservative Q-Learning (CQL)<br/>TD + α·logsumexp(Q) Penalty"]
    C & D --> E["Policy Evaluation<br/>True Return • OOD Q-Drift • V(s) Map"]
```

## Project Structure
* `src/stochastic_env.py` — Defines the stochastic 5×5 gridworld MDP with slip probability, noisy rewards, hazard penalties, and a fixed-dataset collector driven by a suboptimal behavior policy.
* `src/offline_rl_solvers.py` — Implements both standard **Offline Q-Learning** ($\alpha_{\text{CQL}} = 0$) and **Conservative Q-Learning** ($\alpha_{\text{CQL}} > 0$) with `logsumexp` regularization, alongside greedy policy evaluation and overestimation-gap tracking.
* `app.py` — Interactive Streamlit workstation with controls for the CQL penalty ($\alpha_{\text{CQL}}$), logged dataset size, behavior exploration ($\varepsilon$), slip noise, and training epochs, plotting real evaluation return, OOD Q-value drift, and the learned $V(s)$ heatmap with policy arrows.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **OOD Value Regularization:** Adds the CQL conservative penalty pushing down `logsumexp(Q(s, ·))` while anchoring in-dataset state-action pairs `(s, a_data)` to curb extrapolation error on unseen actions.
* **Quantitative Overestimation Diagnostics:** Measures both the **initial-state overestimation gap** ($Q_0 - V_{\text{true}}$) and the percentage of unseen `(s, a)` pairs in the logged buffer.
* **Visual Policy Inspection:** Renders the learned value function $V(s) = \max_a Q_{\text{CQL}}(s, a)$ alongside greedy action arrows around hazards toward the goal state.
<img width="918" height="407" alt="image" src="https://github.com/user-attachments/assets/f03c3501-193c-417a-b81f-3c335b8c6b59" />
