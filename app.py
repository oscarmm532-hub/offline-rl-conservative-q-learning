import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from offline_rl_solvers import train_offline_q
from stochastic_env import ACTION_ARROWS, StochasticGridMDP, collect_offline_dataset

st.set_page_config(
    page_title="Offline RL: Conservative Q-Learning (CQL)",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Offline RL: Conservative Q-Learning (CQL) vs. Standard Q-Learning")
st.markdown(
    "From-scratch **Conservative Q-Learning (CQL)** built with **Python**, **NumPy**, **Matplotlib**,"
    " and **Streamlit** on a fixed logged dataset from a stochastic 5×5 MDP, analyzing **OOD value"
    " overestimation** and real evaluation return."
)

with st.sidebar:
  st.header("Offline RL & Dataset Controls")
  cql_alpha = st.slider("CQL Penalty (α_CQL)", 0.05, 1.50, 0.45, 0.05)
  n_episodes = st.slider("Logged Dataset Episodes", 30, 220, 90, 15)
  epsilon_behavior = st.slider("Behavior Policy Exploration (ε)", 0.10, 0.70, 0.30, 0.05)
  slip_prob = st.slider("Environment Slip Probability", 0.05, 0.40, 0.20, 0.05)
  n_epochs = st.slider("Offline Training Epochs", 15, 60, 35, 5)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

env = StochasticGridMDP(size=5, slip_prob=slip_prob)
dataset = collect_offline_dataset(
    env,
    n_episodes=n_episodes,
    epsilon_behavior=epsilon_behavior,
    seed=int(seed),
)

std_res = train_offline_q(env, dataset, cql_alpha=0.0, n_epochs=n_epochs, seed=int(seed))
cql_res = train_offline_q(env, dataset, cql_alpha=cql_alpha, n_epochs=n_epochs, seed=int(seed))

ood_pct = 100.0 * float(np.mean(dataset["sa_counts"] == 0))
ret_gain = cql_res["eval"]["mean_return"] - std_res["eval"]["mean_return"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("CQL Eval Return", f"{cql_res['eval']['mean_return']:.2f}", delta=f"{ret_gain:+.2f} vs Std Q")
m2.metric("Std Offline Q Return", f"{std_res['eval']['mean_return']:.2f}", delta=f"{std_res['eval']['success_rate_pct']:.0f}% goal rate")
m3.metric("CQL Overestimation Gap", f"{cql_res['eval']['overestimation_gap']:+.2f}", delta=f"Std: {std_res['eval']['overestimation_gap']:+.2f}")
m4.metric("Unseen (OOD) (s,a) Pairs", f"{ood_pct:.1f}%")

col_curves, col_map = st.columns([1.15, 1.0])

with col_curves:
  st.subheader("1. Real Evaluation Return & OOD Q-Value Drift")
  epochs = np.arange(1, n_epochs + 1)
  fig1, (ax_r, ax_q) = plt.subplots(2, 1, figsize=(6.4, 5.2), dpi=120, sharex=True)

  ax_r.plot(epochs, std_res["ret_curve"], color="#dc2626", linestyle="--", linewidth=2.0, label="Standard Offline Q")
  ax_r.plot(epochs, cql_res["ret_curve"], color="#2563eb", linewidth=2.2, label=f"CQL (α={cql_alpha:.2f})")
  ax_r.set_ylabel("Eval Return")
  ax_r.set_title("Discounted Policy Return on True Environment", fontsize=10.1, fontweight="bold")
  ax_r.legend(fontsize=8.0, loc="lower right")
  ax_r.grid(True, linestyle="--", alpha=0.35)

  ax_q.plot(epochs, std_res["ood_q_curve"], color="#dc2626", linestyle="--", linewidth=2.0, label="Std Q mean on OOD (s,a)")
  ax_q.plot(epochs, cql_res["ood_q_curve"], color="#10b981", linewidth=2.2, label="CQL mean on OOD (s,a)")
  ax_q.set_xlabel("Offline Training Epoch")
  ax_q.set_ylabel("Mean OOD Q-Value")
  ax_q.set_title("Out-of-Distribution (OOD) Action Value Control", fontsize=10.1, fontweight="bold")
  ax_q.legend(fontsize=8.0, loc="upper left")
  ax_q.grid(True, linestyle="--", alpha=0.35)

  fig1.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.10, hspace=0.22)
  st.pyplot(fig1)
  plt.close(fig1)

with col_map:
  st.subheader("2. CQL Learned Value Map V(s) & Greedy Policy")
  fig2, ax2 = plt.subplots(figsize=(5.6, 5.2), dpi=120)
  V = np.max(cql_res["Q"], axis=1).reshape(env.size, env.size)
  im = ax2.imshow(V, cmap="viridis", origin="upper")
  fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="max_a Q_CQL(s, a)")

  for r in range(env.size):
    for c in range(env.size):
      s = env.to_state(r, c)
      if (r, c) == env.goal:
        txt = "G"
        col = "#fef08a"
      elif (r, c) in env.hazards:
        txt = "X"
        col = "#fca5a5"
      else:
        txt = ACTION_ARROWS[int(np.argmax(cql_res["Q"][s]))]
        col = "white"
      ax2.text(c, r, txt, ha="center", va="center", color=col, fontsize=15, fontweight="bold")

  ax2.set_xticks(range(env.size))
  ax2.set_yticks(range(env.size))
  ax2.set_title("CQL Policy (G=Goal, X=Hazard)", fontsize=10.1, fontweight="bold")
  fig2.subplots_adjust(left=0.08, right=0.92, top=0.90, bottom=0.10)
  st.pyplot(fig2)
  plt.close(fig2)
