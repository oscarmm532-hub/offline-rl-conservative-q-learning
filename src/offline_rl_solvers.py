import numpy as np
from stochastic_env import StochasticGridMDP


def _logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
  m = np.max(x, axis=axis, keepdims=True)
  return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def evaluate_policy(
    env: StochasticGridMDP,
    Q: np.ndarray,
    n_eval: int = 80,
    max_steps: int = 40,
    gamma: float = 0.95,
    seed: int = 123,
) -> dict:
  """Evalúa el retorno real descontado y la tasa de éxito de la política greedy sobre Q."""
  rng = np.random.default_rng(seed)
  returns = []
  successes = 0
  init_q_vals = []
  s0 = env.to_state(*env.start)

  for _ in range(n_eval):
    s = s0
    disc = 1.0
    total_r = 0.0
    init_q_vals.append(float(np.max(Q[s0])))
    for _ in range(max_steps):
      a = int(np.argmax(Q[s]))
      ns, rew, done = env.step(s, a, rng)
      total_r += disc * rew
      disc *= gamma
      s = ns
      if done:
        successes += 1
        break
    returns.append(total_r)

  mean_ret = float(np.mean(returns))
  mean_est_q0 = float(np.mean(init_q_vals))
  return {
      "mean_return": mean_ret,
      "std_return": float(np.std(returns)),
      "success_rate_pct": 100.0 * successes / max(n_eval, 1),
      "est_q0": mean_est_q0,
      "overestimation_gap": mean_est_q0 - mean_ret,
  }


def train_offline_q(
    env: StochasticGridMDP,
    dataset: dict,
    cql_alpha: float = 0.0,
    n_epochs: int = 35,
    lr: float = 0.15,
    gamma: float = 0.95,
    seed: int = 42,
) -> dict:
  """Entrena Offline Q-Learning estándar (cql_alpha=0) o Conservative Q-Learning (cql_alpha>0)."""
  rng = np.random.default_rng(seed)
  Q = np.zeros((env.n_states, env.n_actions), dtype=float)
  s_arr, a_arr, r_arr, ns_arr, d_arr = (
      dataset["s"],
      dataset["a"],
      dataset["r"],
      dataset["ns"],
      dataset["d"],
  )
  n_data = len(s_arr)
  idx_all = np.arange(n_data)

  ret_curve = []
  q0_curve = []
  ood_q_curve = []

  sa_counts = dataset["sa_counts"]
  ood_mask = sa_counts == 0
  s0 = env.to_state(*env.start)

  for _ in range(n_epochs):
    rng.shuffle(idx_all)
    for i in idx_all:
      s = int(s_arr[i])
      a = int(a_arr[i])
      rew = float(r_arr[i])
      ns = int(ns_arr[i])
      done = float(d_arr[i])

      target = rew + (0.0 if done > 0.5 else gamma * float(np.max(Q[ns])))
      td_err = Q[s, a] - target

      # Gradiente TD estándar
      Q[s, a] -= lr * td_err

      # Regularización CQL: penaliza logsumexp(Q[s, :]) y empuja arriba Q[s, a_data]
      if cql_alpha > 0.0:
        lse = float(_logsumexp(Q[s]))
        probs = np.exp(Q[s] - lse)
        grad_cql = cql_alpha * probs
        grad_cql[a] -= cql_alpha
        Q[s] -= lr * grad_cql

    ev = evaluate_policy(env, Q, n_eval=40, gamma=gamma, seed=seed + 99)
    ret_curve.append(ev["mean_return"])
    q0_curve.append(float(np.max(Q[s0])))
    if np.any(ood_mask):
      ood_q_curve.append(float(np.mean(Q[ood_mask])))
    else:
      ood_q_curve.append(0.0)

  final_eval = evaluate_policy(env, Q, n_eval=100, gamma=gamma, seed=seed + 500)
  return {
      "Q": Q,
      "ret_curve": np.array(ret_curve, dtype=float),
      "q0_curve": np.array(q0_curve, dtype=float),
      "ood_q_curve": np.array(ood_q_curve, dtype=float),
      "eval": final_eval,
  }
