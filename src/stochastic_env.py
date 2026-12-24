import numpy as np

# Acciones: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_ARROWS = ["↑", "→", "↓", "←"]


class StochasticGridMDP:
  """Gridworld estocástico 5x5 con zonas de riesgo (penalización) y meta."""

  def __init__(self, size: int = 5, slip_prob: float = 0.20, reward_noise: float = 0.35):
    self.size = size
    self.n_states = size * size
    self.n_actions = 4
    self.slip_prob = slip_prob
    self.reward_noise = reward_noise
    self.start = (size - 1, 0)
    self.goal = (0, size - 1)
    # Celdas de riesgo en el centro del mapa
    self.hazards = {(2, 1), (2, 2), (1, 2), (3, 3)}

  def to_state(self, r: int, c: int) -> int:
    return r * self.size + c

  def to_rc(self, s: int) -> tuple[int, int]:
    return divmod(s, self.size)

  def _move(self, r: int, c: int, action: int) -> tuple[int, int]:
    dr, dc = ACTIONS[action]
    nr = int(np.clip(r + dr, 0, self.size - 1))
    nc = int(np.clip(c + dc, 0, self.size - 1))
    return nr, nc

  def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
    r, c = self.to_rc(s)
    if (r, c) == self.goal:
      return s, 0.0, True

    if rng.random() < self.slip_prob:
      exec_a = int(rng.integers(0, self.n_actions))
    else:
      exec_a = a

    nr, nc = self._move(r, c, exec_a)
    done = (nr, nc) == self.goal

    if done:
      base_r = 10.0
    elif (nr, nc) in self.hazards:
      base_r = -4.5
    else:
      base_r = -0.25

    reward = float(base_r + (0.0 if done else rng.normal(0.0, self.reward_noise)))
    return self.to_state(nr, nc), reward, done


def collect_offline_dataset(
    env: StochasticGridMDP,
    n_episodes: int = 120,
    max_steps: int = 35,
    epsilon_behavior: float = 0.35,
    seed: int = 42,
) -> dict:
  """Recolecta un dataset histórico fijo usando una política de comportamiento subóptima."""
  rng = np.random.default_rng(seed)
  states, actions, rewards, next_states, dones = [], [], [], [], []
  sa_counts = np.zeros((env.n_states, env.n_actions), dtype=int)

  for _ in range(n_episodes):
    s = env.to_state(*env.start)
    for _ in range(max_steps):
      r, c = env.to_rc(s)
      if rng.random() < epsilon_behavior:
        a = int(rng.integers(0, env.n_actions))
      else:
        # Política heurística subóptima: tiende hacia arriba o derecha
        candidates = []
        if r > 0:
          candidates.append(0)
        if c < env.size - 1:
          candidates.append(1)
        a = int(rng.choice(candidates)) if candidates else int(rng.integers(0, env.n_actions))

      ns, rew, done = env.step(s, a, rng)
      states.append(s)
      actions.append(a)
      rewards.append(rew)
      next_states.append(ns)
      dones.append(done)
      sa_counts[s, a] += 1

      s = ns
      if done:
        break

  return {
      "s": np.array(states, dtype=int),
      "a": np.array(actions, dtype=int),
      "r": np.array(rewards, dtype=float),
      "ns": np.array(next_states, dtype=int),
      "d": np.array(dones, dtype=float),
      "sa_counts": sa_counts,
  }
