import numpy as np


class TabularQLearning:
    def __init__(
        self,
        n_states,
        n_actions,
        gamma=0.95,
        alpha=0.1,
        epsilon=0.1,
        seed=42,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.rng = np.random.RandomState(seed)

        self.Q = np.zeros((n_states, n_actions), dtype=float)
        self.policy_name = f"Qlearning(gamma={gamma})"

    def select_action(self, state_id):
        if self.rng.rand() < self.epsilon:
            return int(self.rng.randint(self.n_actions))

        q = self.Q[state_id]
        max_q = np.max(q)
        candidates = np.flatnonzero(q == max_q)
        return int(self.rng.choice(candidates))

    def update(self, state_id, action, reward, next_state_id, done=False):
        best_next = 0.0 if done else float(np.max(self.Q[next_state_id]))
        td_target = float(reward) + self.gamma * best_next
        td_error = td_target - self.Q[state_id, action]
        self.Q[state_id, action] += self.alpha * td_error
