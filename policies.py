import numpy as np

class DiscountedLinUCB:
    def __init__(self, dim, n_actions, len_list=1, alpha=1.0, gamma=0.99):
        self.dim = dim
        self.n_actions = n_actions
        self.len_list = len_list
        self.alpha = alpha
        self.gamma = gamma

        self.A = [np.eye(dim) for _ in range(n_actions)]
        self.b = [np.zeros(dim) for _ in range(n_actions)]

        self.policy_name = f"dLinUCB(gamma={gamma})"
        self.policy_type = "contextual"

    def update_params(self, action, reward, context):
        x = context.reshape(-1)
        self.A[action] = self.gamma * self.A[action] + np.outer(x, x)
        self.b[action] = self.gamma * self.b[action] + reward * x

    def select_action(self, context):
        x = context.reshape(-1)
        scores = []
        eps = 1e-6
        for a in range(self.n_actions):
            A = self.A[a]
            A_reg = A + eps * np.eye(self.dim)
            try:
                A_inv = np.linalg.inv(A_reg)
            except np.linalg.LinAlgError:
                A_inv = np.linalg.pinv(A_reg)

            theta = A_inv @ self.b[a]
            var = x @ A_inv @ x
            var = max(var, 0.0)
            ucb = self.alpha * np.sqrt(var)
            scores.append(theta @ x + ucb)

        a = int(np.argmax(scores))
        return np.array([a], dtype=int)


class TabularQLearning:
    def __init__(self, n_states, n_actions, gamma=0.95, alpha=0.1, epsilon=0.1, seed=42):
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
            return self.rng.randint(self.n_actions)
        else:
            return int(np.argmax(self.Q[state_id]))

    def update(self, state_id, action, reward, next_state_id):
        best_next = np.max(self.Q[next_state_id])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state_id, action]
        self.Q[state_id, action] += self.alpha * td_error
