import numpy as np


class LongTermOBDEnv:
    """
    Long-term recommendation environment with
    - stochastic rewards (click noise)
    - latent user engagement (hidden state)
    """

    def __init__(
        self,
        feedback,
        horizon=2000,
        seed=42,
        n_engagement_bins=5,
    ):
        # ----- logged bandit data -----
        self.feedback = feedback
        self.contexts = feedback["context"]
        self.n_rounds, self.context_dim = self.contexts.shape
        self.n_actions = feedback["n_actions"]

        # ----- environment parameters -----
        self.horizon = horizon
        self.n_engagement_bins = n_engagement_bins

        self.rng = np.random.RandomState(seed)

        # latent user parameters (user heterogeneity)
        self.w_init_engagement = self.rng.normal(0, 0.1, size=self.context_dim)
        self.w_engagement_sensitivity = self.rng.normal(0, 0.1, size=self.context_dim)

        self.reset()

    # =========================
    # Sampling helpers
    # =========================
    def _sample_context_index(self):
        return self.rng.randint(self.n_rounds)

    def _observe_context(self):
        return self.contexts[self.current_idx]

    # =========================
    # Latent state encoding
    # =========================
    def _encode_state_id(self):
        """Tabular Q-learning용 state id: engagement만 discretize."""
        engagement_bin = int(self.user_engagement * self.n_engagement_bins)
        engagement_bin = int(np.clip(engagement_bin, 0, self.n_engagement_bins - 1))
        return engagement_bin

    # =========================
    # Initialization
    # =========================
    def reset(self):
        self.t = 0
        self.current_idx = self._sample_context_index()

        context = self._observe_context()

        # initial user engagement inferred from context
        raw = context @ self.w_init_engagement
        self.user_engagement = float(1 / (1 + np.exp(-raw)))

        return context, self._encode_state_id()

    # =========================
    # Recommendation semantics
    # =========================
    @staticmethod
    def _is_promotion_focused(action):
        """
        Promotion-focused recommendation:
        - tends to maximize short-term clicks
        - may reduce long-term user engagement (fatigue)
        """
        return (action % 2) == 0

    # =========================
    # Reward model
    # =========================
    @staticmethod
    def _base_click_probability(engagement, promotion_focused):
        """
        Stationary base click probability (no market states).
        - promotion_focused: 상대적으로 단기 클릭을 뽑기 쉬움
        - engagement_focused: engagement가 높아질수록 클릭이 더 잘 나오는 구조
        """
        if promotion_focused:
            # engagement가 낮을 때도 클릭을 어느 정도 뽑아내지만(프로모션/자극),
            # engagement가 높아질수록 오히려 효율이 떨어지는 형태로 설계
            base_p = 0.15 + 0.10 * (1.0 - engagement)
        else:
            # 장기 관계형 추천: engagement가 높을수록 클릭 확률이 커짐
            base_p = 0.02 + 0.20 * engagement

        return float(base_p)

    def _sample_reward(self, p):
        return int(self.rng.binomial(1, p))

    # =========================
    # User engagement dynamics
    # =========================
    @staticmethod
    def _update_user_engagement(engagement, promotion_focused, reward, sensitivity):
        """
        User engagement evolves based on:
        - recommendation style
        - observed reward
        - user sensitivity to over-promotion
        """
        if promotion_focused:
            if reward:
                engagement -= 0.10 + 0.25 * sensitivity
            else:
                engagement -= 0.20 + 0.30 * sensitivity
        else:
            if reward:
                engagement += 0.20 + 0.25 * (1.0 - sensitivity)
            else:
                engagement -= 0.01 + 0.03 * sensitivity

        return float(np.clip(engagement, 0.0, 1.0))

    # =========================
    # Step
    # =========================
    def step(self, action):
        # 1) 관측 context + latent engagement 읽기
        context = self._observe_context()
        engagement = self.user_engagement

        # 2) 추천 스타일 결정
        promotion_focused = self._is_promotion_focused(action)

        # 3) engagement & 추천 스타일 기반 클릭 확률 계산 (stationary)
        p = self._base_click_probability(engagement, promotion_focused)

        # 4) 확률 clipping
        p = float(np.clip(p, 0.01, 0.80))

        # 5) 확률적 보상 샘플링
        reward = self._sample_reward(p)

        # 6) 유저 민감도 추정 (context-dependent)
        sensitivity = float(1 / (1 + np.exp(-(context @ self.w_engagement_sensitivity))))

        # 7) engagement 업데이트
        self.user_engagement = self._update_user_engagement(
            engagement, promotion_focused, reward, sensitivity
        )

        # 8) 다음 context 샘플링 + time
        self.current_idx = self._sample_context_index()
        self.t += 1

        done = self.t >= self.horizon
        next_context = self._observe_context()

        return next_context, self._encode_state_id(), reward, done

    # =========================
    # Properties
    # =========================
    @property
    def obs_dim(self):
        return self.context_dim

    @property
    def num_states(self):
        return self.n_engagement_bins
