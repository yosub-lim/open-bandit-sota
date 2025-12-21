import numpy as np


class LongTermOBDEnv:
    """
    Long-term recommendation environment with
    - stochastic rewards (click noise)
    - latent user engagement (hidden state)
    - churn as a tiny long-term risk signal
    """

    def __init__(
        self,
        feedback,
        horizon=2000,
        seed=42,
        n_engagement_bins=5,
        churn_base=0.0005,
        churn_slope=0.02,
        promo_churn_boost=0.002,
    ):
        # ----- logged bandit data -----
        self.feedback = feedback
        self.contexts = feedback["context"]
        self.n_rounds, self.context_dim = self.contexts.shape
        self.n_actions = feedback["n_actions"]

        # [ADD] user_type 정보
        self.user_type_id = feedback["user_type_id"]
        self.n_user_types = int(feedback["n_user_types"])

        # ----- environment parameters -----
        self.horizon = horizon
        self.n_engagement_bins = n_engagement_bins

        self.rng = np.random.RandomState(seed)

        self.w_init_engagement = self.rng.normal(0, 0.1, size=self.context_dim)

        self.churn_base = churn_base
        self.churn_slope = churn_slope
        self.promo_churn_boost = promo_churn_boost

        # [NEW] engagement state per user_type (segment)
        # init once; persists across steps/episodes unless you reset it explicitly
        self.engagement_by_user_type = self.rng.beta(
            a=1.5, b=2.5, size=self.n_user_types
        ).astype(float)

        self.reset()

    # =========================
    # Sampling helpers
    # =========================
    def _sample_context_index(self):
        # sample any logged interaction row
        return int(self.rng.randint(self.n_rounds))

    def _observe_context(self):
        return self.contexts[self.current_idx]

    def _current_user_type(self):
        return int(self.user_type_id[self.current_idx])

    # =========================
    # Latent state encoding
    # =========================
    def _encode_state_id(self, user_type, engagement):
        engagement_bin = int(engagement * self.n_engagement_bins)
        engagement_bin = int(np.clip(engagement_bin, 0, self.n_engagement_bins - 1))
        return user_type * self.n_engagement_bins + engagement_bin

    # =========================
    # Initialization
    # =========================
    def reset(self):
        self.t = 0

        self.current_idx = self._sample_context_index()

        ut = self._current_user_type()
        eng = float(self.engagement_by_user_type[ut])

        context = self._observe_context()
        return context, self._encode_state_id(ut, eng)

    # =========================
    # Recommendation semantics
    # =========================
    @staticmethod
    def _is_promotion_focused(action):
        """
        Promotion-focused recommendation:
        - tends to maximize short-term clicks in some states
        - may reduce long-term user engagement (fatigue)
        """
        return (action % 2) == 0

    # =========================
    # Reward model
    # =========================
    @staticmethod
    def _base_click_probability(engagement, promotion_focused):
        """
        ✅ engagement 상태에 따라 '최적 action'이 바뀌는 구조.
        - engagement 낮을 때: engagement_focused가 클릭도 더 잘 나옴 (회복 루트)
        - engagement 높을 때: promotion_focused가 클릭이 더 잘 나옴 (수확 루트)
        => state 기반 스위칭 정책이 필요하므로 Q-learning에 유리.
        """
        if promotion_focused:
            # e=0 -> 0.06, e=1 -> 0.34 (높아질수록 잘 먹힘)
            p = 0.06 + 0.28 * engagement
        else:
            # e=0 -> 0.22, e=1 -> 0.26 (낮을 때 회복용으로 유리)
            p = 0.22 + 0.04 * engagement

        return float(p)

    def _sample_reward(self, p):
        return int(self.rng.binomial(1, p))

    # =========================
    # User engagement dynamics
    # =========================
    @staticmethod
    def _update_user_engagement(engagement, promotion_focused, reward):
        """
        ✅ 단순하지만 long-term이 드러나는 dynamics
        - promotion: 클릭을 얻어도 피로 누적 (engagement 감소)
        - focused: 클릭이면 회복 크게, 노클릭이어도 소폭 회복/유지
        """
        if promotion_focused:
            engagement -= 0.02 if reward else 0.05
        else:
            engagement += 0.05 if reward else 0.02

        return float(np.clip(engagement, 0.0, 1.0))

    # =========================
    # Step
    # =========================
    def step(self, action):
        # 1) 관측 context + latent engagement 읽기
        context = self._observe_context()

        ut = self._current_user_type()
        engagement = float(self.engagement_by_user_type[ut])

        # 2) 추천 스타일 결정
        promotion_focused = self._is_promotion_focused(action)

        # 3) engagement & 추천 스타일 기반 클릭 확률 계산 (stationary)
        p = self._base_click_probability(engagement, promotion_focused)
        p = float(np.clip(p, 0.01, 0.80))

        # 4) 확률적 보상 샘플링 (클릭=1, 노클릭=0)
        reward = self._sample_reward(p)

        # [KEY] update only this user_type's engagement
        new_eng = self._update_user_engagement(engagement, promotion_focused, reward)
        self.engagement_by_user_type[ut] = new_eng

        # churn risk depends on this user's (updated) engagement
        churn_p = self.churn_base
        if new_eng < 0.15:
            churn_p += self.churn_slope * (0.15 - new_eng)
        if promotion_focused:
            churn_p += self.promo_churn_boost
        churn_p = float(np.clip(churn_p, 0.0, 0.05))

        # advance time & sample next row (could be different user_type)
        self.current_idx = self._sample_context_index()
        self.t += 1

        done = (self.t >= self.horizon) or (self.rng.rand() < churn_p)

        next_context = self._observe_context()
        next_ut = self._current_user_type()
        next_eng = float(self.engagement_by_user_type[next_ut])

        return next_context, self._encode_state_id(next_ut, next_eng), reward, done

    # =========================
    # Properties
    # =========================
    @property
    def obs_dim(self):
        return self.context_dim

    @property
    def num_states(self):
        return self.n_user_types * self.n_engagement_bins
