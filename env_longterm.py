import numpy as np


class LongTermOBDEnv:
    """
    Long-term recommendation environment with
    - stochastic rewards
    - latent user engagement
    - non-stationary market states
    """

    MARKET_STATES = [
        "stable_quality_market",
        "novelty_driven_market",
        "user_fatigue_market",
        "high_variance_market",
    ]

    def __init__(
        self,
        feedback,
        horizon=2000,
        n_market_states=4,
        market_shift_prob=0.05,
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
        self.n_market_states = n_market_states
        self.market_shift_prob = market_shift_prob
        self.n_engagement_bins = n_engagement_bins

        self.rng = np.random.RandomState(seed)

        # market-state-dependent reward scaling
        self.market_intensity = np.array([0.9, 1.3, 0.8, 1.4])

        # latent user parameters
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
        engagement_bin = int(self.user_engagement * self.n_engagement_bins)
        engagement_bin = np.clip(engagement_bin, 0, self.n_engagement_bins - 1)
        return self.current_market_state * self.n_engagement_bins + engagement_bin

    # =========================
    # Initialization
    # =========================
    def reset(self):
        self.t = 0
        self.current_market_state = 0  # start from stable quality market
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
        - maximizes short-term clicks
        - may reduce long-term user engagement
        """
        return (action % 2) == 0

    # =========================
    # Reward model
    # =========================
    def _base_click_probability(self, engagement, promotion_focused):
        """
        Base click probability before market scaling.
        """
        if self.current_market_state in (0, 2):  # stable / fatigue markets
            if promotion_focused:
                return 0.15 + 0.10 * (1.0 - engagement)
            else:
                return 0.02 + 0.20 * engagement
        else:  # novelty / high-variance markets
            if promotion_focused:
                return 0.02 + 0.20 * engagement
            else:
                return 0.15 + 0.10 * (1.0 - engagement)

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
    # Market state transition
    # =========================
    def _maybe_shift_market_state(self):
        if self.rng.rand() < self.market_shift_prob:
            self.current_market_state = (
                self.current_market_state + 1
            ) % self.n_market_states

    # =========================
    # Step
    # =========================
    def step(self, action):
        # 1) 현재 시점의 관측 context와 숨겨진 유저 상태(engagement) 읽기
        #    - context: bandit/agent가 실제로 관측하는 정보
        #    - user_engagement: 환경 내부의 latent state (직접 관측 불가)
        context = self._observe_context()
        engagement = self.user_engagement

        # 2) 선택된 action이 어떤 추천 스타일인지 결정
        #    - promotion_focused: 단기 클릭을 강하게 유도하는 추천
        #    - engagement_focused: 장기 관계(engagement)를 중시하는 추천
        promotion_focused = self._is_promotion_focused(action)

        # 3) 현재 유저 engagement와 추천 스타일을 바탕으로
        #    기본 클릭 확률(base click probability) 계산
        base_p = self._base_click_probability(engagement, promotion_focused)

        # 4) 현재 market state에 따른 외생적 효과(트래픽, 품질, 노이즈 등)를 반영
        #    - 같은 추천이라도 시장 국면에 따라 성과가 달라질 수 있음
        p = base_p * self.market_intensity[self.current_market_state]

        # 5) 확률이 비현실적으로 커지거나 작아지는 것을 방지하기 위한 clipping
        p = float(np.clip(p, 0.01, 0.80))

        # 6) 확률적 보상 샘플링 (stochastic reward)
        #    - 동일한 상황에서도 클릭이 될 수도, 안 될 수도 있음
        reward = self._sample_reward(p)

        # 7) 현재 context로부터 유저의 '과도한 프로모션에 대한 민감도' 추정
        #    - 유저마다 promotion_focused 추천에 대한 피로도가 다름
        sensitivity = float(
            1 / (1 + np.exp(-(context @ self.w_engagement_sensitivity)))
        )

        # 8) 관측된 reward와 추천 스타일, 유저 민감도를 바탕으로
        #    유저 engagement(만족/피로 누적 상태) 업데이트
        self.user_engagement = self._update_user_engagement(
            engagement, promotion_focused, reward, sensitivity
        )

        # 9) 확률적으로 market state 전이 (비정상 환경, concept drift)
        #    - 트렌드 변화, 외부 이벤트 등을 추상화
        self._maybe_shift_market_state()

        # 10) 다음 시점에 등장할 새로운 유저/상황(context) 샘플링
        self.current_idx = self._sample_context_index()
        self.t += 1

        # 11) 에피소드 종료 여부 판단
        done = self.t >= self.horizon
        next_context = self._observe_context()

        # 12) 다음 관측, 다음 상태 ID, 보상, 종료 여부 반환
        return next_context, self._encode_state_id(), reward, done

    # =========================
    # Properties
    # =========================
    @property
    def obs_dim(self):
        return self.context_dim

    @property
    def num_states(self):
        return self.n_market_states * self.n_engagement_bins
