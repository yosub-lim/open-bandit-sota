import numpy as np

class LongTermOBDEnv:
    def __init__(
        self,
        feedback,
        horizon=2000,
        n_seasons=4,
        sat_init=0.5,
        drift_prob=0.05,
        seed=42,
        n_sat_bins=5,
    ):
        self.feedback = feedback
        self.X = feedback["context"]
        self.n_rounds = self.X.shape[0]
        self.d_base = self.X.shape[1]
        self.n_actions = feedback["n_actions"]

        self.horizon = horizon
        self.n_seasons = n_seasons
        self.sat_init = sat_init
        self.drift_prob = drift_prob
        self.rng = np.random.RandomState(seed)

        self.n_sat_bins = n_sat_bins
        self.season_factors = np.array([0.9, 1.3, 0.8, 1.4])
        self.w_init = self.rng.normal(0, 0.1, size=self.d_base)
        self.w_sens = self.rng.normal(0, 0.1, size=self.d_base)

        self.reset()

    def _sample_index(self):
        return self.rng.randint(self.n_rounds)

    def _encode_state(self):
        sat_bin = int(self.satisfaction * self.n_sat_bins)
        sat_bin = np.clip(sat_bin, 0, self.n_sat_bins - 1)
        return self.season * self.n_sat_bins + sat_bin

    def _get_augmented_context(self):
        # sat/season은 숨겨진 latent state로 만들고,
        # bandit은 오직 OBD context만 보게 함
        return self.X[self.idx]

    def reset(self):
        self.t = 0
        self.season = 0
        self.idx = self._sample_index()

        context = self._get_augmented_context()

        # context → scalar sensitivity (0~1)
        sat0 = float(1 / (1 + np.exp(-(context @ self.w_init))))  # sigmoid
        self.satisfaction = float(np.clip(sat0, 0.0, 1.0))

        state_id = self._encode_state()
        return context, state_id

    def step(self, action):
        sat = self.satisfaction

        # aggressive vs gentle 구분
        is_aggressive = (action % 2 == 0)

        # --- 시즌별로 payoff 패턴 뒤집기 ---
        if self.season in [0, 2]:
            # 시즌 0,2: gentle이 장기적으로 더 좋은 구조 (만족도가 높은 사람들의 클릭률이 높아짐)
            if is_aggressive:
                base_p = 0.15 + 0.10 * (1.0 - sat)
            else:
                base_p = 0.02 + 0.20 * sat
        else:
            # 시즌 1,3: aggressive가 더 좋은 구조 (만족도가 냦은 사람들의 클릭률이 높아짐)
            if is_aggressive:
                base_p = 0.02 + 0.20 * sat
            else:
                base_p = 0.15 + 0.10 * (1.0 - sat)

        # 시즌 보정
        s_factor = self.season_factors[self.season]
        p = base_p * s_factor
        p = float(np.clip(p, 0.01, 0.80)) # 확률이 너무 튀지 않게 clipping

        reward = self.rng.binomial(1, p) # 0 or 1

        # --- satisfaction dynamics ---
        new_sat = sat
        context = self.X[self.idx]
        user_sens = float(1 / (1 + np.exp(-(context @ self.w_sens))))  # 0~1

        # aggressive 추천을 싫어하는 정도
        if is_aggressive:
            if reward == 1:
                new_sat -= 0.10 + 0.25 * user_sens
            else:
                new_sat -= 0.20 + 0.30 * user_sens
        else:
            if reward == 1:
                new_sat += 0.20 + 0.25 * (1.0 - user_sens)
            else:
                new_sat -= 0.01 + 0.03 * user_sens

        self.satisfaction = float(np.clip(new_sat, 0.0, 1.0))

        # --- season drift ---
        if self.rng.rand() < self.drift_prob:
            self.season = (self.season + 1) % self.n_seasons

        # 다음 context index 샘플
        self.idx = self._sample_index()
        self.t += 1

        done = self.t >= self.horizon
        next_context = self._get_augmented_context()
        next_state_id = self._encode_state()

        return next_context, next_state_id, reward, done

    @property
    def obs_dim(self):
        return self.d_base  # context만 보게 바꿨다면 이쪽도 d_base로 수정하는 게 일관됨

    @property
    def num_states(self):
        return self.n_seasons * self.n_sat_bins
