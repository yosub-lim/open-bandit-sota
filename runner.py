import numpy as np
import matplotlib.pyplot as plt
import inspect

from obp.policy import (
    Random,
    EpsilonGreedy,
    BernoulliTS,
    LinUCB,
    LinTS,
)

from env_longterm import LongTermOBDEnv
from policies import DiscountedLinUCB, TabularQLearning


def set_plot_style():
    plt.style.use("ggplot")

def run_episode_bandit(env, policy):
    """
    env: LongTermOBDEnv
    policy: obp.policy.* 또는 DiscountedLinUCB
    return: rewards (length <= env.horizon)
    """
    context, state_id = env.reset()
    rewards = []

    # select_action / update_params 시그니처 기반 분기
    sel_sig = inspect.signature(policy.select_action)
    takes_context = (len(sel_sig.parameters) == 1)

    upd_sig = inspect.signature(policy.update_params)
    # bound method라 self 빠진 개수 기준
    accepts_context = (len(upd_sig.parameters) == 3)

    for t in range(env.horizon):
        if takes_context:
            a = int(policy.select_action(context.reshape(1, -1))[0])
        else:
            a = int(policy.select_action()[0])

        next_context, next_state, r, done = env.step(a)
        rewards.append(r)

        if accepts_context:
            policy.update_params(
                action=int(a),
                reward=float(r),
                context=context.reshape(1, -1),
            )
        else:
            policy.update_params(
                action=int(a),
                reward=float(r),
            )

        context = next_context
        if done:
            break

    return np.array(rewards, dtype=float)


def run_episode_qlearning(env, q_policy):
    context, state_id = env.reset()
    rewards = []

    for t in range(env.horizon):
        a = q_policy.select_action(state_id)
        next_context, next_state, r, done = env.step(a)
        rewards.append(r)

        q_policy.update(state_id, a, r, next_state)
        state_id = next_state

        if done:
            break

    return np.array(rewards, dtype=float)


def evaluate_policies(
        feedback,
        horizon=2000,
        n_episodes=5,
        seed=20251212
):
    def make_env(run_seed):
        return LongTermOBDEnv(
            feedback=feedback,
            horizon=horizon,
            seed=run_seed,
        )

    n_actions = feedback["n_actions"]
    d_base = feedback["context"].shape[1]
    dim_aug = d_base

    # bandit 계열 policy 빌더
    bandit_builders = {
        "Random": lambda: Random(n_actions=n_actions, len_list=1, random_state=seed),
        "EpsGreedy": lambda: EpsilonGreedy(n_actions=n_actions, len_list=1, epsilon=0.1, random_state=seed),
        "BernoulliTS": lambda: BernoulliTS(n_actions=n_actions, len_list=1, random_state=seed),
        "LinUCB": lambda: LinUCB(dim=dim_aug, n_actions=n_actions, len_list=1, random_state=seed),
        "LinTS": lambda: LinTS(dim=dim_aug, n_actions=n_actions, len_list=1, random_state=seed),
        "dLinUCB": lambda: DiscountedLinUCB(dim=dim_aug, n_actions=n_actions, len_list=1, alpha=1.0, gamma=0.99),
    }

    # 결과 저장용
    results = {}

    # --- bandit 계열 평가 ---
    for name, builder in bandit_builders.items():
        print(f"\n[Eval] {name}")
        all_cum = []

        for ep in range(n_episodes):
            env = make_env(seed + ep)
            policy = builder()
            rewards = run_episode_bandit(env, policy)
            T = len(rewards)
            cum_avg = np.cumsum(rewards) / (np.arange(T) + 1)
            all_cum.append(cum_avg)

        # 길이가 horizon보다 짧을 수 있으니 padding
        max_T = max(len(c) for c in all_cum)
        padded = np.zeros((n_episodes, max_T))
        for i, c in enumerate(all_cum):
            padded[i, : len(c)] = c
            if len(c) < max_T:
                padded[i, len(c) :] = c[-1]
        mean_cum = padded.mean(axis=0)
        results[name] = mean_cum
        print(f"  final avg reward: {mean_cum[-1]:.4f}")

    # --- Q-learning (ADP) 평가 ---
    print("\n[Eval] Q-learning (ADP)")
    all_cum = []

    env0 = make_env(seed)
    q_policy = TabularQLearning(
        n_states=env0.num_states,
        n_actions=env0.n_actions
    )

    for ep in range(n_episodes):
        env = make_env(seed + ep)
        rewards = run_episode_qlearning(env, q_policy)
        T = len(rewards)
        cum_avg = np.cumsum(rewards) / (np.arange(T) + 1)
        all_cum.append(cum_avg)

    print("Q shape:", q_policy.Q.shape)

    max_T = max(len(c) for c in all_cum)
    padded = np.zeros((n_episodes, max_T))
    for i, c in enumerate(all_cum):
        padded[i, : len(c)] = c
        if len(c) < max_T:
            padded[i, len(c) :] = c[-1]
    mean_cum = padded.mean(axis=0)
    results["Qlearning"] = mean_cum
    print(f"  final avg reward: {mean_cum[-1]:.4f}")

    # --- 플롯 ---
    plt.figure(figsize=(8, 5))
    for name, curve in results.items():
        T = len(curve)
        x = np.arange(T) + 1
        plt.plot(x, curve, label=name)
    plt.xlabel("t")
    plt.ylabel("Average reward per step")
    plt.title("Online performance (OBD-based long-term + drift env)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("performance.png")
    plt.close()
    print("[PLOT] performance.png")
