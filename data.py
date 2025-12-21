import numpy as np
from obp.dataset import OpenBanditDataset


def load_obd():
    dataset = OpenBanditDataset(
        behavior_policy="bts",
        campaign="all",
        data_path="/Users/jeongjun-u/Downloads/open_bandit_dataset",
    )
    feedback = dataset.obtain_batch_bandit_feedback()

    # [ADD] user_type_id 만들기 (에피소드 단위로 고정할 user type)
    user_cols = [f"user_feature_{i}" for i in range(2)]
    user_type_key = (
        dataset.data[user_cols].astype(str).agg("|".join, axis=1).values
    )

    # 문자열 key -> 0..(n_user_types-1) 정수 id로 변환
    _, user_type_id = np.unique(user_type_key, return_inverse=True)
    feedback["user_type_id"] = user_type_id.astype(np.int32)
    feedback["n_user_types"] = int(user_type_id.max() + 1)
    print(f"[INFO] n_user_types={feedback['n_user_types']}")

    print(f"[INFO] rounds={feedback['n_rounds']}  actions={feedback['n_actions']}")
    feedback["position"] = np.zeros_like(feedback["action"], dtype=int)
    return feedback
