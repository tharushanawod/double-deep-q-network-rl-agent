import numpy as np

from dynamic.dynamic_actions import ACTION_SPACE

NUM_ACTIONS = len(ACTION_SPACE)

def build_action_mask(valid_ids):

    mask = np.zeros(
        NUM_ACTIONS,
        dtype=bool
    )

    mask[valid_ids] = True

    return mask

def select_masked_action(q_values, action_mask):

    if not action_mask.any():
        raise ValueError(
            "No valid actions available."
        )

    masked_q_values = np.where(
        action_mask,
        q_values,
        -np.inf
    )

    return int(np.argmax(masked_q_values))