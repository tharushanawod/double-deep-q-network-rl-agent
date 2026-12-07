import random
import numpy as np

from collections import deque

from dynamic.state_encoder import STATE_SIZE
from dynamic.action_mask import NUM_ACTIONS

BUFFER_CAPACITY = 10000
BATCH_SIZE = 32

class ReplayBuffer:

    def __init__(
        self,
        capacity=BUFFER_CAPACITY,
        seed=42
    ):

        self.buffer = deque(maxlen=capacity)

        self.rng = random.Random(seed)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action_mask
    ):

        if done:

            next_state = np.zeros(
                STATE_SIZE,
                dtype=np.float32
            )

            next_action_mask = np.zeros(
                NUM_ACTIONS,
                dtype=bool
            )

        experience = (
            state.copy(),
            action,
            reward,
            next_state.copy(),
            done,
            next_action_mask.copy()
        )

        self.buffer.append(experience)        

    def sample(self, batch_size=BATCH_SIZE):

        if len(self.buffer) < batch_size:

            raise ValueError(
                "Not enough experiences."
            )

        batch = self.rng.sample(
            list(self.buffer),
            batch_size
        )

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            next_action_masks

        ) = zip(*batch)

        return {

            "states": np.array(
                states,
                dtype=np.float32
            ),

            "actions": np.array(
                actions,
                dtype=np.int64
            ),

            "rewards": np.array(
                rewards,
                dtype=np.float32
            ),

            "next_states": np.array(
                next_states,
                dtype=np.float32
            ),

            "dones": np.array(
                dones,
                dtype=bool
            ),

            "next_action_masks": np.array(
                next_action_masks,
                dtype=bool
            )
        }        

    def __len__(self):

        return len(self.buffer)