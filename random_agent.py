
import random


class RandomAgent:

    def __init__(self, seed=None):

        self.rng = random.Random(seed)

    def select_action(self, state, actions):

        if not actions:
            raise ValueError("No available actions.")

        action = self.rng.choice(actions)

        return action
