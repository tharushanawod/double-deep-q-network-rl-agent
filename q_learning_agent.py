
import random


class ModifiedQLearningAgent:

    def __init__(self, seed=None):

        self.q_table = {}

        self.rng = random.Random(seed)

        self.episode_history = []


    def start_episode(self):

        self.episode_history = []


    def get_q_value(self, state, action):

        return self.q_table.get(
            (state, action),
            0.0
        )


    def select_action(self, state, actions, epsilon):

        if not actions:
            raise ValueError("No available actions.")

        # 1. Exploration

        if self.rng.random() < epsilon:

            return self.rng.choice(actions)

        # 2. Exploitation

        priority = {
            "ADD": 2,
            "NEW_ROUTE": 1,
            "END": 0
        }

        return max(
            actions,
            key=lambda action: (
                self.get_q_value(state, action),
                priority[action[0]]
            )
        )


    def learn(self, state, action, reward):

        key = (state, action)

        # 1. Special rule for END action

        if action[0] == "END":

            self.q_table[key] = reward

            return

        # 2. Remember current action

        self.episode_history.append(key)

        # 3. Update current and previous actions

        for previous_key in self.episode_history:

            old_q = self.q_table.get(
                previous_key,
                0.0
            )

            if reward > old_q:

                self.q_table[previous_key] = reward
