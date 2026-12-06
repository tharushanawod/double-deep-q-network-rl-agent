import random

from reward import evaluate_network

from dynamic.dynamic_actions import (
    apply_dynamic_action
)

from dynamic.dynamic_reward import (
    calculate_dynamic_reward
)


class RandomAgent:

    def __init__(self, seed=42):

        self.rng = random.Random(seed)
        self.evaluation_count = 0

    def select_action(self, state, valid_ids):

        return self.rng.choice(valid_ids)


class GreedyAgent:

    def __init__(self, graph):

        self.graph = graph
        self.evaluation_count = 0

    def select_action(self, state, valid_ids):

        best_action = None
        best_reward = float("-inf")

        for action_id in valid_ids:

            # 1. Generate candidate network

            candidate = apply_dynamic_action(
                self.graph,
                state["routes"],
                action_id
            )

            # 2. Evaluate candidate network

            result = evaluate_network(
                self.graph,
                candidate,
                state["demand"]
            )

            self.evaluation_count += 1

            # 3. Calculate reward

            reward_info = calculate_dynamic_reward(
                state["routes"],
                result
            )

            reward = reward_info["reward"]

            # 4. Track best action

            if reward > best_reward:

                best_reward = reward
                best_action = action_id

        return best_action