
from unittest import result

from actions import (
    get_available_actions,
    apply_action
)

from reward import evaluate_network
from actions import has_duplicate_routes


class TransitEnvironment:

    def __init__(
        self,
        graph,
        demand,
        max_stops=8,
        max_routes=15
    ):

        if max_stops < 2 or max_routes < 1:
            raise ValueError("Invalid route limits.")

        self.graph = graph
        self.demand = demand

        self.max_stops = max_stops
        self.max_routes = max_routes

        self.state = ()
        self.done = False

    def reset(self):

        self.state = ()
        self.done = False

        return self.state

    def get_available_actions(self):

        if self.done:
            return []

        return get_available_actions(
            self.graph,
            self.state,
            self.max_stops,
            self.max_routes
        )

    def step(self, action):

        # 1. Check episode status

        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        # 2. Execute action

        new_state, done = apply_action(
            self.graph,
            self.state,
            action,
            self.max_stops,
            self.max_routes
        )

        # 3. Evaluate the new network

        result = evaluate_network(
            self.graph,
            new_state,
            self.demand
        )

        result["has_duplicate_routes"] = has_duplicate_routes(new_state)

        if result["has_duplicate_routes"]:

            result["reward"] = 0.0

        # 4. Update environment

        self.state = new_state
        self.done = done

        # 5. Get reward

        reward = result["reward"]

        # 6. Return feedback

        return (
            self.state,
            reward,
            self.done,
            result
        )
