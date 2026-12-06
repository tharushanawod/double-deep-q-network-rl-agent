from reward import evaluate_network

from dynamic.initial_network import (
    initialize_service_plan
)

from dynamic.dynamic_actions import (
    ACTION_SPACE,
    apply_dynamic_action,
    get_valid_action_ids
)

from dynamic.dynamic_reward import (
    calculate_dynamic_reward
)


class DynamicTransitEnvironment:

    def __init__(
        self,
        graph,
        hourly_demands,
        initial_routes
    ):

        if len(hourly_demands) < 1:
            raise ValueError(
                "At least one OD matrix is required."
                    )

        self.graph = graph
        self.hourly_demands = hourly_demands
        self.initial_routes = initial_routes

        self.hour = 0
        self.routes = initial_routes
        self.frequencies = {}
        self.done = True

    def get_state(self):

        if self.done:
            return None

        return {
            "hour": self.hour,
            "demand": self.hourly_demands[
                self.hour
            ].copy(),
            "routes": self.routes,
            "frequencies": self.frequencies.copy()
        }

    def reset(self):

        self.routes = self.initial_routes
        self.frequencies = {}

        self.hour = 0
        self.done = False

        return self.get_state()       

    def get_valid_action_ids(self):

        if self.done:
            return []

        return get_valid_action_ids(
            self.graph,
            self.routes
        )

    def step(self, action_id):

        # 1. Check episode status

        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        # 2. Modify existing routes

        candidate = apply_dynamic_action(
            self.graph,
            self.routes,
            action_id
        )

        # 3. Evaluate the modified network

        result = evaluate_network(
            self.graph,
            candidate,
            self.hourly_demands[self.hour]
        )

        # 4. Calculate dynamic reward

        reward_info = calculate_dynamic_reward(
            self.routes,
            result
        )

        # 5. Prepare additional information

        info = {
            "hour": self.hour,
            "action": ACTION_SPACE[action_id],
            "evaluation": result,
            "reward_components": reward_info,
            "committed": result["feasible"]
        }

        # 6. Handle infeasible networks

        if not result["feasible"]:

            self.done = True

            return (
                None,
                reward_info["reward"],
                self.done,
                info
            )

        # 7. Commit the new service plan

        self.routes = candidate

        self.frequencies = (
            result["frequencies"].copy()
        )

        # 8. Advance to the next hour

        self.hour += 1

        self.done = (
            self.hour >= len(self.hourly_demands)
        )

        # 9. Return feedback

        return (
            self.get_state(),
            reward_info["reward"],
            self.done,
            info
        )        

    