from reward import evaluate_network

from dynamic.dynamic_actions import (
    ACTION_SPACE,
    apply_dynamic_action,
    get_valid_action_ids
)

from dynamic.dynamic_reward import (
    calculate_dynamic_reward
)

FINISH_HOUR = 0
DEFAULT_EVALUATION_BUDGET = 50

class AdaptiveTransitEnvironment:

    def __init__(
        self,
        graph,
        hourly_demands,
        initial_routes,
        evaluation_budget=DEFAULT_EVALUATION_BUDGET
    ):

        if not hourly_demands:
            raise ValueError("No demand matrices.")

        if evaluation_budget < 1:
            raise ValueError("Invalid budget.")

        self.graph = graph
        self.hourly_demands = hourly_demands
        self.initial_routes = initial_routes
        self.evaluation_budget = evaluation_budget

        self.done = True

    def reset(self):

        self.hour = 0
        self.routes = self.initial_routes
        self.frequencies = {}
        self.done = False

        self.start_hour()

        return self.get_state()        

    def start_hour(self):

        self.candidate_routes = self.routes

        self.edits_used = 0
        self.evaluations_used = 0
        self.exact_evaluations = 0

        self.best_result = None
        self.best_reward = float("-inf")

        self.evaluation_cache = {}

        self.evaluate_candidate()    

    def evaluate_candidate(self):

        self.evaluations_used += 1

        key = self.candidate_routes

        if key not in self.evaluation_cache:

            self.evaluation_cache[key] = evaluate_network(
                self.graph,
                self.candidate_routes,
                self.hourly_demands[self.hour]
            )

            self.exact_evaluations += 1

        self.current_result = self.evaluation_cache[key]

        reward_info = calculate_dynamic_reward(
            self.routes,
            self.current_result
        )

        if self.current_result["feasible"]:

            if reward_info["reward"] > self.best_reward:

                self.best_result = self.current_result

                self.best_reward = reward_info["reward"]        


    def get_state(self):

        if self.done:
            return None

        return {
            "hour": self.hour,

            "demand": self.hourly_demands[
                self.hour
            ].copy(),

            "routes": self.candidate_routes,

            "committed_routes": self.routes,

            "frequencies": self.frequencies.copy(),

            "candidate_frequencies":
                self.current_result["frequencies"].copy(),

            "fleet": self.current_result["fleet"],

            "coverage":
                self.current_result["served_ratio"],

            "feasible":
                self.current_result["feasible"],

            "best_routes":
                self.best_result["state"]
                if self.best_result is not None
                else None,

            "best_reward":
                self.best_reward
                if self.best_result is not None
                else None,

            "edits_used": self.edits_used,

            "remaining_budget":
                self.evaluation_budget
                - self.evaluations_used
        }                

    def get_valid_action_ids(self):

        if self.done:
            return []

        if self.evaluations_used >= self.evaluation_budget:
            return [FINISH_HOUR]

        valid_ids = get_valid_action_ids(
            self.graph,
            self.candidate_routes
        )

        edit_ids = [
            action_id
            for action_id in valid_ids
            if action_id != FINISH_HOUR
        ]

        if not edit_ids:
            return [FINISH_HOUR]

        if self.best_result is not None:

            return [FINISH_HOUR] + edit_ids

        return edit_ids    

    def step(self, action_id):

        if self.done:
            raise RuntimeError("Episode finished.")

        if action_id not in self.get_valid_action_ids():
            raise ValueError("Invalid action.")

        if action_id == FINISH_HOUR:

            return self.finish_hour()

        self.candidate_routes = apply_dynamic_action(
            self.graph,
            self.candidate_routes,
            action_id
        )

        self.edits_used += 1

        self.evaluate_candidate()

        info = {
            "hour": self.hour,
            "action": ACTION_SPACE[action_id],
            "event": "EDIT",
            "fleet": self.current_result["fleet"],
            "feasible": self.current_result["feasible"],
            "edits_used": self.edits_used,
            "evaluations_used": self.evaluations_used,
            "committed": False
        }

        return self.get_state(), 0.0, False, info


    def finish_hour(self):

        info = {
            "hour": self.hour,
            "event": "FINISH_HOUR",
            "action": ("FINISH_HOUR", None, None),
            "edits_used": self.edits_used,
            "evaluations_used": self.evaluations_used,
            "exact_evaluations": self.exact_evaluations,
            "forced_finish":
                len(self.get_valid_action_ids()) == 1
        }

        # No feasible solution found

        if self.best_result is None:

            self.done = True

            info["committed"] = False
            info["evaluation"] = self.current_result

            return None, -1.0, True, info

        # Commit best feasible solution

        result = self.best_result

        reward_info = calculate_dynamic_reward(
            self.routes,
            result
        )

        reward = reward_info["reward"]

        self.routes = result["state"]

        self.frequencies = result["frequencies"].copy()

        info["evaluation"] = result
        info["reward_components"] = reward_info
        info["committed"] = True

        self.hour += 1

        self.done = (
            self.hour >= len(self.hourly_demands)
        )

        if not self.done:
            self.start_hour()

        return self.get_state(), reward, self.done, info    

if __name__ == "__main__":

    from config import (
        ROAD_NETWORK_PATH,
        HOURLY_DEMAND_DIR,
        INITIAL_NETWORK_PATH
    )

    from main import load_road_network

    from dynamic.demand_loader import load_hourly_demands
    from dynamic.initial_network import load_initial_network

    from dynamic.multi_edit_experiment import (
        reconstruct_failed_routes
    )

    graph = load_road_network(ROAD_NETWORK_PATH)

    demands = load_hourly_demands(HOURLY_DEMAND_DIR)

    initial_routes = load_initial_network(
        INITIAL_NETWORK_PATH
    )

    failed_routes = reconstruct_failed_routes(
        graph,
        initial_routes
    )

    env = AdaptiveTransitEnvironment(
        graph,
        demands[8:9],
        failed_routes
    )

    state = env.reset()

    print("Initial fleet:", state["fleet"])
    print("Initially feasible:", state["feasible"])

    assert FINISH_HOUR not in env.get_valid_action_ids()

    actions = [
        ("EXTEND_START", 1, 12),
        ("SHORTEN_START", 4, None),
        ("SHORTEN_END", 8, None)
    ]

    for action in actions:

        action_id = ACTION_SPACE.index(action)

        state, reward, done, info = env.step(action_id)

        print(
            f"Action: {action} | "
            f"Fleet: {state['fleet']} | "
            f"Feasible: {state['feasible']} | "
            f"Finish allowed: "
            f"{FINISH_HOUR in env.get_valid_action_ids()}"
        )

    assert FINISH_HOUR in env.get_valid_action_ids()

    state, reward, done, info = env.step(FINISH_HOUR)

    print("\nFinal fleet:", info["evaluation"]["fleet"])
    print("Edits:", info["edits_used"])
    print("Exact evaluations:", info["exact_evaluations"])
    print("Reward:", reward)
    print("Committed:", info["committed"])
    print("Done:", done)

    assert done
    assert info["committed"]
    assert info["evaluation"]["fleet"] <= 99

    print("All tests passed.")    