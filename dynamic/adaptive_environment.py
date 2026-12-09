from math import isclose

from reward import evaluate_network

from dynamic.dynamic_actions import (
    ACTION_SPACE,
    apply_dynamic_action,
    get_valid_action_ids
)

from dynamic.dynamic_reward import (
    calculate_dynamic_reward
)

from dynamic.adaptive_reward import (
    calculate_candidate_score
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

        self.initial_score = calculate_candidate_score(
            self.routes,
            self.current_result
        )

        self.potential = 0.0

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
                - self.evaluations_used,

            "initial_score": self.initial_score,

            "potential": self.potential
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

        # Finish the current hour

        if action_id == FINISH_HOUR:

            return self.finish_hour()

        # Save previous potential

        old_potential = self.potential

        # Apply route modification

        self.candidate_routes = apply_dynamic_action(
            self.graph,
            self.candidate_routes,
            action_id
        )

        self.edits_used += 1

        # Evaluate modified network

        self.evaluate_candidate()

        # Calculate new candidate score

        current_score = calculate_candidate_score(
            self.routes,
            self.current_result
        )

        # Calculate new potential

        self.potential = (
            current_score - self.initial_score
        )

        # Calculate intermediate reward

        reward = self.potential - old_potential

        info = {
            "hour": self.hour,

            "action": ACTION_SPACE[action_id],

            "event": "EDIT",

            "fleet": self.current_result["fleet"],

            "feasible": self.current_result["feasible"],

            "edits_used": self.edits_used,

            "evaluations_used": self.evaluations_used,

            "exact_evaluations": self.exact_evaluations,

            "candidate_score": current_score,

            "intermediate_reward": reward,

            "committed": False
        }

        return self.get_state(), reward, False, info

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

        # Case 1: No feasible network found

        if self.best_result is None:

            self.done = True

            base_reward = -1.0

            reward = base_reward - self.potential

            info["base_reward"] = base_reward
            info["committed"] = False
            info["evaluation"] = self.current_result

            return None, reward, True, info

        # Case 2: Commit best feasible network

        result = self.best_result

        reward_info = calculate_dynamic_reward(
            self.routes,
            result
        )

        base_reward = reward_info["reward"]

        # Remove accumulated shaping reward
        # to avoid double-counting

        reward = base_reward - self.potential

        # Commit routes and frequencies

        self.routes = result["state"]

        self.frequencies = result["frequencies"].copy()

        info["evaluation"] = result
        info["reward_components"] = reward_info
        info["base_reward"] = base_reward
        info["committed"] = True

        # Advance to next hour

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

    from dynamic.demand_loader import (
        load_hourly_demands
    )

    from dynamic.initial_network import (
        load_initial_network
    )

    from dynamic.multi_edit_experiment import (
        reconstruct_failed_routes
    )

    # Load road network

    graph = load_road_network(
        ROAD_NETWORK_PATH
    )

    # Load hourly OD matrices

    demands = load_hourly_demands(
        HOURLY_DEMAND_DIR
    )

    # Load initial route network

    initial_routes = load_initial_network(
        INITIAL_NETWORK_PATH
    )

    # Reconstruct Hour 8 failed network

    failed_routes = reconstruct_failed_routes(
        graph,
        initial_routes
    )

    # Create environment using Hour 8 demand

    env = AdaptiveTransitEnvironment(
        graph,
        demands[8:9],
        failed_routes
    )

    state = env.reset()

    print("Initial fleet:", state["fleet"])

    print("Initially feasible:", state["feasible"])

    print("Initial score:", state["initial_score"])

    print("Initial potential:", state["potential"])

    print("Remaining budget:", state["remaining_budget"])

    assert FINISH_HOUR not in env.get_valid_action_ids()

    assert env.evaluations_used == 1

    # Known feasible action sequence

    actions = [
        ("EXTEND_START", 1, 12),
        ("SHORTEN_START", 4, None),
        ("SHORTEN_END", 8, None)
    ]

    total_reward = 0.0

    # Execute intermediate route modifications

    for action in actions:

        action_id = ACTION_SPACE.index(action)

        state, reward, done, info = env.step(action_id)

        total_reward += reward

        print("\n" + "-" * 50)

        print("Action:", action)

        print("Fleet:", state["fleet"])

        print("Feasible:", state["feasible"])

        print(
            "Finish allowed:",
            FINISH_HOUR in env.get_valid_action_ids()
        )

        print(
            f"Candidate score: "
            f"{info['candidate_score']:.6f}"
        )

        print(
            f"Potential: "
            f"{state['potential']:.6f}"
        )

        print(
            f"Intermediate reward: "
            f"{reward:.6f}"
        )

        print(
            f"Accumulated reward: "
            f"{total_reward:.6f}"
        )

        print(
            "Remaining budget:",
            state["remaining_budget"]
        )

        assert not done
        assert not info["committed"]

    # Finish hour

    assert FINISH_HOUR in env.get_valid_action_ids()

    state, reward, done, info = env.step(FINISH_HOUR)

    total_reward += reward

    # Display final results

    print("\n" + "=" * 50)

    print("FINAL RESULTS")

    print("=" * 50)

    print("Final fleet:", info["evaluation"]["fleet"])

    print(
        f"Coverage: "
        f"{info['evaluation']['served_ratio']:.2%}"
    )

    print("Edits:", info["edits_used"])

    print("Evaluations used:", info["evaluations_used"])

    print("Exact evaluations:", info["exact_evaluations"])

    print("Finish reward:", reward)

    print("Original hourly reward:", info["base_reward"])

    print("Total shaped reward:", total_reward)

    print("Committed:", info["committed"])

    print("Forced finish:", info["forced_finish"])

    print("Done:", done)

    # Environment tests

    assert done

    assert info["committed"]

    assert info["evaluation"]["feasible"]

    assert info["evaluation"]["fleet"] <= 99

    assert info["edits_used"] == 3

    assert info["evaluations_used"] == 4

    assert info["exact_evaluations"] == 4

    # Reward consistency test

    if not isclose(
        total_reward,
        info["base_reward"],
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise AssertionError(
            "Reward consistency test failed."
        )

    print("\nReward consistency test passed.")

    print("All tests passed.")