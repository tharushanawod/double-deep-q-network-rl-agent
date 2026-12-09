from time import perf_counter

from config import (
    ROAD_NETWORK_PATH,
    HOURLY_DEMAND_DIR,
    INITIAL_NETWORK_PATH
)

from main import load_road_network
from reward import evaluate_network
from frequency_setting import evaluate_service

from dynamic.demand_loader import load_hourly_demands
from dynamic.initial_network import load_initial_network

from dynamic.dynamic_actions import (
    ACTION_SPACE,
    get_valid_action_ids,
    apply_dynamic_action
)

from dynamic.dynamic_reward import (
    calculate_dynamic_reward
)

FAILED_HOUR = 8
MAX_EDITS = 3
MAX_EVALUATIONS = 1000

def reconstruct_failed_routes(graph, initial_routes):

    actions = [
        ("SHORTEN_START", 5, None),
        ("SHORTEN_START", 5, None),
        ("SHORTEN_START", 7, None),
        ("EXTEND_END", 8, 8),
        ("SHORTEN_START", 5, None),
        ("SHORTEN_START", 5, None),
        ("KEEP", None, None),
        ("EXTEND_START", 3, 4)
    ]

    routes = initial_routes

    for action in actions:

        action_id = ACTION_SPACE.index(action)

        routes = apply_dynamic_action(
            graph,
            routes,
            action_id
        )

    return routes

def search_feasible_network(graph, routes, demand):

    visited = {routes}

    frontier = [(routes, [])]

    evaluations = 0

    start = perf_counter()

    for depth in range(MAX_EDITS + 1):

        print(f"\n=== Route edits: {depth} ===")
        print("Unique candidates:", len(frontier))

        next_frontier = []

        min_fleet = float("inf")

        non_converged = 0

        for candidate, action_history in frontier:

            if evaluations >= MAX_EVALUATIONS:

                print("Evaluation budget exhausted.")
                print("Evaluations:", evaluations)

                return None

            # 1. Check fleet feasibility

            service = evaluate_service(
                graph,
                candidate,
                demand
            )

            evaluations += 1

            if service["converged"]:

                min_fleet = min(
                    min_fleet,
                    service["total_fleet"]
                )

            else:

                non_converged += 1

            # 2. Check whether a feasible plan exists

            if service["feasible"]:

                result = evaluate_network(
                    graph,
                    candidate,
                    demand
                )

                reward_info = calculate_dynamic_reward(
                    routes,
                    result
                )

                return {
                    "routes": candidate,
                    "actions": action_history,
                    "edits": depth,
                    "fleet": result["fleet"],
                    "coverage": result["served_ratio"],
                    "reward": reward_info["reward"],
                    "transition_cost":
                        reward_info["transition_cost"],
                    "evaluations": evaluations + 1,
                    "execution_time":
                        perf_counter() - start
                }

            # 3. Stop expanding at maximum depth

            if depth == MAX_EDITS:
                continue

            # 4. Generate further route modifications

            valid_ids = get_valid_action_ids(
                graph,
                candidate
            )

            for action_id in valid_ids:

                # Skip KEEP

                if action_id == 0:
                    continue

                new_routes = apply_dynamic_action(
                    graph,
                    candidate,
                    action_id
                )

                # Avoid duplicate evaluations

                if new_routes in visited:
                    continue

                visited.add(new_routes)

                new_history = action_history + [
                    ACTION_SPACE[action_id]
                ]

                next_frontier.append(
                    (new_routes, new_history)
                )

        print("Feasible network found: False")

        print(
            "Minimum converged fleet:",
            min_fleet if min_fleet != float("inf")
            else "N/A"
        )

        print("Non-converged candidates:", non_converged)

        print("Total evaluations:", evaluations)

        frontier = next_frontier

    print("\nNo feasible network found within edit limit.")

    return None


if __name__ == "__main__":

    graph = load_road_network(ROAD_NETWORK_PATH)

    demands = load_hourly_demands(
        HOURLY_DEMAND_DIR
    )

    initial_routes = load_initial_network(
        INITIAL_NETWORK_PATH
    )

    routes = reconstruct_failed_routes(
        graph,
        initial_routes
    )

    demand = demands[FAILED_HOUR]

    print("Failed hour:", FAILED_HOUR)
    print("Total demand:", sum(demand.values()))

    print(
        "Initially valid actions:",
        len(get_valid_action_ids(graph, routes))
    )

    print("\nStarting network:")

    for i, route in enumerate(routes, 1):

        print(f"Route {i}: {route}")

    result = search_feasible_network(
        graph,
        routes,
        demand
    )

    if result is not None:

        print("\n=== FEASIBLE NETWORK FOUND ===")

        print("Required edits:", result["edits"])

        print("Actions:", result["actions"])

        print("Fleet:", result["fleet"])

        print(f"Coverage: {result['coverage']:.2%}")

        print(f"Reward: {result['reward']:.6f}")

        print(
            "Transition cost:",
            result["transition_cost"]
        )

        print("Evaluations:", result["evaluations"])

        print(
            f"Execution time: "
            f"{result['execution_time']:.3f}s"
        )

        print("\nUpdated routes:")

        for i, route in enumerate(result["routes"], 1):

            print(f"Route {i}: {route}")