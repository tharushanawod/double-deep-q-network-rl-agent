T_REF = 30.0
MAX_FLEET = 99

W_QUALITY = 1.0
W_OPERATION = 0.15
W_TRANSITION = 0.05

INFEASIBLE_REWARD = -1.0

def route_edges(route):

    return {
        tuple(sorted((u, v)))
        for u, v in zip(route, route[1:])
    }


def calculate_transition_cost(
    previous_routes,
    current_routes
):

    if len(previous_routes) != len(current_routes):
        raise ValueError(
            "Route count must remain fixed."
        )

    total_changes = 0

    for old, new in zip(
        previous_routes,
        current_routes
    ):

        old_edges = route_edges(old)
        new_edges = route_edges(new)

        changes = old_edges ^ new_edges

        total_changes += len(changes)

    return total_changes

def calculate_dynamic_reward(
    previous_routes,
    result
):

    # 1. Service quality

    coverage = result["served_ratio"]
    avg_time = result["travel_time"]["average"]

    if avg_time is None:
        quality = 0.0
    else:
        quality = (
            coverage ** 2
            * T_REF / (T_REF + avg_time)
        )

    # 2. Operational cost

    operation = result["fleet"] / MAX_FLEET

    # 3. Transition cost

    transition = calculate_transition_cost(
        previous_routes,
        result["state"]
    )

    # 4. Final reward

    if not result["feasible"]:

        reward = INFEASIBLE_REWARD

    else:

        reward = (
            W_QUALITY * quality
            - W_OPERATION * operation
            - W_TRANSITION * transition
        )

    # 5. Return all reward components

    return {
        "service_quality": quality,
        "operational_cost": operation,
        "transition_cost": transition,
        "reward": reward
    }
