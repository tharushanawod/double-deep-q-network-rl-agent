from dynamic.dynamic_reward import (
    calculate_dynamic_reward,
    MAX_FLEET,
    W_QUALITY,
    W_OPERATION,
    W_TRANSITION
)

W_VIOLATION = 1.0


def calculate_fleet_violation(fleet):

    return max(
        0,
        fleet - MAX_FLEET
    ) / MAX_FLEET


def calculate_candidate_score(
    committed_routes,
    result
):

    components = calculate_dynamic_reward(
        committed_routes,
        result
    )

    violation = calculate_fleet_violation(
        result["fleet"]
    )

    score = (
        W_QUALITY * components["service_quality"]
        - W_OPERATION * components["operational_cost"]
        - W_TRANSITION * components["transition_cost"]
        - W_VIOLATION * violation
    )

    return score