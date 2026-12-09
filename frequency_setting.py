import math

from passenger_assignment import (
    assign_passengers,
    segment_time
)


def calculate_link_loads(state, assignment):

    loads = {}

    # Initialize directional links

    for route_id, route in enumerate(state, 1):

        if len(route) < 2:
            continue

        loads[route_id] = {}

        for u, v in zip(route, route[1:]):

            loads[route_id][(u, v)] = 0.0
            loads[route_id][(v, u)] = 0.0

    # Accumulate passenger loads

    for item in assignment["assignments"]:

        passengers = item["passengers"]

        for route_id, segment in item["legs"]:

            for u, v in zip(segment, segment[1:]):

                loads[route_id][(u, v)] += passengers

    return loads



def calculate_frequencies(
    loads,
    seats=40,
    load_factor=1.25,
    min_frequency=1.0
):

    frequencies = {}

    capacity = seats * load_factor

    for route_id, route_loads in loads.items():

        maximum_load = max(
            route_loads.values(),
            default=0.0
        )

        required_frequency = maximum_load / capacity

        frequency = max(
            min_frequency,
            required_frequency
        )

        frequencies[route_id] = frequency

    return frequencies


def calculate_fleet(graph, state, frequencies):

    fleet = {}

    for route_id, route in enumerate(state, 1):

        if len(route) < 2:
            continue

        one_way_time = segment_time(
            graph,
            route
        )

        round_trip_time = 2 * one_way_time

        frequency = frequencies[route_id]

        required_vehicles = (
            frequency * round_trip_time / 60
        )

        fleet[route_id] = math.ceil(
            required_vehicles - 1e-9
        )

    return fleet



def evaluate_service(
    graph,
    state,
    demand,
    max_fleet=99,
    max_iterations=500,
    tolerance=1e-6,
    damping=0.5
):

    # 1. Initialize route frequencies

    frequencies = {
        i: 1.0
        for i, route in enumerate(state, 1)
        if len(route) >= 2
    }

    # 2. Repeat assignment and frequency calculation
    path_cache = {}
    for iteration in range(1, max_iterations + 1):

        assignment = assign_passengers(
            graph,
            state,
            demand,
            frequencies,
            path_cache=path_cache
        )

        loads = calculate_link_loads(
            state,
            assignment
        )

        target = calculate_frequencies(loads)

        # 3. Measure the frequency difference

        error = max(
            (
                abs(target[i] - frequencies[i])
                for i in frequencies
            ),
            default=0.0
        )

        # 4. Check convergence

        if error <= tolerance:
            break

        # 5. Gradually update frequencies

        if iteration < max_iterations:

            frequencies = {
                i: (
                    (1 - damping) * frequencies[i]
                    + damping * target[i]
                )
                for i in frequencies
            }

    converged = error <= tolerance

    # 6. Calculate required vehicles

    fleet = calculate_fleet(
        graph,
        state,
        frequencies
    )

    total_fleet = sum(fleet.values())

    # 7. Check fleet feasibility

    feasible = (
        converged
        and total_fleet <= max_fleet
    )

    # 8. Return evaluation results

    return {
        "assignment": assignment,
        "loads": loads,
        "frequencies": frequencies,
        "required_frequencies": target,
        "fleet": fleet,
        "total_fleet": total_fleet,
        "converged": converged,
        "iterations": iteration,
        "error": error,
        "feasible": feasible
    }
