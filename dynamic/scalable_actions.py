import networkx as nx

from actions import has_duplicate_routes

FINISH_HOUR = ("FINISH_HOUR", None, None)

def generate_extensions(
    graph,
    route,
    endpoint,
    max_stops
):

    remaining_space = max_stops - len(route)

    if remaining_space <= 0:
        return []

    blocked_nodes = set(route) - {endpoint}

    allowed_nodes = (
        set(graph.nodes) - blocked_nodes
    )

    subgraph = graph.subgraph(allowed_nodes)

    shortest_paths = nx.single_source_dijkstra_path(
        subgraph,
        endpoint,
        weight="travel_time"
    )

    extensions = set()

    # Preserve single-stop extensions

    for neighbor in subgraph.neighbors(endpoint):

        extensions.add((neighbor,))

    # Generate multi-stop extensions

    for path in shortest_paths.values():

        segment = tuple(path[1:])

        if 1 <= len(segment) <= remaining_space:

            extensions.add(segment)

    return sorted(extensions)

def generate_edit_candidates(
    graph,
    routes,
    max_stops,
    min_stops=2
):

    candidates = {}

    routes = tuple(
        tuple(route) for route in routes
    )

    def add_candidate(
        operation,
        route_index,
        payload,
        new_route
    ):

        if not min_stops <= len(new_route) <= max_stops:
            return

        if len(new_route) != len(set(new_route)):
            return

        candidate = (
            routes[:route_index]
            + (new_route,)
            + routes[route_index + 1:]
        )

        if has_duplicate_routes(candidate):
            return

        action = (
            operation,
            route_index + 1,
            payload
        )

        candidates[action] = candidate

    for index, route in enumerate(routes):

        # EXTEND_START

        start_extensions = generate_extensions(
            graph,
            route,
            route[0],
            max_stops
        )

        for segment in start_extensions:

            new_route = segment[::-1] + route

            add_candidate(
                "EXTEND_START",
                index,
                segment,
                new_route
            )

        # EXTEND_END

        end_extensions = generate_extensions(
            graph,
            route,
            route[-1],
            max_stops
        )

        for segment in end_extensions:

            new_route = route + segment

            add_candidate(
                "EXTEND_END",
                index,
                segment,
                new_route
            )

        # SHORTEN_START and SHORTEN_END

        max_removals = len(route) - min_stops

        for count in range(1, max_removals + 1):

            add_candidate(
                "SHORTEN_START",
                index,
                count,
                route[count:]
            )

            add_candidate(
                "SHORTEN_END",
                index,
                count,
                route[:-count]
            )

    return candidates

if __name__ == "__main__":

    from time import perf_counter

    from config import (
        ROAD_NETWORK_PATH,
        HOURLY_DEMAND_DIR,
        INITIAL_NETWORK_PATH,
        MAX_STOPS
    )

    from main import load_road_network
    from reward import evaluate_network

    from dynamic.demand_loader import (
        load_hourly_demands
    )

    from dynamic.initial_network import (
        load_initial_network
    )

    from dynamic.multi_edit_experiment import (
        reconstruct_failed_routes
    )

    from dynamic.dynamic_actions import (
        get_valid_action_ids,
        apply_dynamic_action
    )

    graph = load_road_network(ROAD_NETWORK_PATH)

    demands = load_hourly_demands(HOURLY_DEMAND_DIR)

    initial_routes = load_initial_network(
        INITIAL_NETWORK_PATH
    )

    routes = reconstruct_failed_routes(
        graph,
        initial_routes
    )

    start = perf_counter()

    candidates = generate_edit_candidates(
        graph,
        routes,
        max_stops=MAX_STOPS
    )

    elapsed = perf_counter() - start

    old_valid_ids = get_valid_action_ids(
        graph,
        routes
    )

    print("Number of stops:", graph.number_of_nodes())

    print("Number of routes:", len(routes))

    print(
        "Old valid edit actions:",
        len(old_valid_ids) - 1
    )

    print("New valid edit actions:", len(candidates))

    print(f"Generation time: {elapsed:.6f}s")

    # Verify old single-stop actions are preserved

    new_networks = set(candidates.values())

    for action_id in old_valid_ids:

        if action_id == 0:
            continue

        old_candidate = apply_dynamic_action(
            graph,
            routes,
            action_id
        )

        assert old_candidate in new_networks

    print("Old action compatibility test passed.")

    print("\nMulti-stop actions:")

    for action in candidates:

        operation, route_id, payload = action

        if operation.startswith("EXTEND"):

            if len(payload) > 1:
                print(action)

        elif operation.startswith("SHORTEN"):

            if payload > 1:
                print(action)

    # Test the known feasible sequence

    actions = [
        ("EXTEND_START", 1, (12,)),
        ("SHORTEN_START", 4, 1),
        ("SHORTEN_END", 8, 1)
    ]

    for action in actions:

        candidates = generate_edit_candidates(
            graph,
            routes,
            max_stops=MAX_STOPS
        )

        routes = candidates[action]

    result = evaluate_network(
        graph,
        routes,
        demands[8]
    )

    print("\nFinal fleet:", result["fleet"])

    print(f"Coverage: {result['served_ratio']:.2%}")

    print("Feasible:", result["feasible"])

    assert result["feasible"]

    assert result["fleet"] == 99

    print("All tests passed.")