from config import MAX_ROUTES, MAX_STOPS
from actions import has_duplicate_routes

NUM_STOPS = 15


def build_action_space():

    actions = [("KEEP", None, None)]

    for route_id in range(1, MAX_ROUTES + 1):

        for stop in range(1, NUM_STOPS + 1):

            actions.append(
                ("EXTEND_START", route_id, stop)
            )

            actions.append(
                ("EXTEND_END", route_id, stop)
            )

        actions.append(
            ("SHORTEN_START", route_id, None)
        )

        actions.append(
            ("SHORTEN_END", route_id, None)
        )

    return tuple(actions)


ACTION_SPACE = build_action_space()

def get_candidate_routes(graph, routes, action):

    operation, route_id, stop = action

    if operation == "KEEP":
        return routes

    index = route_id - 1

    if not 0 <= index < len(routes):
        return None

    route = routes[index]

    # Extend route

    if operation in ("EXTEND_START", "EXTEND_END"):

        if len(route) >= MAX_STOPS or stop in route:
            return None

        endpoint = (
            route[0]
            if operation == "EXTEND_START"
            else route[-1]
        )

        if not graph.has_edge(endpoint, stop):
            return None

        if operation == "EXTEND_START":
            new_route = (stop,) + route
        else:
            new_route = route + (stop,)

    # Shorten route

    elif operation in ("SHORTEN_START", "SHORTEN_END"):

        if len(route) <= 2:
            return None

        if operation == "SHORTEN_START":
            new_route = route[1:]
        else:
            new_route = route[:-1]

    else:
        return None

    # Replace the modified route

    candidate = (
        routes[:index]
        + (new_route,)
        + routes[index + 1:]
    )

    if has_duplicate_routes(candidate):
        return None

    return candidate

def get_valid_action_ids(graph, routes):

    return [
        i
        for i, action in enumerate(ACTION_SPACE)
        if get_candidate_routes(
            graph, routes, action
        ) is not None
    ]

def apply_dynamic_action(graph, routes, action_id):

    if not 0 <= action_id < len(ACTION_SPACE):
        raise ValueError("Invalid action ID.")

    candidate = get_candidate_routes(
        graph,
        routes,
        ACTION_SPACE[action_id]
    )

    if candidate is None:
        raise ValueError("Invalid route modification.")

    return candidate
