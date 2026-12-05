from route_state import start_route, add_stop


def get_available_actions(
    graph,
    state,
    max_stops=8,
    max_routes=15
):

    # 1. Empty network

    if not state:

        return [
            ("NEW_ROUTE", stop)
            for stop in sorted(graph.nodes)
            if can_finish_unique(
                graph,
                (stop,),
                set(),
                max_stops
            )
        ]

    actions = []

    current_route = state[-1]

    # 2. Previously completed routes

    existing_routes = {
        route_key(route)
        for route in state[:-1]
    }

    # 3. ADD actions

    if len(current_route) < max_stops:

        last_stop = current_route[-1]

        for stop in sorted(graph.neighbors(last_stop)):

            if stop in current_route:
                continue

            candidate_route = current_route + (stop,)

            if can_finish_unique(
                graph,
                candidate_route,
                existing_routes,
                max_stops
            ):

                actions.append(("ADD", stop))

    # 4. Check whether current route can be completed

    can_complete = (
        len(current_route) >= 2
        and route_key(current_route) not in existing_routes
    )

    if can_complete:

        # 5. NEW_ROUTE actions

        if len(state) < max_routes:

            completed_routes = (
                existing_routes
                | {route_key(current_route)}
            )

            for stop in sorted(graph.nodes):

                if can_finish_unique(
                    graph,
                    (stop,),
                    completed_routes,
                    max_stops
                ):

                    actions.append(("NEW_ROUTE", stop))

        # 6. END action

        actions.append(("END", None))

    return actions




def apply_action(
    graph,
    state,
    action,
    max_stops=8,
    max_routes=15
):

    available_actions = get_available_actions(
        graph,
        state,
        max_stops,
        max_routes
    )

    if action not in available_actions:

        raise ValueError(
            f"Invalid action: {action}"
        )

    action_type, stop = action

    if action_type == "ADD":

        new_state = add_stop(state, stop)

        return new_state, False

    elif action_type == "NEW_ROUTE":

        new_state = start_route(state, stop)

        return new_state, False

    elif action_type == "END":

        return state, True

def route_key(route):

    route = tuple(route)

    return min(route, route[::-1])


def has_duplicate_routes(state):

    keys = [
        route_key(route)
        for route in state
        if len(route) >= 2
    ]

    return len(keys) != len(set(keys))

def can_finish_unique(
    graph,
    route,
    existing_routes,
    max_stops
):

    # 1. Already a valid unique route

    if (
        len(route) >= 2
        and route_key(route) not in existing_routes
    ):
        return True

    # 2. Cannot extend further

    if len(route) >= max_stops:
        return False

    # 3. Check possible extensions

    last_stop = route[-1]

    for stop in graph.neighbors(last_stop):

        if stop in route:
            continue

        extended_route = route + (stop,)

        if can_finish_unique(
            graph,
            extended_route,
            existing_routes,
            max_stops
        ):
            return True

    return False