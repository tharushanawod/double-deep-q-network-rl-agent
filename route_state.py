
def initial_state():
    return ()


def start_route(state, stop):

    if state and len(state[-1]) < 2:
        raise ValueError(
            "Complete the current route first."
        )

    new_route = (stop,)

    return state + (new_route,)


def add_stop(state, stop):

    if not state:
        raise ValueError("Start a route first.")

    current_route = state[-1]

    updated_route = current_route + (stop,)

    return state[:-1] + (updated_route,)


def get_current_route(state):

    if not state:
        return ()

    return state[-1]


def get_current_stop(state):

    if not state:
        return None

    return state[-1][-1]


def get_route_count(state):
    return len(state)


def get_completed_routes(state):

    return tuple(
        route for route in state
        if len(route) >= 2
    )


def get_covered_stops(state):

    covered_stops = set()

    for route in state:
        for stop in route:
            covered_stops.add(stop)

    return covered_stops
