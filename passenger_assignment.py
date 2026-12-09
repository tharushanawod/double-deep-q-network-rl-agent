from collections import defaultdict


def route_segment(route, origin, destination):

    if origin == destination:
        return ()

    if origin not in route or destination not in route:
        return ()

    i = route.index(origin)
    j = route.index(destination)

    if i < j:
        return route[i:j + 1]

    return route[j:i + 1][::-1]

def segment_time(graph, segment):

    total_time = 0

    for u, v in zip(segment, segment[1:]):

        total_time += graph[u][v]["travel_time"]

    return total_time

def filter_paths(graph, paths, tolerance):

    if not paths:
        return []

    travel_times = []

    for path in paths:

        total_time = 0

        for route_id, segment in path:

            total_time += segment_time(graph, segment)

        travel_times.append(total_time)

    minimum_time = min(travel_times)

    maximum_time = minimum_time * (1 + tolerance)

    accepted_paths = []

    for path, travel_time in zip(paths, travel_times):

        if travel_time <= maximum_time + 1e-9:

            accepted_paths.append(path)

    return accepted_paths


def find_paths(graph, routes, origin, destination):

    # 1. Find direct paths

    direct_paths = []

    for route_id, route in routes.items():

        segment = route_segment(
            route, origin, destination
        )

        if segment:

            path = ((route_id, segment),)

            direct_paths.append(path)

    if direct_paths:

        return filter_paths(
            graph, direct_paths, 0.50
        )

    # 2. Find one-transfer paths

    transfer_paths = []

    for r1, route1 in routes.items():

        if origin not in route1:
            continue

        for r2, route2 in routes.items():

            if r1 == r2:
                continue

            if destination not in route2:
                continue

            common_stops = set(route1) & set(route2)

            for transfer_stop in sorted(common_stops):

                if transfer_stop in (origin, destination):
                    continue

                first_segment = route_segment(
                    route1,
                    origin,
                    transfer_stop
                )

                second_segment = route_segment(
                    route2,
                    transfer_stop,
                    destination
                )

                path = (
                    (r1, first_segment),
                    (r2, second_segment)
                )

                transfer_paths.append(path)

    return filter_paths(
        graph, transfer_paths, 0.10
    )



def split_demand(paths, passengers, frequencies):

    groups = defaultdict(list)

    # Group paths by their first leg

    for path in paths:

        first_leg = path[0]

        groups[first_leg].append(path)

    # Total frequency of first-leg options

    first_total = sum(
        frequencies[leg[0]]
        for leg in groups
    )

    shares = []

    for first_leg, options in groups.items():

        first_route_id = first_leg[0]

        first_share = (
            passengers
            * frequencies[first_route_id]
            / first_total
        )

        # Direct journey

        if len(options[0]) == 1:

            shares.append(
                (options[0], first_share)
            )

        # One-transfer journey

        else:

            second_total = sum(
                frequencies[path[1][0]]
                for path in options
            )

            for path in options:

                second_route_id = path[1][0]

                share = (
                    first_share
                    * frequencies[second_route_id]
                    / second_total
                )

                shares.append((path, share))

    return shares



def assign_passengers(
    graph,
    state,
    demand,
    frequencies=None,
    path_cache=None
):

    # 1. Identify operational routes

    routes = {
        i: route
        for i, route in enumerate(state, 1)
        if len(route) >= 2
    }

    # 2. Initialize frequencies if not provided

    if frequencies is None:

        frequencies = {
            i: 1.0
            for i in routes
        }

    if any(
        frequencies.get(i, 0) <= 0
        for i in routes
    ):
        raise ValueError(
            "All active routes need positive frequencies."
        )

    # 3. Initialize assignment results

    result = {
        "direct": 0,
        "transfer": 0,
        "unmet": 0,
        "assignments": []
    }

    # 4. Process every OD pair

    for (origin, destination), passengers in demand.items():

        if passengers <= 0 or origin == destination:
            continue

        if path_cache is None:

            paths = find_paths(
                graph,
                routes,
                origin,
                destination
            )

        else:

         key = (origin, destination)

        if key not in path_cache:

            path_cache[key] = find_paths(
                graph,
                routes,
                origin,
                destination
            )

        paths = path_cache[key]

        # 5. Handle unmet demand

        if not paths:

            result["unmet"] += passengers

            continue

        # 6. Classify served demand

        if len(paths[0]) == 1:

            result["direct"] += passengers

        else:

            result["transfer"] += passengers

        # 7. Distribute passengers

        shares = split_demand(
            paths,
            passengers,
            frequencies
        )

        # 8. Record individual journey allocations

        for path, share in shares:

            result["assignments"].append({
                "origin": origin,
                "destination": destination,
                "passengers": share,
                "legs": path
            })

    return result
