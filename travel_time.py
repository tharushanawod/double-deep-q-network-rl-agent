
from collections import defaultdict

from passenger_assignment import segment_time


def calculate_waiting_time(route_ids, frequencies):

    total_frequency = sum(
        frequencies[r]
        for r in set(route_ids)
    )

    return 30 / total_frequency


def calculate_travel_time(
    graph,
    assignment,
    frequencies,
    transfer_penalty=5
):

    groups = defaultdict(list)

    # 1. Group assignments by OD pair

    for item in assignment["assignments"]:

        od_pair = (
            item["origin"],
            item["destination"]
        )

        groups[od_pair].append(item)

    # 2. Initialize totals

    total_waiting = 0.0
    total_in_vehicle = 0.0
    total_transfer = 0.0
    served = 0.0

    # 3. Evaluate each OD pair

    for journeys in groups.values():

        first_routes = {
            item["legs"][0][0]
            for item in journeys
        }

        origin_waiting = calculate_waiting_time(
            first_routes,
            frequencies
        )

        # Identify compatible second-leg routes

        second_routes = defaultdict(set)

        for item in journeys:

            legs = item["legs"]

            if len(legs) == 2:

                first_leg = legs[0]

                second_route_id = legs[1][0]

                second_routes[first_leg].add(
                    second_route_id
                )

        # 4. Evaluate each passenger allocation

        for item in journeys:

            passengers = item["passengers"]
            legs = item["legs"]

            waiting = origin_waiting

            # Waiting at transfer stop

            if len(legs) == 2:

                waiting += calculate_waiting_time(
                    second_routes[legs[0]],
                    frequencies
                )

            # In-vehicle travel time

            in_vehicle = sum(
                segment_time(graph, segment)
                for route_id, segment in legs
            )

            # Transfer penalty

            transfer = (
                transfer_penalty * (len(legs) - 1)
            )

            # Multiply by passenger count

            total_waiting += passengers * waiting

            total_in_vehicle += passengers * in_vehicle

            total_transfer += passengers * transfer

            served += passengers

    # 5. Calculate total travel time

    total = (
        total_waiting
        + total_in_vehicle
        + total_transfer
    )

    return {
        "waiting": total_waiting,
        "in_vehicle": total_in_vehicle,
        "transfer": total_transfer,
        "total": total,
        "served": served,
        "average": total / served if served else None
    }
