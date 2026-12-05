import json

from config import MAX_STOPS, MAX_ROUTES
from actions import has_duplicate_routes
from reward import evaluate_network


def load_initial_network(path):

    with open(path, "r") as file:
        data = json.load(file)

    routes = tuple(
        tuple(route)
        for route in data["routes"]
    )

    return routes


def validate_initial_network(graph, routes):

    if not routes or len(routes) > MAX_ROUTES:
        raise ValueError("Invalid number of routes.")

    for route in routes:

        if not 2 <= len(route) <= MAX_STOPS:
            raise ValueError("Invalid route length.")

        if len(route) != len(set(route)):
            raise ValueError("Repeated stops.")

        for u, v in zip(route, route[1:]):

            if not graph.has_edge(u, v):
                raise ValueError(
                    f"Invalid connection: {u} -> {v}"
                )

    if has_duplicate_routes(routes):
        raise ValueError("Duplicate routes.")


def initialize_service_plan(graph, routes, demand):

    validate_initial_network(graph, routes)

    result = evaluate_network(
        graph,
        routes,
        demand
    )

    if not result["feasible"]:
        raise ValueError(
            "Initial network is infeasible."
        )

    return result

if __name__ == "__main__":

    from config import (
        ROAD_NETWORK_PATH,
        HOURLY_DEMAND_DIR,
        INITIAL_NETWORK_PATH
    )

    from main import load_road_network
    from dynamic.demand_loader import load_hourly_demands

    graph = load_road_network(ROAD_NETWORK_PATH)

    demands = load_hourly_demands(HOURLY_DEMAND_DIR)

    routes = load_initial_network(INITIAL_NETWORK_PATH)

    result = initialize_service_plan(
        graph,
        routes,
        demands[0]
    )

    print("Hour:", 0)
    print("Routes:", len(routes))
    print("Demand:", sum(demands[0].values()))
    print("Served:", result["served"])
    print(
        "Coverage:",
        round(result["served_ratio"] * 100, 2)
    )
    print("Fleet:", result["fleet"])
    print("Frequencies:", result["frequencies"])
    print("Feasible:", result["feasible"])