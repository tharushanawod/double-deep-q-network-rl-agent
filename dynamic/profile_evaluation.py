import cProfile
import pstats

from time import perf_counter
from statistics import median

from config import (
    ROAD_NETWORK_PATH,
    HOURLY_DEMAND_DIR,
    INITIAL_NETWORK_PATH
)

from main import load_road_network
from reward import evaluate_network

from dynamic.demand_loader import load_hourly_demands
from dynamic.initial_network import load_initial_network

def profile_network(graph, routes, demand, hour):

    print(f"\n=== Hour {hour:02d} ===")
    print("Total demand:", sum(demand.values()))

    # 1. Measure normal execution time

    times = []

    for _ in range(3):

        start = perf_counter()

        result = evaluate_network(
            graph,
            routes,
            demand
        )

        times.append(perf_counter() - start)

    print(f"Median execution time: {median(times):.6f}s")

    print("Fleet:", result["fleet"])
    print("Feasible:", result["feasible"])

    # 2. Profile network evaluation

    profiler = cProfile.Profile()

    profiler.runcall(
        evaluate_network,
        graph,
        routes,
        demand
    )

    stats = pstats.Stats(profiler)

    total_time = stats.total_tt

    # 3. Functions to investigate

    target_functions = {
        "evaluate_service",
        "assign_passengers",
        "find_paths",
        "filter_paths",
        "split_demand",
        "segment_time",
        "calculate_link_loads",
        "calculate_frequencies",
        "calculate_fleet",
        "calculate_travel_time"
    }

    print("\n--- Function Breakdown ---")

    for key, values in stats.stats.items():

        filename, line, function = key

        cc, nc, tt, ct, callers = values

        if function in target_functions:

            percentage = (
                ct / total_time
            ) * 100

            print(
                f"{function:25s} | "
                f"Calls: {nc:6d} | "
                f"Time: {ct:.6f}s | "
                f"Percentage: {percentage:.2f}%"
            )

    # 4. Display most expensive functions

    print("\n--- Top 15 Expensive Functions ---")

    stats.sort_stats("cumulative").print_stats(15)

if __name__ == "__main__":

    graph = load_road_network(
        ROAD_NETWORK_PATH
    )

    demands = load_hourly_demands(
        HOURLY_DEMAND_DIR
    )

    routes = load_initial_network(
        INITIAL_NETWORK_PATH
    )

    test_hours = [0, 7, 8, 17]

    for hour in test_hours:

        profile_network(
            graph,
            routes,
            demands[hour],
            hour
        )    