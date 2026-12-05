import csv

import networkx as nx

from config import DEMAND_PATH, ROAD_NETWORK_PATH
from replication import print_replication_summary, run_parallel_replications


def load_road_network(file_path):

    graph = nx.Graph()

    with open(file_path, "r") as file:

        reader = csv.DictReader(file)

        for row in reader:

            from_stop = int(row["from_stop"])
            to_stop = int(row["to_stop"])
            travel_time = float(row["travel_time"])

            graph.add_edge(
                from_stop,
                to_stop,
                travel_time=travel_time
            )

    return graph


def load_demand_matrix(file_path):

    demand = {}

    with open(file_path, "r") as file:

        reader = csv.DictReader(file)

        for row in reader:

            origin = int(row["stop"])

            for destination in range(1, 16):

                passengers = int(row[str(destination)])

                demand[(origin, destination)] = passengers

    return demand


def main():
    graph = load_road_network(ROAD_NETWORK_PATH)
    demand = load_demand_matrix(DEMAND_PATH)
    results, total_elapsed_time = run_parallel_replications(graph, demand)
    print_replication_summary(results, total_elapsed_time)


if __name__ == "__main__":
    main()
