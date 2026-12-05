from pathlib import Path

from main import load_demand_matrix


def load_hourly_demands(folder):

    hourly_demands = []

    for hour in range(24):

        path = Path(folder) / f"od_hour_{hour:02d}.csv"

        demand = load_demand_matrix(path)

        hourly_demands.append(demand)

    return hourly_demands
