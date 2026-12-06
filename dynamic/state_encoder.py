import math
import numpy as np

from config import MAX_ROUTES, MAX_STOPS

NUM_STOPS = 15

OD_SCALE = 2000.0
FREQ_SCALE = 50.0

STATE_SIZE = (
    NUM_STOPS * NUM_STOPS
    + MAX_ROUTES * MAX_STOPS * NUM_STOPS
    + MAX_ROUTES
    + 2
)

def encode_demand(demand):

    demand_values = np.array(
        [
            demand[(i, j)]
            for i in range(1, NUM_STOPS + 1)
            for j in range(1, NUM_STOPS + 1)
        ],
        dtype=np.float32
    )

    return demand_values / OD_SCALE

def encode_routes(routes):

    route_values = np.zeros(
        (MAX_ROUTES, MAX_STOPS, NUM_STOPS),
        dtype=np.float32
    )

    for route_index, route in enumerate(routes):

        for position, stop in enumerate(route):

            route_values[
                route_index,
                position,
                stop - 1
            ] = 1.0

    return route_values.flatten()

def encode_frequencies(frequencies):

    frequency_values = np.array(
        [
            frequencies.get(i, 0.0)
            for i in range(1, MAX_ROUTES + 1)
        ],
        dtype=np.float32
    )

    return frequency_values / FREQ_SCALE

def encode_hour(hour):

    angle = 2 * math.pi * hour / 24

    return np.array(
        [
            math.sin(angle),
            math.cos(angle)
        ],
        dtype=np.float32
    )

def encode_state(state):

    demand_values = encode_demand(
        state["demand"]
    )

    route_values = encode_routes(
        state["routes"]
    )

    frequency_values = encode_frequencies(
        state["frequencies"]
    )

    hour_values = encode_hour(
        state["hour"]
    )

    encoded_state = np.concatenate([
        demand_values,
        route_values,
        frequency_values,
        hour_values
    ]).astype(np.float32)

    return encoded_state


if __name__ == "__main__":

    from config import (
        ROAD_NETWORK_PATH,
        HOURLY_DEMAND_DIR,
        INITIAL_NETWORK_PATH
    )

    from main import load_road_network

    from dynamic.demand_loader import (
        load_hourly_demands
    )

    from dynamic.initial_network import (
        load_initial_network
    )

    from dynamic.dynamic_environment import (
        DynamicTransitEnvironment
    )

    graph = load_road_network(
        ROAD_NETWORK_PATH
    )

    demands = load_hourly_demands(
        HOURLY_DEMAND_DIR
    )

    routes = load_initial_network(
        INITIAL_NETWORK_PATH
    )

    env = DynamicTransitEnvironment(
        graph,
        demands,
        routes
    )

    state = env.reset()

    encoded = encode_state(state)

    # Validate encoded state

    assert encoded.shape == (STATE_SIZE,)
    assert encoded.dtype == np.float32
    assert np.isfinite(encoded).all()

    print("State size:", encoded.size)
    print("Shape:", encoded.shape)
    print("Data type:", encoded.dtype)

    print("\nFirst 5 OD values:")
    print(encoded[:5])

    print("\nFirst stop encoding:")
    print(encoded[225:240])

    print("\nFrequencies:")
    print(encoded[1185:1193])

    print("\nHour encoding:")
    print(encoded[1193:])