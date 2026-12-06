from config import (
    ROAD_NETWORK_PATH,
    HOURLY_DEMAND_DIR,
    INITIAL_NETWORK_PATH
)

from main import load_road_network

from dynamic.demand_loader import load_hourly_demands
from dynamic.initial_network import load_initial_network
from dynamic.dynamic_environment import DynamicTransitEnvironment
from dynamic.baseline_agents import GreedyAgent
from dynamic.test_environment import run_episode

import dynamic.dynamic_reward as reward_config


graph = load_road_network(ROAD_NETWORK_PATH)

demands = load_hourly_demands(HOURLY_DEMAND_DIR)

routes = load_initial_network(INITIAL_NETWORK_PATH)

transition_weights = [0.00, 0.01, 0.05]

original_weight = reward_config.W_TRANSITION

try:

    for weight in transition_weights:

        reward_config.W_TRANSITION = weight

        print("\n" + "=" * 60)
        print("Transition Weight:", weight)
        print("=" * 60)

        env = DynamicTransitEnvironment(
            graph,
            demands,
            routes
        )

        agent = GreedyAgent(graph)

        run_episode(env, agent)

finally:

    reward_config.W_TRANSITION = original_weight