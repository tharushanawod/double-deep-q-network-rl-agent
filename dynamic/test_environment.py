from time import perf_counter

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

from dynamic.baseline_agents import (
    RandomAgent,
    GreedyAgent
)


def run_episode(env, agent):

    start = perf_counter()

    state = env.reset()

    agent.evaluation_count = 0

    done = False
    steps = 0
    completed_hours = 0
    total_reward = 0.0

    while not done:

        # 1. Get valid actions

        valid_ids = env.get_valid_action_ids()

        # 2. Agent selects action

        action_id = agent.select_action(
            state,
            valid_ids
        )

        # 3. Environment executes action

        state, reward, done, info = env.step(
            action_id
        )

        # 4. Update statistics

        steps += 1
        total_reward += reward

        if info["committed"]:
            completed_hours += 1

        result = info["evaluation"]

        # 5. Display hourly results

        print(
            f"Hour: {info['hour']:02d} | "
            f"Action: {info['action']} | "
            f"Fleet: {result['fleet']} | "
            f"Coverage: {result['served_ratio']:.2%} | "
            f"Reward: {reward:.6f} | "
            f"Committed: {info['committed']}"
        )

    elapsed = perf_counter() - start

    print("\n--- Episode Summary ---")

    print("Steps:", steps)

    print(
        "Completed hours:",
        completed_hours,
        "/",
        len(env.hourly_demands)
    )

    print(f"Total reward: {total_reward:.6f}")

    print(
        "Evaluations:",
        steps + agent.evaluation_count
    )

    print(f"Execution time: {elapsed:.3f}s")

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

    HOURS = 24

    print("\n=== Random Agent ===")

    env = DynamicTransitEnvironment(
        graph,
        demands[:HOURS],
        routes
    )

    random_agent = RandomAgent(seed=42)

    run_episode(env, random_agent)

    print("\n=== Greedy Agent ===")

    env = DynamicTransitEnvironment(
        graph,
        demands[:HOURS],
        routes
    )

    greedy_agent = GreedyAgent(graph)

    run_episode(env, greedy_agent)