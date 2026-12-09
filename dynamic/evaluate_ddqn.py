import csv
import torch

from pathlib import Path
from time import perf_counter

from config import (
    ROAD_NETWORK_PATH,
    HOURLY_DEMAND_DIR,
    INITIAL_NETWORK_PATH
)

from main import load_road_network
from reward import evaluate_network

from dynamic.demand_loader import load_hourly_demands
from dynamic.initial_network import load_initial_network
from dynamic.dynamic_environment import DynamicTransitEnvironment
from dynamic.state_encoder import encode_state
from dynamic.ddqn_agent import DoubleDQNAgent

from dynamic.baseline_agents import (
    RandomAgent,
    GreedyAgent
)

from dynamic.dynamic_actions import (
    ACTION_SPACE,
    apply_dynamic_action
)

from dynamic.dynamic_reward import (
    calculate_dynamic_reward
)


SEED = 42

RESULTS_DIR = (
    Path(__file__).resolve().parent / "results"
)

MODEL_PATH = RESULTS_DIR / "ddqn_model.pth"

def load_trained_agent():

    agent = DoubleDQNAgent(seed=SEED)

    weights = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    agent.online_network.load_state_dict(
        weights
    )

    agent.online_network.eval()

    agent.epsilon = 0.0

    return agent


def evaluate_agent(env, select_action, name):

    state = env.reset()

    done = False

    total_reward = 0.0
    completed_hours = 0
    route_changes = 0

    records = []
    failure = None

    start = perf_counter()

    while not done:

        # 1. Get valid actions

        valid_ids = env.get_valid_action_ids()

        # 2. Select action

        action_id = select_action(
            state,
            valid_ids
        )

        # 3. Execute action

        next_state, reward, done, info = env.step(
            action_id
        )

        result = info["evaluation"]

        reward_info = info["reward_components"]

        # 4. Update statistics

        total_reward += reward

        if info["committed"]:

            completed_hours += 1

            if action_id != 0:
                route_changes += 1

        # 5. Record hourly results

        record = {
            "agent": name,
            "hour": info["hour"],
            "action_id": action_id,
            "action": ACTION_SPACE[action_id],
            "fleet": result["fleet"],
            "coverage": result["served_ratio"],
            "average_travel_time":
                result["travel_time"]["average"],
            "service_quality":
                reward_info["service_quality"],
            "operational_cost":
                reward_info["operational_cost"],
            "transition_cost":
                reward_info["transition_cost"],
            "reward": reward,
            "feasible": result["feasible"],
            "committed": info["committed"],
            "done": done
        }

        records.append(record)

        print(
            f"Hour: {info['hour']:02d} | "
            f"Action: {ACTION_SPACE[action_id]} | "
            f"Fleet: {result['fleet']} | "
            f"Coverage: {result['served_ratio']:.2%} | "
            f"Reward: {reward:.6f} | "
            f"Feasible: {result['feasible']}"
        )

        # 6. Preserve failed state for diagnosis

        if not info["committed"]:

            failure = {
                "state": state,
                "valid_ids": valid_ids,
                "action_id": action_id
            }

        # 7. Move to next state

        state = next_state

    elapsed = perf_counter() - start

    print("\n--- Evaluation Summary ---")

    print("Agent:", name)

    print("Total reward:", total_reward)

    print(
        "Completed hours:",
        completed_hours,
        "/",
        len(env.hourly_demands)
    )

    print("Route changes:", route_changes)

    print(f"Execution time: {elapsed:.3f}s")

    return records, failure

def diagnose_failure(graph, failure):

    if failure is None:

        print("\nNo infeasible action detected.")
        return

    state = failure["state"]

    valid_ids = failure["valid_ids"]

    selected_action = failure["action_id"]

    feasible_actions = []

    print("\n--- Failure Diagnosis ---")

    print("Failed hour:", state["hour"])

    print(
        "Selected action:",
        ACTION_SPACE[selected_action]
    )

    print("Total valid actions:", len(valid_ids))

    for action_id in valid_ids:

        candidate = apply_dynamic_action(
            graph,
            state["routes"],
            action_id
        )

        result = evaluate_network(
            graph,
            candidate,
            state["demand"]
        )

        reward_info = calculate_dynamic_reward(
            state["routes"],
            result
        )

        if result["feasible"]:

            feasible_actions.append({
                "action_id": action_id,
                "fleet": result["fleet"],
                "reward": reward_info["reward"]
            })

    print(
        "Feasible actions:",
        len(feasible_actions)
    )

    if feasible_actions:

        best = max(
            feasible_actions,
            key=lambda x: x["reward"]
        )

        print(
            "Best feasible alternative:",
            ACTION_SPACE[best["action_id"]]
        )

        print("Alternative fleet:", best["fleet"])

        print("Alternative reward:", best["reward"])

    else:

        print(
            "No feasible single-edit action "
            "exists for this state."
        )

def save_results(records, filename):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = RESULTS_DIR / filename

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()

        writer.writerows(records)

    print("Results saved:", path)        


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

    env = DynamicTransitEnvironment(
        graph,
        demands,
        routes
    )

    # 1. Double DQN evaluation

    print("\n=== DOUBLE DQN AGENT ===")

    ddqn_agent = load_trained_agent()

    ddqn_records, failure = evaluate_agent(
        env,
        lambda state, valid_ids:
            ddqn_agent.select_action(
                encode_state(state),
                valid_ids,
                explore=False
            ),
        "Double DQN"
    )

    save_results(
        ddqn_records,
        "ddqn_evaluation.csv"
    )

    diagnose_failure(graph, failure)

    # 2. Random Agent evaluation

    print("\n=== RANDOM AGENT ===")

    random_agent = RandomAgent(seed=SEED)

    random_records, _ = evaluate_agent(
        env,
        random_agent.select_action,
        "Random"
    )

    save_results(
        random_records,
        "random_evaluation.csv"
    )

    # 3. Greedy Agent evaluation

    print("\n=== GREEDY AGENT ===")

    greedy_agent = GreedyAgent(graph)

    greedy_records, _ = evaluate_agent(
        env,
        greedy_agent.select_action,
        "Greedy"
    )

    save_results(
        greedy_records,
        "greedy_evaluation.csv"
    )    