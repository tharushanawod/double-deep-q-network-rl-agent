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

from dynamic.demand_loader import load_hourly_demands
from dynamic.initial_network import load_initial_network
from dynamic.dynamic_environment import DynamicTransitEnvironment
from dynamic.state_encoder import encode_state
from dynamic.action_mask import build_action_mask
from dynamic.ddqn_agent import DoubleDQNAgent


NUM_EPISODES = 100
SEED = 42

RESULTS_DIR = Path(__file__).resolve().parent / "results"

def train_episode(env, agent):

    state = env.reset()

    done = False

    total_reward = 0.0
    steps = 0
    completed_hours = 0
    route_changes = 0

    losses = []

    start = perf_counter()

    while not done:

        # 1. Encode current state

        encoded_state = encode_state(state)

        # 2. Get valid actions

        valid_ids = env.get_valid_action_ids()

        # 3. Select action

        action_id = agent.select_action(
            encoded_state,
            valid_ids
        )

        # 4. Execute action

        next_state, reward, done, info = env.step(
            action_id
        )

        # 5. Encode next state and action mask

        if done:

            encoded_next_state = None
            next_action_mask = None

        else:

            encoded_next_state = encode_state(
                next_state
            )

            next_action_mask = build_action_mask(
                env.get_valid_action_ids()
            )

        # 6. Store experience

        agent.replay_buffer.push(
            encoded_state,
            action_id,
            reward,
            encoded_next_state,
            done,
            next_action_mask
        )

        # 7. Train neural network

        loss = agent.learn()

        if loss is not None:
            losses.append(loss)

        # 8. Decay epsilon

        agent.decay_epsilon()

        # 9. Update statistics

        total_reward += reward
        steps += 1

        if info["committed"]:

            completed_hours += 1

            if action_id != 0:
                route_changes += 1

        # 10. Move to next state

        state = next_state

    elapsed = perf_counter() - start

    average_loss = (
        sum(losses) / len(losses)
        if losses else None
    )

    return {
        "total_reward": total_reward,
        "steps": steps,
        "completed_hours": completed_hours,
        "route_changes": route_changes,
        "average_loss": average_loss,
        "epsilon": agent.epsilon,
        "buffer_size": len(agent.replay_buffer),
        "learning_steps": agent.learning_steps,
        "execution_time": elapsed
    }


def train_agent(env, agent, num_episodes):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log_path = RESULTS_DIR / "training_history.csv"

    with open(log_path, "w", newline="") as file:

        writer = None

        for episode in range(1, num_episodes + 1):

            metrics = train_episode(env, agent)

            record = {
                "episode": episode,
                **metrics
            }

            # Initialize CSV writer

            if writer is None:

                writer = csv.DictWriter(
                    file,
                    fieldnames=record.keys()
                )

                writer.writeheader()

            # Save episode results

            writer.writerow(record)
            file.flush()

            # Prepare loss for printing

            loss_text = (
                f"{metrics['average_loss']:.6f}"
                if metrics["average_loss"] is not None
                else "N/A"
            )

            print(
                f"Episode: {episode:04d} | "
                f"Reward: {metrics['total_reward']:.6f} | "
                f"Hours: {metrics['completed_hours']}/24 | "
                f"Changes: {metrics['route_changes']} | "
                f"Epsilon: {metrics['epsilon']:.4f} | "
                f"Loss: {loss_text} | "
                f"Buffer: {metrics['buffer_size']} | "
                f"Updates: {metrics['learning_steps']} | "
                f"Time: {metrics['execution_time']:.2f}s"
            )

    # Save trained model weights

    model_path = RESULTS_DIR / "ddqn_model.pth"

    torch.save(
        agent.online_network.state_dict(),
        model_path
    )

    print("\nTraining completed.")
    print("Model saved:", model_path)
    print("Training history:", log_path)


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

    agent = DoubleDQNAgent(seed=SEED)

    print("Starting Double DQN training")
    print("=" * 60)

    train_agent(
        env,
        agent,
        NUM_EPISODES
    )    