import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout

import psutil

import config
from environment import TransitEnvironment
from q_learning_agent import ModifiedQLearningAgent
from training import train_q_agent


def print_network(best):
    if best is None:
        print("No feasible network found.")
        return

    info = best["info"]
    for i, route in enumerate(best["state"], 1):
        print(f"Route {i}: {route}")

    print("Number of routes:", len(best["state"]))
    print("Direct passengers:", info["direct"])
    print("Transfer passengers:", info["transfer"])
    print("Unmet passengers:", info["unmet"])
    print("Served percentage:", round(info["served_ratio"] * 100, 2))
    print("Fleet:", info["fleet"])
    print("Frequencies:", info["frequencies"])
    print("Total travel time:", info["travel_time"]["total"])
    print("Feasible:", info["feasible"])
    print(f"Best reward: {best['reward']:.10f}")


def run_replication(replication_id, seed, graph, demand, core_id):
    process_id = os.getpid()
    process = psutil.Process(process_id)
    if core_id is not None:
        process.cpu_affinity([core_id])

    print(
        f"Replication {replication_id} started | Seed: {seed} | "
        f"CPU affinity: {process.cpu_affinity()} | PID: {process_id}",
        flush=True,
    )

    start_time = time.perf_counter()
    env = TransitEnvironment(
        graph, demand, max_stops=config.MAX_STOPS, max_routes=config.MAX_ROUTES
    )
    agent = ModifiedQLearningAgent(seed=seed)
    log_path = config.LOG_DIR / f"replication_{replication_id}_seed_{seed}.txt"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        with redirect_stdout(log_file):
            print(f"Replication: {replication_id}")
            print(f"Seed: {seed}")
            print(f"CPU affinity: {process.cpu_affinity()}")
            print(f"Process ID: {process_id}")
            print(f"Episodes: {config.NUM_EPISODES}")
            print("=" * 70)

            history, best = train_q_agent(env, agent, num_episodes=config.NUM_EPISODES)
            elapsed_time = time.perf_counter() - start_time
            total_steps = sum(result["steps"] for result in history)
            average_steps = total_steps / len(history) if history else 0
            q_table_size = len(agent.q_table)

            print("\n--- Best Network ---")
            print_network(best)
            print("\n--- Training Statistics ---")
            print("Q-table size:", q_table_size)
            print("Total steps:", total_steps)
            print(f"Average steps per episode: {average_steps:.2f}")
            print(f"Execution time: {elapsed_time:.2f} seconds")
            print(f"Execution time: {elapsed_time / 60:.2f} minutes")

    return {
        "replication": replication_id,
        "seed": seed,
        "core_id": core_id,
        "process_id": process_id,
        "best": best,
        "q_table_size": q_table_size,
        "total_steps": total_steps,
        "average_steps": average_steps,
        "execution_time": elapsed_time,
        "log_path": str(log_path),
    }


def run_parallel_replications(graph, demand):
    num_replications = config.NUM_REPLICATIONS
    seeds = config.SEEDS
    if len(seeds) != num_replications:
        raise ValueError("Number of seeds must match number of replications.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Replication seeds must be unique.")

    available_cores = psutil.Process().cpu_affinity()
    print("Physical CPU cores:", psutil.cpu_count(logical=False))
    print("Logical CPUs:", psutil.cpu_count(logical=True))
    print("Available logical CPUs:", available_cores)
    if len(available_cores) < num_replications:
        raise RuntimeError(
            f"At least {num_replications} available logical CPUs are required."
        )

    selected_cores = (
        available_cores[:num_replications]
        if config.ENABLE_CPU_AFFINITY
        else [None] * num_replications
    )
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- Parallel Training Started ---")
    print("Replications:", num_replications)
    print("Episodes per replication:", config.NUM_EPISODES)
    print("Total episodes:", num_replications * config.NUM_EPISODES)
    print("Selected CPUs:", selected_cores)
    print("=" * 70)

    results = []
    start_time = time.perf_counter()
    with ProcessPoolExecutor(max_workers=num_replications) as executor:
        futures = {}
        for replication_id, (seed, core_id) in enumerate(zip(seeds, selected_cores), 1):
            future = executor.submit(
                run_replication, replication_id, seed, graph, demand, core_id
            )
            futures[future] = replication_id

        for future in as_completed(futures):
            replication_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                _print_completed_replication(result)
            except Exception as error:
                print(f"Replication {replication_id} failed: {error}")

    elapsed_time = time.perf_counter() - start_time
    results.sort(key=lambda result: result["replication"])
    return results, elapsed_time


def _print_completed_replication(result):
    print(
        f"\nReplication {result['replication']} completed in "
        f"{result['execution_time']:.2f} seconds",
        flush=True,
    )

    best = result["best"]
    if best is None:
        print("No feasible network found.")
    else:
        print(f"Served: {best['info']['served_ratio'] * 100:.2f}%")
        print(f"Best reward: {best['reward']:.10f}")

    print("Log file:", result["log_path"])


def print_replication_summary(results, total_elapsed_time):
    print("\n" + "=" * 70)
    print("REPLICATION SUMMARY")
    print("=" * 70)

    for result in results:
        print(f"\n--- Replication {result['replication']} ---")
        print("Seed:", result["seed"])
        print("Assigned CPU:", result["core_id"])
        print("Process ID:", result["process_id"])
        print("Q-table size:", result["q_table_size"])
        print("Total steps:", result["total_steps"])
        print(f"Average steps: {result['average_steps']:.2f}")
        print(f"Execution time: {result['execution_time']:.2f} seconds")
        print_network(result["best"])

    valid_results = [result for result in results if result["best"] is not None]
    if valid_results:
        _print_overall_performance(valid_results)
    else:
        print("\nNo feasible networks found.")

    print("\n" + "=" * 70)
    print("EXECUTION STATISTICS")
    print("=" * 70)
    print("Completed replications:", len(results), "/", config.NUM_REPLICATIONS)
    print("Replications with feasible results:", len(valid_results))
    print("Total completed episodes:", len(results) * config.NUM_EPISODES)
    print("Total steps:", sum(result["total_steps"] for result in results))
    print(f"Total parallel execution time: {total_elapsed_time:.2f} seconds")
    print(f"Total parallel execution time: {total_elapsed_time / 60:.2f} minutes")


def _print_overall_performance(valid_results):
    best_replication = max(valid_results, key=lambda result: result["best"]["reward"])
    print("\n" + "=" * 70)
    print("OVERALL BEST NETWORK")
    print("=" * 70)
    print("Best replication:", best_replication["replication"])
    print("Best seed:", best_replication["seed"])
    print_network(best_replication["best"])

    networks = [result["best"] for result in valid_results]
    average_coverage = sum(
        best["info"]["served_ratio"] * 100 for best in networks
    ) / len(networks)
    average_reward = sum(best["reward"] for best in networks) / len(networks)
    average_fleet = sum(best["info"]["fleet"] for best in networks) / len(networks)

    print("\n--- Average Performance ---")
    print(f"Average demand coverage: {average_coverage:.2f}%")
    print(f"Average best reward: {average_reward:.10f}")
    print(f"Average fleet: {average_fleet:.2f}")
