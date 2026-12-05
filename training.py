
def run_episode(env, agent, verbose=False):

    # 1. Start a new episode

    state = env.reset()
    done = False

    step_count = 0

    # 2. Run until episode finishes

    while not done:

        actions = env.get_available_actions()

        if not actions:
            raise RuntimeError("No available actions.")

        # 3. Agent selects an action

        action = agent.select_action(
            state,
            actions
        )

        # 4. Environment executes the action

        state, reward, done, info = env.step(
            action
        )

        step_count += 1

        # 5. Display step information

        if verbose:

            print("Step:", step_count)
            print("Action:", action)
            print("State:", state)
            print(f"Reward: {reward:.10f}")
            print("Served:", info["served"])
            print("Fleet:", info["fleet"])
            print("Done:", done)
            print("------------------------")

    # 6. Return final network performance

    return {
        "state": state,
        "reward": reward,
        "steps": step_count,
        "info": info
    }


def run_learning_episode(
    env,
    agent,
    epsilon,
    verbose=False
):

    state = env.reset()

    agent.start_episode()

    done = False

    step_count = 0

    best_in_episode = None

    while not done:

        # 1. Get available actions

        actions = env.get_available_actions()

        # 2. Choose an action

        action = agent.select_action(
            state,
            actions,
            epsilon
        )

        # 3. Execute action

        new_state, reward, done, info = env.step(
            action
        )

        # 4. Learn from experience

        agent.learn(
            state,
            action,
            reward
        )

        # 5. Update current state

        state = new_state

        # Update END Q-value whenever ending is legal
        # if not done:

        #     end_action = ("END", None)

        # if end_action in env.get_available_actions():

        #     agent.q_table[(state, end_action)] = reward

        step_count += 1

        # 6. Track best complete, feasible network

        complete = (
            bool(state)
            and all(len(route) >= 2 for route in state)
        )

        if (
            complete
            and info["feasible"]
            and info["served"] > 0
            and not info["has_duplicate_routes"]
            ):

            if (
                best_in_episode is None
                or reward > best_in_episode["reward"]
            ):

                best_in_episode = {
                    "state": state,
                    "reward": reward,
                    "info": info
                }

        # 7. Display step information

        if verbose:

            print("Step:", step_count)
            print("Action:", action)
            print("State:", state)
            print(f"Reward: {reward:.10f}")
            print("Q-table size:", len(agent.q_table))
            print("--------------------")

    return {
        "state": state,
        "reward": reward,
        "steps": step_count,
        "info": info,
        "best_in_episode": best_in_episode
    }



def train_q_agent(
    env,
    agent,
    num_episodes=100
):

    if num_episodes < 1:
        raise ValueError("Episodes must be positive.")

    history = []

    best_result = None

    for episode in range(1, num_episodes + 1):

        # Equation 19 - Linear epsilon decay

        epsilon = (
            num_episodes - episode
        ) / num_episodes

        # Run one learning episode

        result = run_learning_episode(
            env,
            agent,
            epsilon
        )

        history.append(result)

        # Track best observed feasible network

        candidate = result["best_in_episode"]

        if candidate is not None:

            if (
                best_result is None
                or candidate["reward"] > best_result["reward"]
            ):

                best_result = candidate

        # Print training progress

        info = result["info"]

        best_reward = (
            best_result["reward"]
            if best_result is not None
            else 0.0
        )

        print(
            f"Episode: {episode:5d} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Served: {info['served_ratio'] * 100:6.2f}% | "
            f"Fleet: {info['fleet']:3d} | "
            f"Reward: {result['reward']:.10f} | "
            f"Best: {best_reward:.10f} | "
            f"Q-size: {len(agent.q_table)}"
        )

    return history, best_result
