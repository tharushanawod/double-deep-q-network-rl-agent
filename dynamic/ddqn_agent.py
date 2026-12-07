import random

import torch
import torch.nn as nn

from dynamic.q_network import QNetwork

from dynamic.replay_buffer import (
    ReplayBuffer,
    BUFFER_CAPACITY,
    BATCH_SIZE
)

from dynamic.action_mask import (
    build_action_mask,
    select_masked_action
)


LEARNING_RATE = 0.001
GAMMA = 0.9

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 10000

TARGET_UPDATE_INTERVAL = 200

WARMUP_STEPS = 500

class DoubleDQNAgent:

    def __init__(self, seed=42):

        self.rng = random.Random(seed)

        torch.manual_seed(seed)

        # Online and Target Networks

        self.online_network = QNetwork()
        self.target_network = QNetwork()

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

        self.target_network.eval()
        self.target_network.requires_grad_(False)

        # Optimizer

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=LEARNING_RATE
        )

        # Loss function

        self.loss_function = nn.SmoothL1Loss()

        # Experience Replay

        self.replay_buffer = ReplayBuffer(
            capacity=BUFFER_CAPACITY,
            seed=seed
        )

        # Exploration

        self.epsilon = EPSILON_START

        self.action_steps = 0
        self.learning_steps = 0

    def select_action(
        self,
        encoded_state,
        valid_ids,
        explore=True
    ):

        if not valid_ids:
            raise ValueError(
                "No valid actions available."
            )

        # Exploration

        if explore and self.rng.random() < self.epsilon:

            return self.rng.choice(valid_ids)

        # Exploitation

        state_tensor = torch.from_numpy(
            encoded_state
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.online_network(
                state_tensor
            )

        q_values = q_values.squeeze(0).numpy()

        action_mask = build_action_mask(
            valid_ids
        )

        return select_masked_action(
            q_values,
            action_mask
        )        

    def decay_epsilon(self):

        self.action_steps += 1

        fraction = min(
            self.action_steps / EPSILON_DECAY_STEPS,
            1.0
        )

        self.epsilon = (
            EPSILON_START
            + fraction * (
                EPSILON_END - EPSILON_START
            )
        )    

    def update_target_network(self):

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )        

    def learn(self):

        # 1. Check replay buffer size

        if len(self.replay_buffer) < max(
            WARMUP_STEPS,
            BATCH_SIZE
        ):
            return None

        # 2. Sample a random batch

        batch = self.replay_buffer.sample(
            BATCH_SIZE
        )

        # 3. Convert arrays to tensors

        states = torch.from_numpy(
            batch["states"]
        )

        actions = torch.from_numpy(
            batch["actions"]
        )

        rewards = torch.from_numpy(
            batch["rewards"]
        )

        next_states = torch.from_numpy(
            batch["next_states"]
        )

        dones = torch.from_numpy(
            batch["dones"]
        )

        next_action_masks = torch.from_numpy(
            batch["next_action_masks"]
        )

        # 4. Predict current Q-values

        all_q_values = self.online_network(
            states
        )

        current_q_values = all_q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # 5. Calculate Double DQN targets

        with torch.no_grad():

            target_q_values = rewards.clone()

            non_terminal = ~dones

            if non_terminal.any():

                active_next_states = (
                    next_states[non_terminal]
                )

                active_masks = (
                    next_action_masks[non_terminal]
                )

                # Online Network selects actions

                next_online_q = self.online_network(
                    active_next_states
                )

                masked_next_q = next_online_q.masked_fill(
                    ~active_masks,
                    -torch.inf
                )

                next_actions = masked_next_q.argmax(
                    dim=1,
                    keepdim=True
                )

                # Target Network evaluates actions

                next_target_q = self.target_network(
                    active_next_states
                )

                next_q_values = next_target_q.gather(
                    1,
                    next_actions
                ).squeeze(1)

                target_q_values[non_terminal] += (
                    GAMMA * next_q_values
                )

        # 6. Calculate loss

        loss = self.loss_function(
            current_q_values,
            target_q_values
        )

        # 7. Backpropagation

        self.optimizer.zero_grad()

        loss.backward()

        # 8. Gradient clipping

        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            max_norm=10.0
        )

        # 9. Update Online Network weights

        self.optimizer.step()

        self.learning_steps += 1

        # 10. Synchronize Target Network

        if (
            self.learning_steps
            % TARGET_UPDATE_INTERVAL == 0
        ):

            self.update_target_network()

        return loss.item()        
