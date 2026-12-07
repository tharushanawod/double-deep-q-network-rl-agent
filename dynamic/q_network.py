import torch
import torch.nn as nn

from dynamic.state_encoder import STATE_SIZE
from dynamic.action_mask import NUM_ACTIONS

class QNetwork(nn.Module):

    def __init__(
        self,
        state_size=STATE_SIZE,
        num_actions=NUM_ACTIONS
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_actions)

        )

    def forward(self, state):

        return self.network(state)

online_network = QNetwork()

target_network = QNetwork()

target_network.load_state_dict(
    online_network.state_dict()
)

target_network.eval()

target_network.requires_grad_(False)    
