"""
Reinforcement Learning Agent for Self-Healing Network  [FIXED v2]

Fixes applied:
- D3: MSELoss replaced with SmoothL1Loss (Huber) for stable DQN training
- D4: epsilon not saved to checkpoint (always starts fresh on load)
"""

import os
import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.utils.logger import setup_logger

logger = setup_logger("rl_agent")


class DQNetwork(nn.Module if TORCH_AVAILABLE else object):
    """Deep Q-Network for learning optimal healing actions."""

    def __init__(self, state_size: int = 20, action_size: int = 6):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_size),
        )

    def forward(self, x):
        return self.network(x)


class ReplayMemory:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int = 10000):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        return random.sample(self.memory, min(batch_size, len(self.memory)))

    def __len__(self):
        return len(self.memory)


class HealingEnvironment:
    """
    Simulated environment for training the RL healing agent.
    State: 20-dim network metrics vector
    Actions: 6 healing actions
    Rewards: shaped to reflect real-world healing effectiveness
    """

    HEALING_ACTIONS = [
        "node_reboot",
        "reroute_traffic",
        "load_balance",
        "isolate_node",
        "resource_reallocation",
        "firmware_rollback",
    ]

    OPTIMAL_ACTIONS = {
        0: 2,   # Normal -> load_balance
        1: 0,   # Overheating -> reboot
        2: 1,   # Link failure -> reroute
        3: 1,   # Packet loss -> reroute
        4: 2,   # Latency spike -> load_balance
        5: 3,   # Unauthorized access -> isolate
        6: 3,   # Data injection -> isolate
        7: 3,   # DoS attack -> isolate
        8: 1,   # MITM -> reroute
        9: 4,   # Sensor drift -> resource_reallocation
        10: 5,  # Firmware corruption -> rollback
    }

    def __init__(self, state_size: int = 20):
        self.state_size = state_size
        self.current_state: Optional[np.ndarray] = None
        self.current_fault: int = 0
        self.steps: int = 0
        self.max_steps: int = 10

    def reset(self) -> np.ndarray:
        self.current_fault = random.randint(0, 10)
        self.steps = 0
        self.current_state = self._generate_state(self.current_fault)
        return self.current_state

    def _generate_state(self, fault_type: int) -> np.ndarray:
        state = np.array([
            random.gauss(30, 8),
            random.gauss(35, 7),
            random.gauss(35, 5),
            random.gauss(10, 3),
            max(0, random.gauss(0.005, 0.003)),
            random.gauss(0.3, 0.1),
            random.randint(5, 30),
            random.gauss(50000, 15000),
            random.gauss(45000, 12000),
            max(0, random.gauss(0.01, 0.005)),
            random.uniform(100, 86400),
            random.gauss(50, 10),
            random.gauss(0, 2),
            random.gauss(20, 5),
            random.gauss(50, 10),
            max(0, random.gauss(0, 0.5)),
            max(0, random.gauss(0, 0.3)),
            random.choice([1.0, 1.1, 1.2, 2.0]),
            random.gauss(-40, 5),
            random.gauss(5, 1),
        ], dtype=np.float32)

        if fault_type == 1:
            state[0] = random.gauss(90, 5)
            state[2] = random.gauss(85, 10)
        elif fault_type == 2:
            state[3] = random.gauss(500, 200)
            state[4] = random.gauss(0.5, 0.2)
        elif fault_type == 3:
            state[4] = random.gauss(0.4, 0.15)
            state[9] = random.gauss(0.3, 0.1)
        elif fault_type == 4:
            state[3] = random.gauss(300, 100)
            state[14] = random.gauss(300, 80)
        elif fault_type == 5:
            state[15] = random.gauss(10, 3)
            state[16] = random.gauss(5, 2)
        elif fault_type == 6:
            state[11] = random.gauss(200, 50)
            state[12] = random.gauss(50, 15)
        elif fault_type == 7:
            state[0] = random.gauss(95, 3)
            state[5] = random.gauss(0.95, 0.03)
            state[13] = random.gauss(500, 100)
        elif fault_type == 8:
            state[3] = random.gauss(100, 30)
            state[16] = random.gauss(4, 2)
        elif fault_type == 9:
            state[11] = random.gauss(80, 15)
            state[12] = random.gauss(30, 10)
        elif fault_type == 10:
            state[17] = 0.0
            state[16] = random.gauss(10, 3)

        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self.steps += 1
        optimal_action = self.OPTIMAL_ACTIONS.get(self.current_fault, 2)
        acceptable = self._get_acceptable_actions(self.current_fault)

        if action == optimal_action:
            reward = 10.0
            next_state = self._generate_state(0)
            done = True
        elif action in acceptable:
            reward = 5.0
            next_state = self._generate_state(0)
            done = True
        else:
            # Penalty scales with steps taken (time cost)
            reward = -2.0 - (self.steps * 0.1)
            next_state = self._generate_state(self.current_fault)
            done = self.steps >= self.max_steps

        self.current_state = next_state
        return next_state, reward, done

    def _get_acceptable_actions(self, fault_type: int) -> List[int]:
        acceptable = {
            0: [2, 4],
            1: [0, 4],
            2: [1, 0],
            3: [1, 2],
            4: [2, 1, 4],
            5: [3, 0],
            6: [3, 0],
            7: [3, 1],
            8: [1, 3],
            9: [4, 0],
            10: [5, 0],
        }
        return acceptable.get(fault_type, [2])


class DQNAgent:
    """Deep Q-Network Agent for learning self-healing strategies."""

    def __init__(self, config: Dict[str, Any]):
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available.")
            return

        rl_cfg = config.get("reinforcement_learning", {})
        self.state_size = rl_cfg.get("state_size", 20)
        self.action_size = rl_cfg.get("action_size", 6)
        self.gamma = rl_cfg.get("gamma", 0.99)
        self.epsilon = rl_cfg.get("epsilon_start", 1.0)
        self.epsilon_end = rl_cfg.get("epsilon_end", 0.01)
        self.epsilon_decay = rl_cfg.get("epsilon_decay", 0.995)
        self.learning_rate = rl_cfg.get("learning_rate", 0.001)
        self.memory_size = rl_cfg.get("memory_size", 10000)
        self.batch_size = rl_cfg.get("batch_size", 64)
        self.target_update = rl_cfg.get("target_update", 10)
        self.episodes = rl_cfg.get("episodes", 500)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQNetwork(self.state_size, self.action_size).to(self.device)
        self.target_net = DQNetwork(self.state_size, self.action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.memory = ReplayMemory(self.memory_size)

        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        logger.info(f"DQN Agent: state={self.state_size} actions={self.action_size} device={self.device}")

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return int(q_values.argmax().item())

    def train_step(self) -> Optional[float]:
        if len(self.memory) < self.batch_size:
            return None

        batch = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.FloatTensor(np.array(states)).to(self.device)
        actions_t = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        current_q = self.policy_net(states_t).gather(1, actions_t).squeeze()

        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(1)[0]
            target_q = rewards_t + (1 - dones_t) * self.gamma * next_q

        # FIX D3: Use Huber (SmoothL1) loss instead of MSE — more stable for DQN
        loss = nn.SmoothL1Loss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for additional stability
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def train(self, env: Optional[HealingEnvironment] = None) -> Dict[str, List[float]]:
        if env is None:
            env = HealingEnvironment(state_size=self.state_size)

        logger.info(f"Training DQN for {self.episodes} episodes...")
        self.episode_rewards = []
        self.episode_lengths = []

        for episode in range(self.episodes):
            state = env.reset()
            total_reward = 0.0
            steps = 0
            done = False

            while not done:
                action = self.select_action(state)
                next_state, reward, done = env.step(action)
                self.memory.push(state, action, reward, next_state, done)
                self.train_step()
                state = next_state
                total_reward += reward
                steps += 1

            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(steps)
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

            if (episode + 1) % self.target_update == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(self.episode_rewards[-50:])
                logger.info(
                    f"  Episode {episode+1}/{self.episodes}: "
                    f"avg_reward={avg_reward:.2f} epsilon={self.epsilon:.4f}"
                )

        logger.info(f"DQN training complete. Final avg reward: {np.mean(self.episode_rewards[-50:]):.2f}")
        return {"episode_rewards": self.episode_rewards, "episode_lengths": self.episode_lengths}

    def get_healing_action(self, state: np.ndarray) -> Tuple[int, str, float]:
        self.policy_net.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            action_idx = int(q_values.argmax().item())
            q_value = float(q_values[0, action_idx].item())
        action_name = HealingEnvironment.HEALING_ACTIONS[action_idx]
        return action_idx, action_name, q_value

    def save_model(self, save_path: str = "trained_models/dqn_agent.pth") -> None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({
            "policy_net_state_dict": self.policy_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            # FIX D4: don't save epsilon — always retrain fresh
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
        }, save_path)
        logger.info(f"DQN agent saved to {save_path}")

    def load_model(self, load_path: str = "trained_models/dqn_agent.pth") -> None:
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        # FIX D4: set epsilon to exploitation mode after loading
        self.epsilon = self.epsilon_end
        self.episode_rewards = checkpoint.get("episode_rewards", [])
        self.episode_lengths = checkpoint.get("episode_lengths", [])
        logger.info(f"DQN agent loaded from {load_path}")
