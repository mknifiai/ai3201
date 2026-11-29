import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import math
from collections import deque
import matplotlib.pyplot as plt
from IPython import display

plt.ion()

# Device selection
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")


# ---------------------------------------------------------------------------
# Neural Network for DQN
# ---------------------------------------------------------------------------
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.as_tensor(np.array(states), dtype=torch.float32, device=device),
            torch.as_tensor(actions, dtype=torch.long, device=device),
            torch.as_tensor(rewards, dtype=torch.float32, device=device),
            torch.as_tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.as_tensor(dones, dtype=torch.float32, device=device),
        )

    def __len__(self):
        return len(self.memory)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_durations(episode_durations, show_result=False):
    plt.figure(1)
    durations_t = torch.tensor(episode_durations, dtype=torch.float)
    if show_result:
        plt.title('Result')
    else:
        plt.clf()
        plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.detach().cpu().tolist())
    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.detach().cpu().tolist())
    plt.pause(0.001)
    if not show_result:
        display.display(plt.gcf())
        display.clear_output(wait=True)
    else:
        display.display(plt.gcf())


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
ENV_ID = "CartPole-v1"
LEARNING_RATE = 1e-3
GAMMA = 0.99
EPS_START = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.995          # per-episode multiplicative decay
BATCH_SIZE = 64
MEMORY_SIZE = 100_000
EPISODES = 600
TAU = 0.005                # soft-update rate for the target network
GRAD_CLIP = 100.0
USE_DOUBLE_DQN = True


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
env = gym.make(ENV_ID)
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

policy_net = DQN(state_size, action_size).to(device)
target_net = DQN(state_size, action_size).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

criterion = nn.HuberLoss()
optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
memory = ReplayMemory(MEMORY_SIZE)


def select_action(state, epsilon):
    if random.random() <= epsilon:
        return random.randrange(action_size)
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(policy_net(state_t).argmax(dim=1).item())


def optimize_model():
    if len(memory) < BATCH_SIZE:
        return None

    states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)

    # Q(s, a) for the actions that were actually taken
    q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        if USE_DOUBLE_DQN:
            # Action selection by the policy net, evaluation by the target net
            next_actions = policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q_values = target_net(next_states).gather(1, next_actions).squeeze(1)
        else:
            next_q_values = target_net(next_states).max(1)[0]

        target_q_values = rewards + GAMMA * next_q_values * (1.0 - dones)

    loss = criterion(q_values, target_q_values)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_value_(policy_net.parameters(), GRAD_CLIP)
    optimizer.step()
    return loss.item()


def soft_update(target, source, tau):
    for t_param, s_param in zip(target.parameters(), source.parameters()):
        t_param.data.copy_(tau * s_param.data + (1.0 - tau) * t_param.data)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
from itertools import count

episode_durations = []
epsilon = EPS_START

for episode in range(EPISODES):
    state, _ = env.reset()
    total_reward = 0

    for t in count():
        action = select_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        memory.push(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward

        optimize_model()
        # Soft-update the target network every step
        soft_update(target_net, policy_net, TAU)

        if done:
            episode_durations.append(t + 1)
            plot_durations(episode_durations)
            break

    epsilon = max(EPS_MIN, EPS_DECAY * epsilon)

env.close()
print("Training complete.")
plot_durations(episode_durations, show_result=True)
plt.ioff()
plt.show()

# Save the trained policy
torch.save(policy_net.state_dict(), "dqn_cartpole.pth")
print("Model saved to dqn_cartpole.pth")


# ---------------------------------------------------------------------------
# Evaluation with rendering (greedy policy, this is where you watch it play)
# ---------------------------------------------------------------------------
def evaluate(n_episodes=5, render=True):
    eval_env = gym.make(ENV_ID, render_mode="human" if render else None)
    policy_net.eval()
    for ep in range(n_episodes):
        state, _ = eval_env.reset()
        done, ep_reward = False, 0
        while not done:
            action = select_action(state, epsilon=0.0)  # pure greedy
            state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            ep_reward += reward
        print(f"Eval episode {ep + 1}: reward = {ep_reward}")
    eval_env.close()


evaluate(n_episodes=20)   # uncomment to watch the trained agent