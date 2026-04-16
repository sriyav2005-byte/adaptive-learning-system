import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.fc(x)

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)
    
    def __len__(self):
        return len(self.buffer)

class RLAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, batch_size=64, epsilon_decay_steps=5000):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay_steps = epsilon_decay_steps
        self.train_updates = 0
        self.min_replay_size = max(500, batch_size * 4)
        
        # Policy and Target Networks
        self.policy_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        self.memory = ReplayBuffer()
        
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_t)
            return torch.argmax(q_values, dim=1).item()
            
    def train_step(self):
        if len(self.memory) < max(self.batch_size, self.min_replay_size):
            return 0.0
            
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        state_t = torch.FloatTensor(states)
        action_t = torch.LongTensor(actions).unsqueeze(1)
        reward_t = torch.FloatTensor(rewards).unsqueeze(1)
        next_state_t = torch.FloatTensor(next_states)
        done_t = torch.FloatTensor(dones).unsqueeze(1)
        
        # Current Q
        q_values = self.policy_net(state_t).gather(1, action_t)
        
        # Target Q
        with torch.no_grad():
            max_next_q = self.target_net(next_state_t).max(1)[0].unsqueeze(1)
            target_q = reward_t + (1 - done_t) * self.gamma * max_next_q
            
        loss = self.criterion(q_values, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        self.train_updates += 1
        progress = min(1.0, self.train_updates / float(self.epsilon_decay_steps))
        self.epsilon = max(self.epsilon_min, 1.0 - progress * (1.0 - self.epsilon_min))
            
        return loss.item()
        
    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
