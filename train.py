import torch
import torch.nn as nn
import numpy as np
from src.data.preprocess import get_dataloader, load_interactions_dataframe
from src.models.dkt import DKT
from src.rl.agent import RLAgent
from src.rl.environment import EdNetEnv
from src.eval.evaluate import run_evaluation
import os

def train_dkt(csv_path=None, epochs=10, num_concepts=10):
    df = load_interactions_dataframe(csv_path)
    dataloader = get_dataloader(batch_size=32, num_concepts=num_concepts, max_seq_len=200, df=df)
    dkt = DKT(num_concepts=num_concepts)
    optimizer = torch.optim.Adam(dkt.parameters(), lr=1e-3)
    criterion = nn.BCELoss(reduction='none')
    
    print("Training Deep Knowledge Tracing Model...")
    for epoch in range(epochs):
        total_loss = 0
        for x, target_ids, targets, mask in dataloader:
            optimizer.zero_grad()
            preds = dkt(x) 
            
            gathered_preds = preds.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
            
            loss = criterion(gathered_preds, targets)
            loss = (loss * mask).sum() / (mask.sum() + 1e-8)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"DKT Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(dataloader):.4f}")
        
    os.makedirs("models_chk", exist_ok=True)
    torch.save(dkt.state_dict(), "models_chk/dkt.pth")
    print("DKT Weights Saved -> models_chk/dkt.pth")
    return dkt

def train_rl(episodes=700, num_concepts=10):
    env = EdNetEnv(num_concepts=num_concepts)
    agent = RLAgent(state_dim=num_concepts, action_dim=num_concepts)
    
    print("\nTraining DQN Agent on realistic learning environment...")
    rewards_window = []
    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        while True:
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            
            agent.train_step()
            state = next_state
            total_reward += reward
            
            if done:
                break

        rewards_window.append(total_reward)
        if len(rewards_window) > 100:
            rewards_window.pop(0)

        if ep % 20 == 0:
            agent.update_target_network()
            
        if (ep + 1) % 100 == 0:
            print(
                f"RL Episode {ep+1}/{episodes} - Reward: {total_reward:.2f} "
                f"- Avg100: {np.mean(rewards_window):.2f} - Epsilon: {agent.epsilon:.2f}"
            )
    
    os.makedirs("models_chk", exist_ok=True)
    torch.save(agent.policy_net.state_dict(), "models_chk/dqn.pth")
    print("DQN Weights Saved -> models_chk/dqn.pth")

if __name__ == "__main__":
    train_dkt()
    train_rl()
    run_evaluation()
