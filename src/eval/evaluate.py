import os
import sys
import numpy as np
import torch

# Add the root directory to path to allow src imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, parent_dir)

from src.data.preprocess import load_interactions_dataframe, EdNetSequenceDataset
from src.models.dkt import DKT
from src.rl.agent import DQN
from src.eval.baselines import RandomAgent, DifficultyOnlyAgent

def binary_auc(y_true, y_score):
    order = np.argsort(y_score)
    y_true = np.asarray(y_true)[order]
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y_true) + 1)
    pos_rank_sum = np.sum(ranks[y_true == 1])
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def ndcg_at_k(relevance, scores, k=5):
    idx = np.argsort(scores)[::-1][:k]
    gains = np.asarray(relevance)[idx]
    discounts = 1.0 / np.log2(np.arange(2, 2 + len(gains)))
    dcg = np.sum(gains * discounts)
    ideal = np.sort(np.asarray(relevance))[::-1][:k]
    idcg = np.sum(ideal * discounts)
    return float(dcg / idcg) if idcg > 0 else 0.0

def run_evaluation(csv_path=None, num_concepts=10):
    df = load_interactions_dataframe(csv_path)
    dataset = EdNetSequenceDataset(df, num_concepts=num_concepts, max_seq_len=200)

    dkt = DKT(num_concepts=num_concepts)
    dkt.load_state_dict(torch.load("models_chk/dkt.pth", map_location="cpu", weights_only=True))
    dkt.eval()
    dqn = DQN(num_concepts, num_concepts)
    dqn.load_state_dict(torch.load("models_chk/dqn.pth", map_location="cpu", weights_only=True))
    dqn.eval()

    random_agent = RandomAgent(num_concepts)
    difficulty_agent = DifficultyOnlyAgent(num_concepts)
    y_true, y_prob = [], []
    rl_ndcg_scores = []
    random_ndcg_scores = []
    difficulty_ndcg_scores = []
    with torch.no_grad():
        for x, target_ids, targets, mask in dataset:
            pred = dkt(x.unsqueeze(0)).squeeze(0).numpy()
            valid_idx = np.where(mask.numpy() > 0)[0]
            if len(valid_idx) == 0:
                continue
            for t in valid_idx:
                concept = int(target_ids[t].item())
                prob = float(pred[t, concept])
                y_prob.append(prob)
                y_true.append(int(targets[t].item()))

            final_mastery = pred[valid_idx[-1]]
            q_scores = dqn(torch.FloatTensor(final_mastery).unsqueeze(0)).squeeze(0).numpy()
            relevance = np.zeros(num_concepts)
            relevance[int(target_ids[valid_idx[-1]].item())] = 1
            rl_ndcg_scores.append(ndcg_at_k(relevance, q_scores, k=5))

            random_action = random_agent.act(final_mastery)
            random_scores = np.zeros(num_concepts)
            random_scores[random_action] = 1
            random_ndcg_scores.append(ndcg_at_k(relevance, random_scores, k=5))

            difficulty_action = difficulty_agent.act(final_mastery)
            difficulty_scores = np.zeros(num_concepts)
            difficulty_scores[difficulty_action] = 1
            difficulty_ndcg_scores.append(ndcg_at_k(relevance, difficulty_scores, k=5))

    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
    acc = float(np.mean(np.array(y_pred) == np.array(y_true))) if y_true else 0.0
    auc = binary_auc(y_true, y_prob) if y_true else 0.5
    ndcg_rl = float(np.mean(rl_ndcg_scores)) if rl_ndcg_scores else 0.0
    ndcg_random = float(np.mean(random_ndcg_scores)) if random_ndcg_scores else 0.0
    ndcg_difficulty = float(np.mean(difficulty_ndcg_scores)) if difficulty_ndcg_scores else 0.0
    print(f"DKT Accuracy: {acc:.4f}")
    print(f"DKT AUC: {auc:.4f}")
    print(f"RL NDCG@5: {ndcg_rl:.4f}")
    print(f"Difficulty Baseline NDCG@5: {ndcg_difficulty:.4f}")
    print(f"Random Baseline NDCG@5: {ndcg_random:.4f}")

if __name__ == "__main__":
    run_evaluation()
