import numpy as np
import torch

from src.core.config import settings


class RecommendationService:
    def __init__(self, dqn_model) -> None:
        self.dqn_model = dqn_model

    def _rl_recommend(self, state: np.ndarray, behavior: dict, top_k: int) -> list[dict]:
        with torch.no_grad():
            q_values = self.dqn_model(torch.FloatTensor(state).unsqueeze(0)).squeeze(0).numpy()

        top_actions = np.argsort(q_values)[::-1][:top_k]
        recs = []
        for rank, action in enumerate(top_actions, start=1):
            score = float(q_values[action])
            mastery = float(state[action])
            expected_gain = float(max(0.0, 1.0 - mastery) * (0.5 + score / (abs(score) + 1.0)))
            behavioral_boost = min(0.2, behavior.get("events_24h", 0) / 100.0)
            recs.append(
                {
                    "rank": rank,
                    "concept_id": int(action),
                    "policy": "rl",
                    "rl_score": round(score, 4),
                    "current_mastery": round(mastery, 4),
                    "expected_gain": round(expected_gain + behavioral_boost, 4),
                    "difficulty": "hard" if mastery < 0.4 else ("medium" if mastery < 0.7 else "easy"),
                    "explanation": (
                        f"RL picked this concept because mastery is {mastery:.2f} and "
                        "projected learning gain is high."
                    ),
                }
            )
        return recs

    def _difficulty_recommend(self, state: np.ndarray, behavior: dict, top_k: int) -> list[dict]:
        top_actions = np.argsort(state)[:top_k]
        recs = []
        for rank, action in enumerate(top_actions, start=1):
            mastery = float(state[action])
            recs.append(
                {
                    "rank": rank,
                    "concept_id": int(action),
                    "policy": "difficulty",
                    "rl_score": None,
                    "current_mastery": round(mastery, 4),
                    "expected_gain": round(max(0.0, 1.0 - mastery), 4),
                    "difficulty": "hard" if mastery < 0.4 else ("medium" if mastery < 0.7 else "easy"),
                    "explanation": "Difficulty baseline selected your weakest concept to reinforce fundamentals.",
                }
            )
        return recs

    def _random_recommend(self, state: np.ndarray, behavior: dict, top_k: int) -> list[dict]:
        sampled = np.random.choice(np.arange(settings.num_concepts), size=top_k, replace=False)
        recs = []
        for rank, action in enumerate(sampled, start=1):
            mastery = float(state[action])
            recs.append(
                {
                    "rank": rank,
                    "concept_id": int(action),
                    "policy": "random",
                    "rl_score": None,
                    "current_mastery": round(mastery, 4),
                    "expected_gain": round(max(0.0, 1.0 - mastery), 4),
                    "difficulty": "hard" if mastery < 0.4 else ("medium" if mastery < 0.7 else "easy"),
                    "explanation": "Random baseline explores concepts to avoid overfitting to one policy.",
                }
            )
        return recs

    def recommend(self, state: np.ndarray, behavior: dict, top_k: int, policy: str = "rl") -> list[dict]:
        top_k = max(1, min(top_k, settings.num_concepts))
        policy = (policy or "rl").lower()
        if policy == "difficulty":
            return self._difficulty_recommend(state, behavior, top_k)
        if policy == "random":
            return self._random_recommend(state, behavior, top_k)
        return self._rl_recommend(state, behavior, top_k)
