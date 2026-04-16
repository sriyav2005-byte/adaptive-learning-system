from datetime import datetime, timezone

import numpy as np
import torch
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.core.cache import state_cache
from src.core.config import settings
from src.db.database import Interaction, User
from src.models.cf import LearnerCollaborativeFiltering


class UserStateService:
    def __init__(self, dkt_model) -> None:
        self.dkt_model = dkt_model
        self.cf_model = LearnerCollaborativeFiltering(k_neighbors=5)
        self._profiles_signature = None
        self._profiles_cache = None

    def _mastery_from_interactions(self, interactions) -> np.ndarray:
        if not interactions:
            return np.zeros(settings.num_concepts, dtype=np.float32)

        seq = []
        for interaction in interactions:
            c_id = int(interaction.concept_id)
            corr = int(interaction.correctness)
            if 0 <= c_id < settings.num_concepts:
                seq.append((c_id, corr))

        if not seq:
            return np.zeros(settings.num_concepts, dtype=np.float32)

        max_len = 200
        seq = seq[-max_len:]
        x = np.zeros(max_len, dtype=np.int64)
        for i, (c_id, corr) in enumerate(seq):
            x[i] = c_id + corr * settings.num_concepts + 1

        x_t = torch.LongTensor(x).unsqueeze(0)
        with torch.no_grad():
            preds = self.dkt_model(x_t)

        latest_preds = preds[0, len(seq) - 1].numpy().astype(np.float32)
        return np.clip(latest_preds, 0.0, 1.0)

    def _temporal_features(self, interactions) -> dict:
        if not interactions:
            return {"events_24h": 0, "recent_accuracy": 0.0, "avg_gap_minutes": 0.0}

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        last_24h = [i for i in interactions if (now - i.timestamp).total_seconds() <= 86400]
        recent = interactions[-20:]
        acc = float(np.mean([int(i.correctness) for i in recent])) if recent else 0.0

        timestamps = [i.timestamp for i in interactions[-30:]]
        gaps = []
        for left, right in zip(timestamps, timestamps[1:]):
            gaps.append((right - left).total_seconds() / 60.0)
        avg_gap = float(np.mean(gaps)) if gaps else 0.0

        return {"events_24h": len(last_24h), "recent_accuracy": acc, "avg_gap_minutes": avg_gap}

    def compute_user_state(self, db: Session, user_id: int, force_refresh: bool = False) -> tuple[np.ndarray, dict]:
        cache_key = f"state:{user_id}"
        if not force_refresh and cache_key in state_cache:
            return state_cache[cache_key]

        user_interactions = (
            db.query(Interaction)
            .filter(Interaction.user_id == user_id)
            .order_by(Interaction.timestamp)
            .all()
        )
        dkt_mastery = self._mastery_from_interactions(user_interactions)

        signature = db.query(func.count(Interaction.id), func.max(Interaction.timestamp)).first()
        if self._profiles_cache is None or self._profiles_signature != signature:
            user_profiles = {}
            all_user_ids = [row[0] for row in db.query(User.id).all()]
            for uid in all_user_ids:
                interactions = (
                    db.query(Interaction)
                    .filter(Interaction.user_id == uid)
                    .order_by(Interaction.timestamp)
                    .all()
                )
                user_profiles[uid] = self._mastery_from_interactions(interactions)
            self._profiles_cache = user_profiles
            self._profiles_signature = signature
        else:
            user_profiles = self._profiles_cache

        self.cf_model.fit(user_profiles)
        enriched = self.cf_model.get_enriched_state(dkt_mastery, current_user_id=user_id, blend=0.7)
        state = np.clip(enriched, 0.0, 1.0)

        behavior = self._temporal_features(user_interactions)
        state_cache[cache_key] = (state, behavior)
        return state, behavior

    def invalidate_user_cache(self, user_id: int) -> None:
        state_cache.pop(f"state:{user_id}", None)
        self._profiles_signature = None
