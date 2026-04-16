from datetime import datetime, timezone

from sqlalchemy import func

from src.db.database import PredictionLog, RewardLog


class MonitoringService:
    def log_prediction(self, db, user_id: int, model_version: str, variant: str, recommendations: list[dict]) -> int:
        row = PredictionLog(
            user_id=user_id,
            model_version=model_version,
            variant=variant,
            predictions_json=recommendations,
            created_at=datetime.now(timezone.utc),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row.id

    def log_reward(self, db, user_id: int, prediction_id: int, reward: float, metadata: dict | None = None) -> None:
        row = RewardLog(
            user_id=user_id,
            prediction_id=prediction_id,
            reward=reward,
            metadata_json=metadata or {},
            created_at=datetime.now(timezone.utc),
        )
        db.add(row)
        db.commit()

    def metrics_summary(self, db) -> dict:
        total_predictions = db.query(func.count(PredictionLog.id)).scalar() or 0
        total_rewards = db.query(func.count(RewardLog.id)).scalar() or 0
        avg_reward = db.query(func.avg(RewardLog.reward)).scalar()
        avg_reward = float(avg_reward) if avg_reward is not None else 0.0

        by_variant_rows = (
            db.query(PredictionLog.variant, func.count(PredictionLog.id))
            .group_by(PredictionLog.variant)
            .all()
        )
        by_variant = {variant: int(count) for variant, count in by_variant_rows}
        return {
            "predictions": int(total_predictions),
            "reward_events": int(total_rewards),
            "coverage_ratio": float(total_rewards / total_predictions) if total_predictions else 0.0,
            "avg_reward": avg_reward,
            "variant_distribution": by_variant,
        }
