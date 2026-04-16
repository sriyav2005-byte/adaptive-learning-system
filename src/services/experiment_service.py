import hashlib

from src.db.database import ExperimentAssignment


class ExperimentService:
    def assign_variant(self, db, user_id: int, experiment_name: str = "reco_policy_v1") -> str:
        existing = (
            db.query(ExperimentAssignment)
            .filter(ExperimentAssignment.user_id == user_id, ExperimentAssignment.experiment_name == experiment_name)
            .first()
        )
        if existing:
            return existing.variant

        bucket = int(hashlib.sha256(f"{experiment_name}:{user_id}".encode("utf-8")).hexdigest(), 16) % 100
        if bucket < 34:
            variant = "A"
        elif bucket < 67:
            variant = "B"
        else:
            variant = "C"
        row = ExperimentAssignment(user_id=user_id, experiment_name=experiment_name, variant=variant)
        db.add(row)
        db.commit()
        return variant

    @staticmethod
    def variant_policy(variant: str) -> str:
        mapping = {"A": "rl", "B": "difficulty", "C": "random"}
        return mapping.get(variant, "rl")
