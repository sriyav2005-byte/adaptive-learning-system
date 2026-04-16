import os
from datetime import datetime, timezone

import torch

from src.core.config import settings
from src.db.database import ModelVersion
from src.models.dkt import DKT
from src.rl.agent import DQN


class ModelRegistryService:
    def __init__(self) -> None:
        os.makedirs(settings.model_dir, exist_ok=True)

    def load_dkt(self) -> DKT:
        model = DKT(num_concepts=settings.num_concepts)
        path = os.path.join(settings.model_dir, "dkt.pth")
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        return model

    def load_dqn(self) -> DQN:
        model = DQN(settings.num_concepts, settings.num_concepts)
        path = os.path.join(settings.model_dir, "dqn.pth")
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        return model

    def register_version(self, db, model_name: str, artifact_path: str, metrics: dict | None = None) -> ModelVersion:
        count = db.query(ModelVersion).filter(ModelVersion.model_name == model_name).count()
        version = f"v{count + 1}"
        row = ModelVersion(
            model_name=model_name,
            version=version,
            artifact_path=artifact_path,
            metrics_json=metrics or {},
            created_at=datetime.now(timezone.utc),
            is_active=True,
        )
        db.query(ModelVersion).filter(ModelVersion.model_name == model_name).update({"is_active": False})
        db.add(row)
        db.commit()
        db.refresh(row)
        return row

    def get_active_version(self, db, model_name: str) -> str:
        row = (
            db.query(ModelVersion)
            .filter(ModelVersion.model_name == model_name, ModelVersion.is_active.is_(True))
            .order_by(ModelVersion.created_at.desc())
            .first()
        )
        return row.version if row else "bootstrap"
