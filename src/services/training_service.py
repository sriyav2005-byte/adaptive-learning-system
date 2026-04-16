import os
import threading
from datetime import datetime, timezone

import pandas as pd
import torch
import torch.nn as nn
from sqlalchemy import func

from src.core.config import settings
from src.core.logging import log_event
from src.db.database import Interaction, TrainingRun
from src.models.dkt import DKT
from src.data.preprocess import get_dataloader


class TrainingService:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def should_retrain(self, db) -> bool:
        interactions_count = db.query(func.count(Interaction.id)).scalar() or 0
        last = db.query(TrainingRun).order_by(TrainingRun.created_at.desc()).first()
        if last is None:
            return interactions_count >= settings.retrain_every_n_interactions
        return interactions_count - (last.processed_interactions or 0) >= settings.retrain_every_n_interactions

    def enqueue_retrain(self, db, trigger: str = "periodic") -> TrainingRun:
        interactions_count = db.query(func.count(Interaction.id)).scalar() or 0
        run = TrainingRun(
            status="queued",
            trigger=trigger,
            processed_interactions=interactions_count,
            metrics_json={},
            created_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        log_event("retrain_queued", {"run_id": run.id, "trigger": trigger, "processed_interactions": interactions_count})
        return run

    def run_one_queued_retrain(self, db, model_registry_service) -> TrainingRun | None:
        if not self._lock.acquire(blocking=False):
            return None
        try:
            run = db.query(TrainingRun).filter(TrainingRun.status == "queued").order_by(TrainingRun.created_at.asc()).first()
            if run is None:
                return None

            run.status = "running"
            db.commit()
            db.refresh(run)

            interactions = (
                db.query(Interaction)
                .order_by(Interaction.user_id.asc(), Interaction.timestamp.asc())
                .all()
            )
            if len(interactions) < 5:
                run.status = "skipped"
                run.metrics_json = {"reason": "not_enough_interactions", "interactions": len(interactions)}
                db.commit()
                return run

            df = pd.DataFrame(
                [
                    {
                        "user_id": row.user_id,
                        "concept_id": row.concept_id,
                        "timestamp": row.timestamp,
                        "correctness": int(row.correctness),
                    }
                    for row in interactions
                ]
            )
            dataloader = get_dataloader(
                batch_size=32,
                num_concepts=settings.num_concepts,
                max_seq_len=200,
                df=df,
            )

            dkt = DKT(num_concepts=settings.num_concepts)
            optimizer = torch.optim.Adam(dkt.parameters(), lr=1e-3)
            criterion = nn.BCELoss(reduction="none")
            epochs = 2
            last_loss = 0.0
            for _ in range(epochs):
                total_loss = 0.0
                batches = 0
                for x, target_ids, targets, mask in dataloader:
                    optimizer.zero_grad()
                    preds = dkt(x)
                    gathered_preds = preds.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
                    loss = criterion(gathered_preds, targets)
                    loss = (loss * mask).sum() / (mask.sum() + 1e-8)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.item())
                    batches += 1
                last_loss = total_loss / max(batches, 1)

            os.makedirs(settings.model_dir, exist_ok=True)
            artifact_path = os.path.join(settings.model_dir, "dkt.pth")
            torch.save(dkt.state_dict(), artifact_path)
            version = model_registry_service.register_version(
                db,
                model_name="dkt",
                artifact_path=artifact_path,
                metrics={"loss": round(last_loss, 6), "epochs": epochs, "samples": len(interactions)},
            )

            run.status = "completed"
            run.metrics_json = {"loss": round(last_loss, 6), "registered_version": version.version}
            db.commit()
            log_event("retrain_completed", {"run_id": run.id, "loss": round(last_loss, 6), "version": version.version})
            return run
        except Exception as exc:
            db.rollback()
            failed = db.query(TrainingRun).filter(TrainingRun.status == "running").order_by(TrainingRun.created_at.desc()).first()
            if failed:
                failed.status = "failed"
                failed.metrics_json = {"error": str(exc)}
                db.commit()
            log_event("retrain_failed", {"error": str(exc)})
            return None
        finally:
            self._lock.release()
