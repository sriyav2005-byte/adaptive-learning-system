import json
import logging
import os
from datetime import datetime, timezone

from src.core.config import settings


def setup_logging() -> None:
    os.makedirs(settings.log_dir, exist_ok=True)
    log_path = os.path.join(settings.log_dir, "app.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )


def log_event(event_type: str, payload: dict) -> None:
    logging.getLogger("ednet").info(
        json.dumps(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                **payload,
            },
            default=str,
        )
    )
