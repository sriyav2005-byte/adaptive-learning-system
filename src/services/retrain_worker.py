import threading

from src.core.logging import log_event
from src.db.database import SessionLocal


class RetrainWorker:
    def __init__(self, training_service, model_registry_service, interval_seconds: int = 45) -> None:
        self.training_service = training_service
        self.model_registry_service = model_registry_service
        self.interval_seconds = interval_seconds
        self._thread = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        log_event("retrain_worker_started", {"interval_seconds": self.interval_seconds})

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)
        log_event("retrain_worker_stopped", {})

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            db = SessionLocal()
            try:
                self.training_service.run_one_queued_retrain(db, self.model_registry_service)
            except Exception as exc:
                log_event("retrain_worker_error", {"error": str(exc)})
            finally:
                db.close()
            self._stop_event.wait(self.interval_seconds)
