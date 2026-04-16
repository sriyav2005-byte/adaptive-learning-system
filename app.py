import os
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router, registry, training_service
from src.core.config import settings
from src.core.logging import log_event
from src.core.logging import setup_logging
from src.services.retrain_worker import RetrainWorker

setup_logging()
app = FastAPI(title=settings.app_name)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.include_router(router)


@app.get("/")
async def root():
    return RedirectResponse(url="/static/login.html")
retrain_worker = RetrainWorker(training_service=training_service, model_registry_service=registry, interval_seconds=45)


@app.on_event("startup")
async def startup_event():
    retrain_worker.start()
    log_event("app_started", {"app_name": settings.app_name})


@app.on_event("shutdown")
async def shutdown_event():
    retrain_worker.stop()
    log_event("app_stopped", {"app_name": settings.app_name})
