import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "EdNet Adaptive Learning API")
    secret_key: str = os.getenv("APP_SECRET_KEY", "dev-secret-change-me")
    algorithm: str = "HS256"
    access_token_expire_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    num_concepts: int = int(os.getenv("NUM_CONCEPTS", "10"))
    state_cache_ttl_seconds: int = int(os.getenv("STATE_CACHE_TTL_SECONDS", "300"))
    retrain_every_n_interactions: int = int(os.getenv("RETRAIN_EVERY_N_INTERACTIONS", "100"))
    model_dir: str = os.getenv("MODEL_DIR", "models_chk")
    log_dir: str = os.getenv("LOG_DIR", "logs")


settings = Settings()
