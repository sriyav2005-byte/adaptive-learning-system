# EdNet Production-Style Adaptive Learning System

This refactor turns the project into a closed-loop ML engineering pipeline:

- Real-time interaction ingestion through FastAPI.
- Cached incremental user-state computation with DKT + collaborative enrichment.
- Online retraining triggers based on interaction thresholds.
- Prediction and reward logging for continual learning.
- Baseline-aware evaluation (`random`, `difficulty`, `rl`).
- A/B assignment support for recommendation experiments.
- Background retraining worker that executes queued online updates.
- Containerized deployment scaffold with PostgreSQL.

## Architecture

- `src/api`: schemas and endpoint routing.
- `src/services`: state updates, recommendation, monitoring, experimentation, retraining orchestration.
- `src/core`: config, cache, and logging setup.
- `src/db`: operational + ML telemetry database models.
- `src/eval`: DKT and policy evaluation with baseline comparison.

## Run

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

### Key APIs

- `POST /api/interactions`: append learner events into the closed-loop store.
- `POST /api/recommend`: serve policy-aware recommendations (A/B/C => RL/Difficulty/Random).
- `POST /api/reward`: capture delayed reward feedback.
- `GET /api/monitoring/metrics`: track prediction/reward health and variant mix.
- `GET /api/monitoring/health`: service and retraining queue status.

## Train/Evaluate

```bash
python train.py
python -m src.eval.evaluate
```

## Deploy

```bash
docker compose up --build
```
