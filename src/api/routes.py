import hashlib
import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.api.schemas import CourseEnrollCreate, InteractionCreate, RecommendRequest, RewardCreate, UserSignup
from src.core.config import settings
from src.core.logging import log_event
from src.db.database import Course, CourseEnrollment, Interaction, SessionLocal, TrainingRun, User, UserSession
from src.services.experiment_service import ExperimentService
from src.services.model_registry import ModelRegistryService
from src.services.monitoring_service import MonitoringService
from src.services.recommendation_service import RecommendationService
from src.services.state_service import UserStateService
from src.services.training_service import TrainingService


def _pbkdf2_hash(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def get_password_hash(password: str) -> str:
    return _pbkdf2_hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        salt_hex, digest_hex = hashed_password.split(":")
        actual = _pbkdf2_hash(plain_password, bytes.fromhex(salt_hex)).split(":")[1]
        return secrets.compare_digest(actual, digest_hex)
    except Exception:
        return False


def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)
    jti = secrets.token_urlsafe(18)
    to_encode.update({"exp": expire, "jti": jti})
    token = jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)
    return token, jti, expire


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/token")
router = APIRouter(prefix="/api", tags=["api"])

registry = ModelRegistryService()
dkt_model = registry.load_dkt()
dqn_model = registry.load_dqn()
state_service = UserStateService(dkt_model=dkt_model)
recommendation_service = RecommendationService(dqn_model=dqn_model)
experiment_service = ExperimentService()
monitoring_service = MonitoringService()
training_service = TrainingService()


def ensure_default_admin_user() -> None:
    username = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
    password = os.getenv("DEFAULT_ADMIN_PASSWORD", "admin123")
    with SessionLocal() as db:
        existing = db.query(User).filter(User.username == username).first()
        if existing:
            if existing.role != "admin":
                existing.role = "admin"
                db.commit()
            return
        db.add(
            User(
                username=username,
                hashed_password=get_password_hash(password),
                full_name="System Admin",
                role="admin",
            )
        )
        db.commit()


ensure_default_admin_user()


async def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
    )
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
        username = payload.get("sub")
        token_jti = payload.get("jti")
        if username is None or token_jti is None:
            raise credentials_exception
    except jwt.InvalidTokenError:
        raise credentials_exception

    user = db.query(User).filter(User.username == username).first()
    active_session = db.query(UserSession).filter(UserSession.token_jti == token_jti).first()
    
    if user is None or active_session is None:
        raise credentials_exception
        
    expires_at = active_session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
        
    if expires_at < datetime.now(timezone.utc):
        raise credentials_exception
        
    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return current_user


@router.post("/token")
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect login")

    # Update Streak
    now = datetime.now(timezone.utc).date()
    # Check if last_login_date is valid
    if user.last_login_date:
        last_date = user.last_login_date.date()
        if last_date == now - timedelta(days=1):
            user.streak = (user.streak or 0) + 1
        elif last_date < now - timedelta(days=1):
            user.streak = 1
    else:
        user.streak = 1
    user.last_login_date = datetime.now(timezone.utc)

    access_token, jti, expires_at = create_access_token(data={"sub": user.username})
    db.add(UserSession(user_id=user.id, token_jti=jti, expires_at=expires_at))
    db.commit()
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/logout")
async def logout(current_user: User = Depends(get_current_user), token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
        token_jti = payload.get("jti")
    except jwt.InvalidTokenError:
        token_jti = None
    if token_jti:
        db.query(UserSession).filter(UserSession.token_jti == token_jti, UserSession.user_id == current_user.id).delete()
        db.commit()
    return {"message": "Logged out"}


@router.post("/signup")
async def signup(user: UserSignup, db: Session = Depends(get_db)):
    if db.query(User).filter(User.username == user.username).first():
        raise HTTPException(status_code=400, detail="Username already registered")

    new_user = User(
        username=user.username,
        hashed_password=get_password_hash(user.password),
        full_name=user.full_name,
        role="student",
    )
    db.add(new_user)
    db.commit()
    return {"message": "User registered successfully"}


@router.get("/me")
async def me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "username": current_user.username,
        "full_name": current_user.full_name,
        "role": current_user.role,
    }


@router.post("/interactions")
async def record_interaction(payload: InteractionCreate, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not (0 <= payload.concept_id < settings.num_concepts):
        raise HTTPException(status_code=400, detail=f"concept_id must be in [0, {settings.num_concepts - 1}]")

    db.add(
        Interaction(
            user_id=current_user.id,
            concept_id=payload.concept_id,
            item_id=payload.item_id,
            correctness=payload.correctness,
            latency_ms=payload.latency_ms,
        )
    )
    db.commit()
    state_service.invalidate_user_cache(current_user.id)

    if training_service.should_retrain(db):
        training_service.enqueue_retrain(db, trigger="online_threshold")

    return {"message": "Interaction stored"}


@router.post("/recommend")
async def recommend(req: RecommendRequest, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    state, behavior = state_service.compute_user_state(db, current_user.id)
    variant = experiment_service.assign_variant(db, current_user.id)
    policy = experiment_service.variant_policy(variant)
    recommendations = recommendation_service.recommend(state, behavior, req.top_k, policy=policy)
    model_name = "dqn" if policy == "rl" else f"baseline_{policy}"
    version_model_name = "dqn" if policy == "rl" else "dkt"
    model_version = registry.get_active_version(db, model_name=version_model_name)

    prediction_id = monitoring_service.log_prediction(
        db,
        user_id=current_user.id,
        model_version=f"{model_name}:{model_version}",
        variant=variant,
        recommendations=recommendations,
    )
    log_event(
        "prediction_served",
        {"user_id": current_user.id, "prediction_id": prediction_id, "variant": variant, "policy": policy},
    )

    return {
        "prediction_id": prediction_id,
        "variant": variant,
        "policy": policy,
        "model_version": model_version,
        "recommendations": recommendations,
        "mastery_vector": state.tolist(),
        "behavior_signals": behavior,
    }


@router.post("/reward")
async def reward(payload: RewardCreate, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    monitoring_service.log_reward(
        db,
        user_id=current_user.id,
        prediction_id=payload.prediction_id,
        reward=payload.reward,
        metadata=payload.metadata,
    )
    log_event("reward_logged", {"user_id": current_user.id, "prediction_id": payload.prediction_id, "reward": payload.reward})
    return {"message": "Reward logged"}


@router.get("/init_state")
async def init_state(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    state, _ = state_service.compute_user_state(db, current_user.id)
    mastery_percentages = (state * 100).astype(int).tolist()

    interactions = db.query(Interaction).filter(Interaction.user_id == current_user.id).all()
    sessions = max(1, len(interactions) // 10)
    accuracy = int(100 * np.mean([int(i.correctness) for i in interactions])) if interactions else 0

    with np.errstate(all="ignore"):
        rl_conf = int(100 * (float(np.max(state)) - float(np.min(state)))) if len(state) else 0

    return {
        "username": current_user.username,
        "full_name": current_user.full_name,
        "role": current_user.role,
        "stats": {
            "streak": current_user.streak or 0,
            "overall": int(np.mean(mastery_percentages)) if mastery_percentages else 0,
            "sessions": sessions,
            "accuracy": accuracy,
            "rl_conf": max(0, min(100, rl_conf)),
            "concepts": {
                "algebra": mastery_percentages[0] if len(mastery_percentages) > 0 else 0,
                "calculus": mastery_percentages[1] if len(mastery_percentages) > 1 else 0,
                "statistics": mastery_percentages[2] if len(mastery_percentages) > 2 else 0,
                "geometry": mastery_percentages[3] if len(mastery_percentages) > 3 else 0,
                "trigonometry": mastery_percentages[4] if len(mastery_percentages) > 4 else 0,
                "probability": mastery_percentages[5] if len(mastery_percentages) > 5 else 0,
            },
        },
    }


@router.get("/activity")
async def activity_heatmap(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    interactions = (
        db.query(Interaction)
        .filter(Interaction.user_id == current_user.id)
        .order_by(Interaction.timestamp.desc())
        .all()
    )
    day_counts = {}
    for row in interactions:
        day_key = row.timestamp.date().isoformat()
        day_counts[day_key] = day_counts.get(day_key, 0) + 1

    today = datetime.now(timezone.utc).date()
    values = []
    for offset in range(48, -1, -1):
        day = today - timedelta(days=offset)
        values.append(day_counts.get(day.isoformat(), 0))

    max_count = max(values) if values else 1
    levels = [min(4, int(round((v / max_count) * 4))) if max_count > 0 else 0 for v in values]
    return {"levels": levels}


@router.get("/courses")
async def list_courses(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    state, _ = state_service.compute_user_state(db, current_user.id)
    enrolled_course_ids = {
        row.course_id
        for row in db.query(CourseEnrollment).filter(CourseEnrollment.user_id == current_user.id).all()
    }
    rows = db.query(Course).order_by(Course.course_code.asc()).all()
    enrolled_courses = db.query(Course.concept_id).filter(
        Course.id.in_(enrolled_course_ids)
    ).all()
    enrolled_concepts = {c[0] for c in enrolled_courses}

    courses = []
    for row in rows:
        concept_idx = max(0, min(settings.num_concepts - 1, row.concept_id))
        mastery = float(state[concept_idx]) if len(state) > concept_idx else 0.0
        
        # Recommended if it's the next concept ID to an enrolled one, or it's a foundational course if no enrollment
        is_recommended = False
        if not enrolled_course_ids:
            is_recommended = mastery < 0.65
        else:
            if (row.concept_id - 1) in enrolled_concepts and row.id not in enrolled_course_ids:
                is_recommended = True
            elif row.id not in enrolled_course_ids and mastery < 0.3:
                is_recommended = True

        courses.append(
            {
                "course_id": row.id,
                "course_code": row.course_code,
                "title": row.title,
                "description": row.description,
                "enrolled": row.id in enrolled_course_ids,
                "progress_pct": int(round(mastery * 100)),
                "recommended": is_recommended,
                "concept_id": row.concept_id,
            }
        )
    return {"courses": courses}


@router.post("/courses/enroll")
async def enroll_course(
    payload: CourseEnrollCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    course = db.query(Course).filter(Course.id == payload.course_id).first()
    if course is None:
        raise HTTPException(status_code=404, detail="Course not found")
    exists = (
        db.query(CourseEnrollment)
        .filter(CourseEnrollment.user_id == current_user.id, CourseEnrollment.course_id == course.id)
        .first()
    )
    if exists:
        return {"message": "Already enrolled"}

    db.add(CourseEnrollment(user_id=current_user.id, course_id=course.id, status="active"))
    db.commit()
    return {"message": "Enrollment successful", "course_code": course.course_code}


@router.get("/tests/{course_id}")
async def get_course_test(course_id: int, db: Session = Depends(get_db)):
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    
    # Subject-specific question bank
    test_bank = {
        "21MAT11": [
            {"id": 101, "question": "What is the rank of a 3x3 identity matrix?", "options": ["1", "2", "3", "0"], "answer_index": 2},
            {"id": 102, "question": "The gradient of a scalar field represents?", "options": ["Rate of change", "Direction of max increase", "Volume", "Area"], "answer_index": 1},
            {"id": 103, "question": "Find the Eigenvalues of a diagonal matrix.", "options": ["Sum of elements", "Product of elements", "The diagonal elements", "Zero"], "answer_index": 2}
        ],
        "21PHY12": [
            {"id": 201, "question": "Which principle is used in Optical Fibers?", "options": ["Refraction", "Total Internal Reflection", "Diffraction", "Scattering"], "answer_index": 1},
            {"id": 202, "question": "What is population inversion in Lasers?", "options": ["More atoms in ground state", "More atoms in excited state", "Equal atoms", "Zero atoms"], "answer_index": 1},
            {"id": 203, "question": "De-Broglie wavelength is inversely proportional to?", "options": ["Mass", "Velocity", "Momentum", "Energy"], "answer_index": 2}
        ],
        "21CS13": [
            {"id": 301, "question": "Which of these is a valid variable name in C?", "options": ["int", "123var", "_var_name", "var-name"], "answer_index": 2},
            {"id": 302, "question": "What is the size of an 'int' on a 32-bit system?", "options": ["1 byte", "2 bytes", "4 bytes", "8 bytes"], "answer_index": 2},
            {"id": 303, "question": "Which keyword is used to exit a loop in C?", "options": ["stop", "exit", "break", "return"], "answer_index": 2}
        ],
        "21ELE14": [
            {"id": 401, "question": "What is the majority carrier in P-type semiconductors?", "options": ["Electrons", "Holes", "Neutrons", "Ions"], "answer_index": 1},
            {"id": 402, "question": "An Ideal Op-Amp has?", "options": ["Zero gain", "Infinite input impedance", "Zero input impedance", "Infinite output impedance"], "answer_index": 1},
            {"id": 403, "question": "Which gate is called Universal Gate?", "options": ["AND", "OR", "NAND", "XOR"], "answer_index": 2}
        ],
        "21MAT21": [
            {"id": 501, "question": "What is the Laplace transform of '1'?", "options": ["s", "1/s", "s^2", "1/s^2"], "answer_index": 1},
            {"id": 502, "question": "Order of the differential equation d2y/dx2 + dy/dx = 0 is?", "options": ["1", "2", "3", "0"], "answer_index": 1},
            {"id": 503, "question": "Gamma(1) equals?", "options": ["0", "1", "0.5", "pi"], "answer_index": 1}
        ],
        "21CS32": [
            {"id": 601, "question": "Which data structure uses LIFO?", "options": ["Queue", "Stack", "List", "Tree"], "answer_index": 1},
            {"id": 602, "question": "Complexity of binary search is?", "options": ["O(n)", "O(log n)", "O(n^2)", "O(1)"], "answer_index": 1},
            {"id": 603, "question": "A tree with no cycles is called?", "options": ["Graph", "Forest", "Acyclic Graph", "Binary Tree"], "answer_index": 2}
        ],
        "21CS33": [
            {"id": 701, "question": "How many select lines are in an 8:1 Multiplexer?", "options": ["1", "2", "3", "8"], "answer_index": 2},
            {"id": 702, "question": "K-Map is used for?", "options": ["State reduction", "Logic minimization", "Circuit simulation", "Timing analysis"], "answer_index": 1},
            {"id": 703, "question": "Which flip-flop is called a Delay flip-flop?", "options": ["JK", "SR", "D", "T"], "answer_index": 2}
        ],
        "21CS41": [
            {"id": 801, "question": "Which paradigm does Merge Sort follow?", "options": ["Greedy", "Dynamic Programming", "Divide and Conquer", "Backtracking"], "answer_index": 2},
            {"id": 802, "question": "Knapsack problem is typically solved using?", "options": ["DFS", "BFS", "Dynamic Programming", "Sorting"], "answer_index": 2},
            {"id": 803, "question": "Dijkstra's algorithm finds?", "options": ["Longest path", "Shortest path", "Cycle", "MST"], "answer_index": 1}
        ],
        "21CS42": [
            {"id": 901, "question": "8051 Microcontroller is a?", "options": ["4-bit", "8-bit", "16-bit", "32-bit"], "answer_index": 1},
            {"id": 902, "question": "ARM stands for?", "options": ["Advanced RISC Machine", "Applied Robot Mech", "Alpha Ram Module", "None"], "answer_index": 0},
            {"id": 903, "question": "Which register is the Program Counter in ARM?", "options": ["R13", "R14", "R15", "R0"], "answer_index": 2}
        ],
        "21CS43": [
            {"id": 1001, "question": "Which normal form removes partial dependency?", "options": ["1NF", "2NF", "3NF", "BCNF"], "answer_index": 1},
            {"id": 1002, "question": "What is a Foreign Key?", "options": ["Primary key in another table", "Secondary key", "Unique key", "Candidate key"], "answer_index": 0},
            {"id": 1003, "question": "SQL stands for?", "options": ["Simple Query Language", "Structured Query Language", "Stable Query Logic", "System Query Link"], "answer_index": 1}
        ],
        "21CS51": [
            {"id": 1101, "question": "A language is regular if it is accepted by?", "options": ["PDA", "Turing Machine", "DFA", "LBA"], "answer_index": 2},
            {"id": 1102, "question": "Pumping Lemma is used for?", "options": ["Proving regularity", "Proving non-regularity", "Minimizing DFA", "Generating strings"], "answer_index": 1},
            {"id": 1103, "question": "Turing Test is related to?", "options": ["Memory", "Intelligence", "Connectivity", "Security"], "answer_index": 1}
        ],
        "21CS52": [
            {"id": 1201, "question": "Which layer is responsible for routing?", "options": ["Data Link", "Network", "Transport", "Session"], "answer_index": 1},
            {"id": 1202, "question": "What is the size of an IPv4 address?", "options": ["16 bits", "32 bits", "64 bits", "128 bits"], "answer_index": 1},
            {"id": 1203, "question": "HTTP stands for?", "options": ["HyperText Transfer Protocol", "High Transition Type", "Hyper Test Tool", "Hyper Transfer Text"], "answer_index": 0}
        ],
        "21CS53": [
            {"id": 1301, "question": "K-Means is what type of learning?", "options": ["Supervised", "Unsupervised", "Reinforcement", "Semi-supervised"], "answer_index": 1},
            {"id": 1302, "question": "Which of these is used for classification?", "options": ["Linear Regression", "Logistic Regression", "K-Means", "PCA"], "answer_index": 1},
            {"id": 1303, "question": "What does PCA do?", "options": ["Classification", "Clustering", "Dimensionality Reduction", "Regression"], "answer_index": 2}
        ],
        "21CS54": [
            {"id": 1401, "question": "A* Search uses what function?", "options": ["f(n) = g(n)", "f(n) = h(n)", "f(n) = g(n) + h(n)", "f(n) = g(n) - h(n)"], "answer_index": 2},
            {"id": 1402, "question": "Which search is optimal?", "options": ["BFS", "DFS", "UCS", "Greedy"], "answer_index": 2},
            {"id": 1403, "question": "Minimax algorithm is used in?", "options": ["Pathfinding", "Game playing", "Logic", "Planning"], "answer_index": 1}
        ],
        "21CS61": [
            {"id": 1501, "question": "What does Agile focus on?", "options": ["Documentation", "Processes", "Individual and interactions", "Tools"], "answer_index": 2},
            {"id": 1502, "question": "Waterfall model is?", "options": ["Iterative", "Sequential", "Evolutionary", "Spiral"], "answer_index": 1},
            {"id": 1503, "question": "Black box testing checks?", "options": ["Internal logic", "External behavior/Inputs", "Code coverage", "Pointers"], "answer_index": 1}
        ]
    }
    
    questions = test_bank.get(course.course_code, [
        {"id": 0, "question": f"Topic: {course.title}. Concept ID: {course.concept_id}. Please review reading material.", "options": ["A", "B", "C", "D"], "answer_index": 0}
    ])
    
    return {"course_id": course_id, "course_code": course.course_code, "topic": course.title, "questions": questions, "concept_id": course.concept_id}


@router.get("/lectures/{concept_id}")
async def get_lecture(concept_id: int, db: Session = Depends(get_db)):
    # Get the first course found for this concept_id to show a general lecture
    course = db.query(Course).filter(Course.concept_id == concept_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Lecture not found for this concept")
    return {
        "concept_id": concept_id,
        "title": course.title,
        "content": course.lecture_content or "No lecture content available for this concept yet.",
        "video_url": course.video_url
    }


@router.get("/courses/{course_id}/lecture")
async def get_course_lecture(course_id: int, db: Session = Depends(get_db)):
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    return {
        "course_id": course_id,
        "course_code": course.course_code,
        "title": course.title,
        "content": course.lecture_content or "No lecture content available for this course yet.",
        "video_url": course.video_url
    }




@router.get("/monitoring/health")
async def health(db: Session = Depends(get_db)):
    users = db.query(User).count()
    interactions = db.query(Interaction).count()
    queued_retraining = db.query(TrainingRun).filter(TrainingRun.status == "queued").count()
    return {
        "status": "ok",
        "users": users,
        "interactions": interactions,
        "queued_retraining_jobs": queued_retraining,
        "closed_loop": "enabled",
    }


@router.get("/monitoring/metrics")
async def monitoring_metrics(db: Session = Depends(get_db)):
    summary = monitoring_service.metrics_summary(db)
    return {"status": "ok", "summary": summary}


@router.get("/admin/dashboard")
async def admin_dashboard(admin_user: User = Depends(require_admin), db: Session = Depends(get_db)):
    total_students = db.query(func.count(User.id)).filter(User.role == "student").scalar() or 0
    total_admins = db.query(func.count(User.id)).filter(User.role == "admin").scalar() or 0
    total_courses = db.query(func.count(Course.id)).scalar() or 0
    total_enrollments = db.query(func.count(CourseEnrollment.id)).scalar() or 0
    recent_users = (
        db.query(User)
        .order_by(User.id.desc())
        .limit(8)
        .all()
    )
    return {
        "admin": admin_user.full_name or admin_user.username,
        "stats": {
            "students": int(total_students),
            "admins": int(total_admins),
            "courses": int(total_courses),
            "enrollments": int(total_enrollments),
            "interactions": int(db.query(func.count(Interaction.id)).scalar() or 0),
        },
        "recent_users": [
            {"username": u.username, "full_name": u.full_name, "role": u.role}
            for u in recent_users
        ],
    }
