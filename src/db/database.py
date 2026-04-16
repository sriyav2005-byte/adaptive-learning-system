from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ednet.db")

engine_args = {}
if DATABASE_URL.startswith("sqlite"):
    engine_args["connect_args"] = {"check_same_thread": False}
engine = create_engine(DATABASE_URL, **engine_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    full_name = Column(String)
    overall_mastery = Column(Float, default=0.0)
    sessions = Column(Integer, default=0)
    accuracy = Column(Float, default=0.0)
    rl_conf = Column(Float, default=0.0)
    role = Column(String, default="student", index=True)
    streak = Column(Integer, default=0)
    last_login_date = Column(DateTime, nullable=True)
    
class Interaction(Base):
    __tablename__ = "interactions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    concept_id = Column(Integer)
    item_id = Column(Integer)
    correctness = Column(Boolean)
    latency_ms = Column(Integer, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

class UserSession(Base):
    __tablename__ = "user_sessions"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    token_jti = Column(String, unique=True, index=True)
    expires_at = Column(DateTime, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String, index=True)
    version = Column(String, index=True)
    artifact_path = Column(String)
    metrics_json = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=False, index=True)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    model_version = Column(String, index=True)
    variant = Column(String, index=True)
    predictions_json = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class RewardLog(Base):
    __tablename__ = "reward_logs"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    prediction_id = Column(Integer, ForeignKey("prediction_logs.id"), index=True)
    reward = Column(Float)
    metadata_json = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class ExperimentAssignment(Base):
    __tablename__ = "experiment_assignments"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    experiment_name = Column(String, index=True)
    variant = Column(String, index=True)
    assigned_at = Column(DateTime, default=datetime.utcnow)


class TrainingRun(Base):
    __tablename__ = "training_runs"
    id = Column(Integer, primary_key=True, index=True)
    status = Column(String, index=True)
    trigger = Column(String, index=True)
    processed_interactions = Column(Integer, default=0)
    metrics_json = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)


class Course(Base):
    __tablename__ = "courses"
    id = Column(Integer, primary_key=True, index=True)
    course_code = Column(String, unique=True, index=True)
    title = Column(String, nullable=False)
    description = Column(String, default="")
    concept_id = Column(Integer, default=0)
    lecture_content = Column(String, default="")
    video_url = Column(String, default="")


class CourseEnrollment(Base):
    __tablename__ = "course_enrollments"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    course_id = Column(Integer, ForeignKey("courses.id"), index=True)
    status = Column(String, default="active")
    enrolled_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)


def _ensure_users_role_column() -> None:
    if not DATABASE_URL.startswith("sqlite"):
        return
    with engine.begin() as conn:
        columns = conn.execute(text("PRAGMA table_info(users)")).fetchall()
        existing = {row[1] for row in columns}
        if "role" not in existing:
            conn.execute(text("ALTER TABLE users ADD COLUMN role VARCHAR DEFAULT 'student'"))
            conn.execute(text("UPDATE users SET role = 'student' WHERE role IS NULL"))
        if "streak" not in existing:
            conn.execute(text("ALTER TABLE users ADD COLUMN streak INTEGER DEFAULT 0"))
        if "last_login_date" not in existing:
            conn.execute(text("ALTER TABLE users ADD COLUMN last_login_date DATETIME"))
        
        # Check course columns
        course_columns = conn.execute(text("PRAGMA table_info(courses)")).fetchall()
        c_existing = {row[1] for row in course_columns}
        if "lecture_content" not in c_existing:
            conn.execute(text("ALTER TABLE courses ADD COLUMN lecture_content TEXT DEFAULT ''"))
        if "video_url" not in c_existing:
            conn.execute(text("ALTER TABLE courses ADD COLUMN video_url TEXT DEFAULT ''"))


def _seed_courses() -> None:
    vtu_courses = [
        ("21MAT11", "Engineering Mathematics-I", "Calculus, algebra and vector foundations.", 0, "### Calculus & Vectors\nThis course covers Differential Calculus and Linear Algebra.", "https://www.youtube.com/embed/fPkZFEzZ68Q"),
        ("21PHY12", "Engineering Physics", "Core applied physics for first year VTU curriculum.", 1, "### Quantum & Optoelectronics\nExploration of quantum mechanics and lasers.", "https://www.youtube.com/embed/q_mYToXNia8"),
        ("21CS13", "Problem Solving Through C", "Programming basics and problem decomposition.", 2, "### C Programming Basics\nLearn procedural programming using the C language.", "https://www.youtube.com/embed/KJgsSFOSQv0"),
        ("21ELE14", "Basic Electronics", "Circuit analysis and electronic components.", 3, "### Semiconductor Physics\nFoundations of electronic devices.", "https://www.youtube.com/embed/S2pE8vG-M_Y"),
        ("21MAT21", "Engineering Mathematics-II", "Differential equations and transforms.", 4, "### Differential Equations\nPursue ODEs and Laplace transforms.", "https://www.youtube.com/embed/6o7b9yyhH7k"),
        ("21CS32", "Data Structures and Applications", "Linear/non-linear structures.", 5, "### Organizations of Data\nStructures for efficient data storage.", "https://www.youtube.com/embed/xLetJpcjHS0"),
        ("21CS33", "Analog and Digital Design", "Digital logic and design methodology.", 6, "### Digital Electronics\nDesigning hardware circuits.", "https://www.youtube.com/embed/y6Oljp06iNo"),
        ("21CS41", "Design and Analysis of Algorithms", "Greedy, DP, graph and optimization.", 7, "### Algorithmic Paradigms\nTechniques for solving complex problems.", "https://www.youtube.com/embed/09_LlHjoEiY"),
        ("21CS42", "Microcontrollers", "Embedded systems and instruction control.", 8, "### Embedded Systems\nArchitecture of processors.", "https://www.youtube.com/embed/m9Y6_RId82A"),
        ("21CS43", "Database Management Systems", "Relational modeling, SQL and transactions.", 9, "### Data Modeling\nReliable storage and querying.", "https://www.youtube.com/embed/HXV3zeQKqGY"),
        ("21CS51", "Automata Theory & Computability", "Formal languages and automata.", 2, "### Theory of Computation\nMathematical models of computation.", "https://www.youtube.com/embed/58N2N7zJ31Q"),
        ("21CS52", "Computer Networks", "OSI model, routing, and protocols.", 5, "### Networking Stack\nLayered architecture for transmission.", "https://www.youtube.com/embed/qiQR5rTSshw"),
        ("21CS53", "Machine Learning", "Supervised and unsupervised learning.", 7, "### Statistical Learning\nAlgorithms that improve through data.", "https://www.youtube.com/embed/6m6YmYmYmY0"),
        ("21CS54", "Artificial Intelligence", "Search algorithms and logic.", 8, "### Intelligent Agents\nTechniques for decision-making.", "https://www.youtube.com/embed/J7_S6_85o9c"),
        ("21CS61", "Software Engineering", "Agile methodologies and system design.", 9, "### Software Lifecycle\nEngineering principles for building software.", "https://www.youtube.com/embed/W6vO7eT9O_M"),
    ]
    with SessionLocal() as db:
        for code, title, description, concept_id, content, video in vtu_courses:
            exists = db.query(Course).filter(Course.course_code == code).first()
            if not exists:
                db.add(Course(course_code=code, title=title, description=description, concept_id=concept_id, lecture_content=content, video_url=video))
            else:
                if not exists.lecture_content:
                    exists.lecture_content = content
                if not exists.video_url:
                    exists.video_url = video
        db.commit()


_ensure_users_role_column()
_seed_courses()
