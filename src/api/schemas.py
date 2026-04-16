from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    top_k: int = 3


class UserSignup(BaseModel):
    username: str
    password: str
    full_name: str = ""


class InteractionCreate(BaseModel):
    concept_id: int
    item_id: int
    correctness: bool
    latency_ms: int | None = None


class RewardCreate(BaseModel):
    prediction_id: int
    reward: float
    metadata: dict = Field(default_factory=dict)


class CourseEnrollCreate(BaseModel):
    course_id: int
