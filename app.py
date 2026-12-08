"""REST API exposing the model's prediction (Atelier 4).

Start it from the project root:
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Interactive docs: http://127.0.0.1:8000/docs
"""

import os
from typing import Optional

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import PREPROCESSOR_PATH, load_model, load_preprocessor, predict_one

MODEL_PATH = "model.joblib"

# ---- Load the model ONCE, when the API starts (not on every request) ----
for path in (MODEL_PATH, PREPROCESSOR_PATH):
    if not os.path.exists(path):
        raise RuntimeError(
            f"{path} not found. Run 'python pipeline_prefect.py --flow train' "
            "from the project root first."
        )
model = load_model(MODEL_PATH)
preprocessor = load_preprocessor(PREPROCESSOR_PATH)

app = FastAPI(
    title="Career counseling prediction API",
    description="Predicts whether a student will seek career counseling "
    "(0 = no, 1 = yes).",
    version="1.0",
)


class Student(BaseModel):
    """The 28 features of one student, same names and types as in the CSV."""

    age: int
    gender: str
    degree_type: str
    stream: str
    year_of_study: int
    college_tier: str
    urban_or_rural: str
    daily_ai_tool_usage_hrs: float
    primary_ai_tools_used: Optional[str] = None
    uses_ai_for_assignments: str
    ai_replaces_own_thinking_score: int
    ai_dependency_score: int
    placement_anxiety_score: int
    fear_of_job_loss_to_ai: int
    career_clarity_score: int
    internship_experience: int
    weekly_job_application_count: int
    resume_confidence_score: int
    interview_anxiety_score: int
    daily_study_hours: float
    self_learning_hours_per_week: Optional[float] = None
    skill_development_courses_taken: int
    social_media_hrs_per_day: Optional[float] = None
    sleep_hours: Optional[float] = None
    stress_level: int
    burnout_score: int
    motivation_score: int
    overall_career_readiness_score: float


# A real student from the training data, pre-filled in /docs ("Try it out")
EXAMPLES = {
    "student": {
        "summary": "A student from the dataset",
        "value": preprocessor["example"],
    }
}


@app.get("/health")
def health():
    """Tell whether the service is up and the model is loaded."""
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/options")
def options():
    """Allowed values and realistic bounds of each feature (used by the web form).

    Text features: the values seen during training (the only ones the model knows).
    Numeric features: min / max of the dataset, train median as default value.
    """
    if "ranges" not in preprocessor:
        raise HTTPException(
            status_code=503,
            detail="Old preprocessor.joblib: run 'python pipeline_prefect.py "
            "--flow train' again",
        )
    categorical = {
        col: list(encoder.classes_) for col, encoder in preprocessor["encoders"].items()
    }
    numeric = {
        col: {
            "min": low,
            "max": high,
            "default": float(preprocessor["medians"][col]),
            "integer": Student.model_fields[col].annotation is int,
        }
        for col, (low, high) in preprocessor["ranges"].items()
    }
    return {"categorical": categorical, "numeric": numeric}


@app.post("/predict")
def predict_route(student: Student = Body(..., openapi_examples=EXAMPLES)):
    """Return the prediction for one student."""
    try:
        prediction, probability = predict_one(model, student.model_dump(), preprocessor)
    except ValueError as error:
        # e.g. a gender or stream value never seen during training
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}")

    return {
        "prediction": prediction,
        "meaning": "seeks career counseling" if prediction == 1 else "does not",
        "probability_seeks_counseling": round(probability, 4),
    }
