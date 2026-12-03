from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    PredictionRequest,
    PredictionResponse
)

from api.model_loader import load_champion


@asynccontextmanager
async def lifespan(app: FastAPI):

    model, version = load_champion()

    app.state.model = model
    app.state.model_version = version

    yield


app = FastAPI(
    title="SpamGuard API",
    description="ML-powered SMS spam detection",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():

    return {
        "message": "Welcome to SpamGuard API"
    }


@app.get("/health")
def health(request: Request):

    return {
        "status": "healthy",
        "model_version": request.app.state.model_version
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    payload: PredictionRequest,
    request: Request
):

    message = payload.message.strip()

    if not message:

        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty."
        )

    model = request.app.state.model

    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]

    scores = dict(
        zip(model.classes_, probabilities)
    )

    return {
        "prediction": str(prediction),

        "spam_probability": float(scores["spam"]),

        "ham_probability": float(scores["ham"]),

        "model_version":
            request.app.state.model_version
    }