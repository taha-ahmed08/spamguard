from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram, Info

from api.schemas import (
    PredictionRequest,
    PredictionResponse
)

from api.model_loader import load_champion


PREDICTIONS = Counter(
    "spamguard_predictions_total",
    "Total model predictions",
    ["prediction", "model_version"]
)

PREDICTION_LATENCY = Histogram(
    "spamguard_prediction_duration_seconds",
    "Model prediction duration"
)

MESSAGE_LENGTH = Histogram(
    "spamguard_message_length",
    "Incoming message length",
    buckets=[10, 25, 50, 100, 200, 500, 1000, 10000]
)

SPAM_PROBABILITY = Histogram(
    "spamguard_spam_probability",
    "Distribution of spam probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

MODEL_INFO = Info(
    "spamguard_model",
    "Currently deployed model"
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    model, version = load_champion()

    app.state.model = model
    app.state.model_version = version

    MODEL_INFO.info({
        "version": str(version)
    })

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
    version = request.app.state.model_version

    with PREDICTION_LATENCY.time():

        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]

    scores = dict(
        zip(model.classes_, probabilities)
    )

    PREDICTIONS.labels(
        prediction=str(prediction),
        model_version=str(version)
    ).inc()

    MESSAGE_LENGTH.observe(len(message))

    SPAM_PROBABILITY.observe(
        float(scores["spam"])
    )

    return {
        "prediction": str(prediction),
        "spam_probability": float(scores["spam"]),
        "ham_probability": float(scores["ham"]),
        "model_version": str(version)
    }


Instrumentator().instrument(app).expose(app)