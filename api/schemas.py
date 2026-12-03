from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=10000
    )


class PredictionResponse(BaseModel):

    prediction: str
    spam_probability: float
    ham_probability: float
    model_version: str