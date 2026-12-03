from prometheus_client import Counter, Histogram, Info

PREDICTIONS = Counter(
    "spamguard_predictions_total",
    "Total predictions",
    ["prediction", "model_version"]
)

PREDICTION_LATENCY = Histogram(
    "spamguard_prediction_duration_seconds",
    "Prediction latency"
)

MESSAGE_LENGTH = Histogram(
    "spamguard_message_length",
    "Incoming message length",
    buckets=[10, 25, 50, 100, 200, 500, 1000, 10000]
)

SPAM_PROBABILITY = Histogram(
    "spamguard_spam_probability",
    "Spam probability distribution",
    buckets=[
        0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 1.0
    ]
)

MODEL_INFO = Info(
    "spamguard_model",
    "Currently deployed model"
)