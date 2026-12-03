import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri(
    "http://127.0.0.1:5002"
)

model = mlflow.sklearn.load_model(
    "models:/SpamGuardClassifier@champion"
)

print("Champion model loaded successfully!")

while True:

    message = input("\nEnter a message (or exit): ")

    if message.lower() == "exit":
        break

    if not message.strip():
        print("Please enter a valid message.")
        continue

    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]

    scores = dict(
        zip(model.classes_, probabilities)
    )

    print("Prediction:", prediction)
    print(f"Spam probability: {scores['spam']:.2%}")
    print(f"Ham probability: {scores['ham']:.2%}")