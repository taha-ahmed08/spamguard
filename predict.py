import joblib

model = joblib.load("models/spam_model.joblib")


def predict_message(message):

    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]

    scores = dict(
        zip(model.classes_, probabilities)
    )

    print("\nPrediction:", prediction)

    print(f"Spam probability: {scores['spam']:.2%}")

    print(f"Ham probability: {scores['ham']:.2%}")


while True:

    message = input("\nEnter a message (or exit): ")

    if message.lower() == "exit":
        break

    if not message.strip():
        print("Please enter a valid message.")
        continue

    predict_message(message)