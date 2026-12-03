import requests
import random
import time

messages = [
    "Congratulations claim your free prize",
    "Your account has been suspended",
    "Claim your cash reward now",
    "You have won a free vacation",
    "Are you coming home tonight",
    "Can you send me the assignment",
    "See you tomorrow at work",
    "Let me know when you arrive"
]

for i in range(200):

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"message": random.choice(messages)},
        timeout=5
    )

    response.raise_for_status()

    print(i + 1, response.json())

    time.sleep(0.5)