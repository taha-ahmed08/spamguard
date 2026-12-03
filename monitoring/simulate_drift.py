import requests
import time

message = "This is an unusually long text message. " * 100

for i in range(200):

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"message": message},
        timeout=5
    )

    response.raise_for_status()

    print("Drift message sent:", i + 1)

    time.sleep(0.2)