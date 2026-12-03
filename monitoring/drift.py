import numpy as np
import pandas as pd
import requests


PROMETHEUS_URL = "http://127.0.0.1:9090"

BUCKETS = [
    10, 25, 50, 100, 200,
    500, 1000, 10000, np.inf
]


def calculate_psi(reference, current):

    reference = np.maximum(reference, 0.0001)
    current = np.maximum(current, 0.0001)

    reference = reference / reference.sum()
    current = current / current.sum()

    return float(np.sum(
        (current - reference) *
        np.log(current / reference)
    ))


def get_reference_distribution():

    train = pd.read_csv(
        "data/processed/train.csv",
        keep_default_na=False
    )

    lengths = train["message"].str.strip().str.len()

    counts = np.histogram(
        lengths,
        bins=[
            -np.inf, 10.5, 25.5, 50.5,
            100.5, 200.5, 500.5,
            1000.5, 10000.5, np.inf
        ]
    )[0]

    return counts / counts.sum()


def get_current_distribution():

    query = (
        "sum by (le) "
        "(increase(spamguard_message_length_bucket[15m]))"
    )

    response = requests.get(
        PROMETHEUS_URL + "/api/v1/query",
        params={"query": query},
        timeout=10
    )

    response.raise_for_status()

    buckets = response.json()["data"]["result"]

    if not buckets:
        raise ValueError("No monitoring data available.")

    values = {
        float(item["metric"]["le"]):
        float(item["value"][1])
        for item in buckets
    }

    cumulative = np.array([
        values[limit] for limit in BUCKETS
    ])

    counts = np.maximum(
        np.diff(np.insert(cumulative, 0, 0)),
        0
    )

    total = counts.sum()

    if total < 100:
        raise ValueError(
            "At least 100 recent predictions are required."
        )

    return counts / total, total


def main():

    reference = get_reference_distribution()

    current, total = get_current_distribution()

    psi = calculate_psi(reference, current)

    print("\nSpamGuard Drift Report")
    print("------------------------------")
    print("Recent predictions:", round(total))
    print("PSI Score:", round(psi, 4))

    if psi < 0.1:
        print("Status: No significant drift")

    elif psi < 0.25:
        print("Status: Moderate drift")

    else:
        print("Status: Significant drift")
        print("Recommendation: Investigate incoming data")


if __name__ == "__main__":

    try:
        main()

    except ValueError as error:
        print(error)