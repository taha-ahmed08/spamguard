## Monitoring and Observability

SpamGuard integrates Prometheus and Grafana to monitor application health and machine learning inference.

### Prometheus

Collects application metrics every five seconds through the `/metrics` endpoint, including:

- Total predictions
- Spam and ham prediction counts
- Prediction latency
- Request throughput
- HTTP errors
- API availability
- Message length distribution
- Spam probability distribution
- Deployed model version

### Grafana

Provides an automatically provisioned monitoring dashboard for visualizing application and model metrics in real time.

### Data Drift Detection

Implements Population Stability Index (PSI) to compare incoming message-length distributions against the training dataset.

| PSI Score | Drift Status |
|---|---|
| Below 0.10 | No significant drift |
| 0.10 to below 0.25 | Moderate drift |
| 0.25 or above | Significant drift |

The system flags distribution changes that may require investigation or model retraining. Synthetic traffic is used to demonstrate drift detection.

Drift detection currently monitors message length and does not automatically trigger retraining or measure classification accuracy.

### Monitoring Services

Start the monitoring infrastructure:

```bash
docker compose -f docker-compose.monitoring.yml up -d
```

- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- API Metrics: http://localhost:8000/metrics

Generate test traffic:

```bash
python monitoring/generate_traffic.py
```

Run drift detection:

```bash
python monitoring/drift.py
```