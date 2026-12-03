import json

from pathlib import Path


definitions = [

    (
        "Total Predictions",
        "stat",
        "sum(spamguard_predictions_total) or vector(0)"
    ),

    (
        "Spam Predictions",
        "stat",
        'sum(spamguard_predictions_total{prediction="spam"}) or vector(0)'
    ),

    (
        "Ham Predictions",
        "stat",
        'sum(spamguard_predictions_total{prediction="ham"}) or vector(0)'
    ),

    (
        "API Availability",
        "stat",
        'up{job="spamguard"}'
    ),

    (
        "Prediction Latency P95",
        "timeseries",
        "histogram_quantile(0.95, sum by (le) "
        "(rate(spamguard_prediction_duration_seconds_bucket[5m])))"
    ),

    (
        "Requests Per Second",
        "timeseries",
        'sum(rate(http_requests_total{handler="/predict"}[5m]))'
    ),

    (
        "Prediction Distribution",
        "piechart",
        "sum by (prediction) (spamguard_predictions_total)"
    ),

    (
        "HTTP Errors Per Second",
        "timeseries",
        'sum(rate(http_requests_total{status=~"4..|5.."}[5m]))'
    ),

    (
        "Average Message Length",
        "timeseries",
        "sum(rate(spamguard_message_length_sum[5m])) / "
        "sum(rate(spamguard_message_length_count[5m]))"
    ),

    (
        "Average Spam Probability",
        "timeseries",
        "sum(rate(spamguard_spam_probability_sum[5m])) / "
        "sum(rate(spamguard_spam_probability_count[5m]))"
    ),

    (
        "Deployed Model Version",
        "table",
        "spamguard_model_info"
    )
]


panels = []

for index, (title, panel_type, query) in enumerate(definitions):

    if index < 4:

        position = {
            "x": index * 6,
            "y": 0,
            "w": 6,
            "h": 4
        }

    else:

        position = {
            "x": ((index - 4) % 2) * 12,
            "y": 4 + ((index - 4) // 2) * 8,
            "w": 12,
            "h": 8
        }

    panels.append({

        "id": index + 1,

        "title": title,

        "type": panel_type,

        "datasource": {
            "type": "prometheus",
            "uid": "prometheus"
        },

        "targets": [
            {
                "expr": query,
                "refId": "A",
                "instant": panel_type != "timeseries"
            }
        ],

        "gridPos": position,

        "fieldConfig": {
            "defaults": {},
            "overrides": []
        }

    })


dashboard = {

    "uid": "spamguard-monitoring",

    "title": "SpamGuard Monitoring",

    "schemaVersion": 39,

    "refresh": "5s",

    "time": {
        "from": "now-15m",
        "to": "now"
    },

    "panels": panels

}


output = Path(
    "monitoring/grafana/dashboards/spamguard.json"
)

output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(json.dumps(dashboard, indent=4))

print("Grafana dashboard created successfully!")