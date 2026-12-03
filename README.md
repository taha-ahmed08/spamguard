# SpamGuard — End-to-End MLOps Pipeline

SpamGuard is an end-to-end machine learning operations project that classifies SMS messages as spam or legitimate using automated training, model versioning, testing, and deployment pipelines.

## Features

- Automated data cleaning, validation, and preprocessing
- Dataset version control using DVC
- TF-IDF feature extraction
- Naive Bayes and Logistic Regression classification
- Hyperparameter optimization using GridSearchCV
- Experiment tracking and model registration using MLflow
- Champion and candidate model management
- Automated model evaluation and quality gates
- REST API using FastAPI
- Automated testing using Pytest
- Docker containerization
- Jenkins CI/CD and continuous training pipelines
- Model promotion and rollback mechanisms

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Versioning | DVC |
| Experiment Tracking | MLflow |
| Model Serving | FastAPI, Uvicorn |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | Jenkins |
| Version Control | Git, GitHub |

## Architecture

```mermaid
flowchart TD
    A[Raw SMS Dataset] --> B[Data Cleaning and Validation]
    B --> C[Dataset Versioning - DVC]
    C --> D[Model Training]
    D --> E[MLflow Experiment Tracking]
    E --> F[Model Registry]
    F --> G[Candidate Evaluation]
    G --> H{Quality Gates}
    H -->|Pass| I[Promote Champion]
    H -->|Fail| J[Retain Existing Champion]
    I --> K[Dockerized FastAPI]
    J --> K
    K --> L[Deployment Verification]
    L -->|Failure| M[Model Rollback]
    M --> K
    N[GitHub] --> O[Jenkins CI/CD]
    O --> K
    N --> P[Jenkins Continuous Training]
    P --> C
```

## Dataset

The project uses the UCI SMS Spam Collection dataset.

- Dataset V1: Original cleaned and validated dataset.
- Dataset V2: Additional synthetic labeled messages used to demonstrate continuous training.

Training, validation, and test datasets are separated to reduce data leakage. Validation and test datasets remain unchanged during dataset updates.

## Model Performance

The current champion model achieved the following validation results:

| Metric | Score |
|---|---:|
| Accuracy | 98.84% |
| Precision | 97.83% |
| Recall | 92.78% |
| F1 Score | 95.24% |

## Automated Quality Gates

A candidate model must satisfy all the following requirements before promotion:

- F1 score greater than the current champion
- Precision of at least 90%
- Recall of at least 90%
- Accuracy of at least 95%

Candidates that fail any quality gate are rejected, preserving the existing champion.

## CI/CD Pipeline

1. Checkout source code from GitHub.
2. Build Docker image.
3. Execute automated API tests.
4. Deploy the API container.
5. Verify deployment health.

## Continuous Training Pipeline

1. Retrieve the versioned dataset using DVC.
2. Retrain classification models.
3. Record experiments in MLflow.
4. Register the best candidate.
5. Evaluate automated quality gates.
6. Promote approved candidates.
7. Restart and verify the deployed API.
8. Restore the previous champion if deployment verification fails.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/taha-ahmed08/spamguard.git
cd spamguard
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure a DVC remote containing the versioned