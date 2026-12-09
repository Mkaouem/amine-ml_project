"""Schedule the Prefect flows (Atelier 3 - Step 5, Atelier 5 - Step 06).

Needs a running Prefect server (terminal 1: prefect server start).
This script is the "worker": keep it running so scheduled runs execute.
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    mlflow_flow,
    train_flow,
)

TIMEZONE = "Africa/Casablanca"

if __name__ == "__main__":
    # Full pipeline every day at 08:00 (tracked in MLflow)
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=CronSchedule(cron="0 8 * * *", timezone=TIMEZONE),
    )
    # Retrain every day at 02:00 (tracked in MLflow).
    # Hyperparameters can be changed per run:
    #   prefect deployment run 'train/ml-pipeline-train' -p n_estimators=300
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=CronSchedule(cron="0 2 * * *", timezone=TIMEZONE),
    )
    # Evaluate only when triggered manually (no schedule)
    evaluate_deployment = evaluate_flow.to_deployment(name="ml-pipeline-evaluate")

    # Started by the GitHub webhook on every push (webhook.py), or manually
    code_deployment = code_flow.to_deployment(name="ml-pipeline-code")

    # Atelier 5 - Step 06: start the MLflow server from Prefect, on demand:
    #   prefect deployment run 'mlflow/ml-pipeline-mlflow'
    # (the run stays "Running" as long as the server is up)
    mlflow_deployment = mlflow_flow.to_deployment(name="ml-pipeline-mlflow")

    serve(
        all_deployment,
        train_deployment,
        evaluate_deployment,
        code_deployment,
        mlflow_deployment,
    )
