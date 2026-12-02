"""Schedule the Prefect flows (Atelier 3 - Step 5).

Needs a running Prefect server (terminal 1: prefect server start).
This script is the "worker": keep it running so scheduled runs execute.
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_flow

TIMEZONE = "Africa/Casablanca"

if __name__ == "__main__":
    # Full pipeline every day at 08:00
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=CronSchedule(cron="0 8 * * *", timezone=TIMEZONE),
    )
    # Retrain every day at 02:00
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=CronSchedule(cron="0 2 * * *", timezone=TIMEZONE),
    )
    # Evaluate only when triggered manually (no schedule)
    evaluate_deployment = evaluate_flow.to_deployment(name="ml-pipeline-evaluate")

    # Started by the GitHub webhook on every push (webhook.py), or manually
    code_deployment = code_flow.to_deployment(name="ml-pipeline-code")

    serve(all_deployment, train_deployment, evaluate_deployment, code_deployment)
