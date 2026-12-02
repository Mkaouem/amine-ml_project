"""GitHub webhook receiver (Atelier 3 - ngrok + webhook).

Chain: git push -> GitHub webhook -> ngrok public URL -> THIS service (port 8001)
       -> Prefect server (starts a deployment) -> worker runs the flow.

Start it from the project root:
    uvicorn webhook:app --host 127.0.0.1 --port 8001
"""

import hashlib
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from prefect.client.orchestration import get_client

# Deployment started on each push (created by deploiement_prefect.py).
# Use "all/ml-pipeline-all" to also retrain and evaluate the model.
DEPLOYMENT_NAME = "code/ml-pipeline-code"

# Only pushes on this branch start the pipeline
BRANCH = "refs/heads/main"


def load_env_file(path=".env"):
    """Read KEY=VALUE lines from .env into the environment (secrets stay out of Git)."""
    if not os.path.exists(path):
        return
    with open(path) as env_file:
        for line in env_file:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


load_env_file()
WEBHOOK_SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
if not WEBHOOK_SECRET:
    raise RuntimeError(
        "GITHUB_WEBHOOK_SECRET is not set: copy .env.example to .env and fill it in"
    )

app = FastAPI(title="GitHub webhook receiver")


def signature_is_valid(body, signature_header):
    """Check that the request really comes from GitHub.

    GitHub signs the body with the shared secret (HMAC-SHA256) and sends the
    result in the X-Hub-Signature-256 header. We compute the same signature
    and compare both in constant time.
    """
    if not signature_header:
        return False
    expected = (
        "sha256=" + hmac.new(WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest()
    )
    return hmac.compare_digest(expected, signature_header)


@app.get("/health")
def health():
    return {"status": "ok", "deployment": DEPLOYMENT_NAME}


@app.post("/webhook")
async def github_webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str = Header(default=""),
):
    body = await request.body()

    # 1. Legitimate request? Otherwise: 403 Forbidden
    if not signature_is_valid(body, x_hub_signature_256):
        raise HTTPException(status_code=403, detail="Invalid signature")

    # 2. GitHub sends a "ping" when the webhook is created
    if x_github_event == "ping":
        return {"message": "pong"}

    # 3. Only pushes on the main branch start the pipeline
    if x_github_event != "push":
        return {"message": f"Event '{x_github_event}' ignored"}
    payload = await request.json()
    if payload.get("ref") != BRANCH:
        return {"message": f"Push on {payload.get('ref')} ignored"}

    # 4. Ask the Prefect server to start the deployment (the worker runs it)
    try:
        async with get_client() as client:
            deployment = await client.read_deployment_by_name(DEPLOYMENT_NAME)
            flow_run = await client.create_flow_run_from_deployment(deployment.id)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Could not start the Prefect deployment: {error}"
        )

    return {
        "message": "Pipeline started",
        "deployment": DEPLOYMENT_NAME,
        "flow_run": flow_run.name,
        "commit": payload.get("after"),
    }
