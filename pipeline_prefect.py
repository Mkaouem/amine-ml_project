"""Prefect pipeline for the ML project (Ateliers 3, 4 and 4 bis).

Usage:
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (or: --flow entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api          (starts the FastAPI service)
    python pipeline_prefect.py --flow ui           (starts the Streamlit page)
"""

import argparse
import os

# subprocess only runs fixed dev-tool commands (no shell, no user input)
import subprocess  # nosec B404
import sys

from prefect import flow, task, get_run_logger

# The ML functions are called through main.py, as the workshop asks
# (main.py imports them from model_pipeline.py).
from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# Only these files are formatted / checked / scanned (keeps the steps fast)
PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "webhook.py",
    "app.py",
    "streamlit_app.py",
]
TEST_DIR = "tests"

# API server settings (Atelier 4).
# 0.0.0.0 = listen on every network interface, so the Windows browser can reach
# the API running inside WSL. Acceptable for local development only: on a
# shared network, use 127.0.0.1 or put the API behind a firewall / proxy.
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"

# Streamlit web page settings (Atelier 4 bis)
UI_PORT = "8501"


def run_command(command):
    """Run a command, log its output and return its exit code."""
    logger = get_run_logger()
    logger.info("Running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)  # nosec B603
    output = (result.stdout + result.stderr).strip()
    if output:
        logger.info(output)
    return result.returncode


# ---------------------------------------------------------------- code tasks
@task(name="Fetch project (git pull)")
def fetch_project():
    """Get the latest version of the project from the remote Git repository."""
    logger = get_run_logger()
    if not os.path.isdir(".git"):
        logger.warning(
            "Not a Git repository: clone the project first with "
            "'git clone <repo URL>', then run the pipeline from that folder"
        )
        return
    code = run_command(["git", "pull", "--ff-only"])
    if code != 0:
        logger.warning("git pull failed: continuing with the local version")


@task(name="Install dependencies", retries=1)
def install_dependencies():
    code = run_command(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )
    if code != 0:
        raise RuntimeError("pip install failed")


@task(name="Format code (black)")
def format_code():
    run_command([sys.executable, "-m", "black"] + PROJECT_FILES + [TEST_DIR])


@task(name="Code quality (flake8)")
def check_quality():
    code = run_command(
        [sys.executable, "-m", "flake8", "--max-line-length=88"] + PROJECT_FILES
    )
    if code != 0:
        get_run_logger().warning("flake8 found style issues (see log above)")
    return code == 0


@task(name="Code security (bandit)")
def check_security():
    code = run_command([sys.executable, "-m", "bandit", "-q"] + PROJECT_FILES)
    if code != 0:
        get_run_logger().warning("bandit reported security issues (see log above)")
    return code == 0


@task(name="Unit tests (pytest)")
def run_tests():
    code = run_command([sys.executable, "-m", "pytest", "-q", TEST_DIR])
    if code != 0:
        raise RuntimeError("Unit tests failed: pipeline stopped")


# ------------------------------------------------------------ data/model tasks
@task(name="Prepare data")
def prepare_data_task():
    return prepare_data()


@task(name="Train model")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Save model")
def save_model_task(model):
    save_model(model)


@task(name="Load model")
def load_model_task():
    return load_model()


@task(name="Evaluate model")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ------------------------------------------------------------------ API task
@task(name="Run API (uvicorn)")
def run_api():
    """Start the FastAPI server. It runs until stopped with Ctrl+C."""
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        API_HOST,
        "--port",
        API_PORT,
    ]
    get_run_logger().info("Starting API: http://127.0.0.1:%s/docs", API_PORT)
    # No capture: uvicorn's logs are shown live in the terminal
    subprocess.run(command, check=True)  # nosec B603


# ------------------------------------------------------------------- UI task
@task(name="Run web UI (streamlit)")
def run_ui():
    """Start the Streamlit page. It runs until stopped with Ctrl+C."""
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        UI_PORT,
        "--server.headless",
        "true",
    ]
    get_run_logger().info("Starting web UI: http://localhost:%s", UI_PORT)
    subprocess.run(command, check=True)  # nosec B603


# --------------------------------------------------------------------- flows
@flow(name="code", log_prints=True)
def code_flow():
    """Fetch the project, install dependencies, then format, lint, scan, test."""
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Prepare the data, train the model and save it."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Load the saved model and evaluate it on the test set."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, x_test, y_test)


@flow(name="all", log_prints=True)
def all_flow():
    """Code checks, then prepare -> train -> save -> evaluate."""
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    return evaluate_model_task(model, x_test, y_test)


@flow(name="api", log_prints=True)
def api_flow():
    """Start the prediction API (stays running until Ctrl+C)."""
    run_api()


@flow(name="ui", log_prints=True)
def ui_flow():
    """Start the Streamlit web page (stays running until Ctrl+C)."""
    run_ui()


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "api": api_flow,
    "ui": ui_flow,
}


def main():
    parser = argparse.ArgumentParser(description="Run a Prefect flow")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
