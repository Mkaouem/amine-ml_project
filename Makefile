# Atelier 5 - start / stop the MLflow Tracking Server with one command.
#   make mlflow        start the server in the background (logs in mlflow.log)
#   make mlflow-stop   stop it
# Recipe lines must start with a TAB, not spaces.

MLFLOW      = venv/bin/mlflow
MLFLOW_PORT = 5000

.PHONY: mlflow mlflow-stop

mlflow:
	nohup $(MLFLOW) server \
		--backend-store-uri sqlite:///mlflow.db \
		--host 0.0.0.0 --port $(MLFLOW_PORT) > mlflow.log 2>&1 &
	@echo "Waiting for MLflow..."
	@for i in $$(seq 1 60); do \
		curl -s http://127.0.0.1:$(MLFLOW_PORT)/health > /dev/null && break; \
		sleep 1; \
	done
	@curl -s http://127.0.0.1:$(MLFLOW_PORT)/health \
		&& echo "  -> MLflow is up: http://127.0.0.1:$(MLFLOW_PORT)" \
		|| echo "MLflow did not start: read mlflow.log"

mlflow-stop:
	-pkill -f "[m]lflow server"
	@echo "MLflow stopped"
