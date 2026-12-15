"""Poll the Iris API; training task runs only when the sensor sees drift."""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import requests
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor

API = os.getenv("TRAINER_API_URL", "http://trainer-api:8000")


def drift_is_present() -> bool:
    response = requests.get(f"{API}/monitor/drift", timeout=20)
    response.raise_for_status()
    return bool(response.json().get("drift_detected"))


def start_retraining() -> None:
    response = requests.post(f"{API}/train", json={}, timeout=600)
    response.raise_for_status()
    result = response.json()
    if not result.get("trained"):
        raise RuntimeError(f"Sensor passed but trainer did not train: {result}")
    print(f"Registered model version {result['version']} as {result['registry_alias']}")


with DAG(
    dag_id="iris_retraining_dag",
    description="Check feature and label drift; trigger PyCaret training only above configured thresholds.",
    start_date=datetime(2024, 1, 1),
    schedule=timedelta(minutes=5),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "mlops-course", "retries": 1, "retry_delay": timedelta(seconds=20)},
    tags=["iris", "drift", "retraining", "mlflow"],
) as dag:
    drift_sensor = PythonSensor(
        task_id="drift_sensor",
        python_callable=drift_is_present,
        mode="reschedule",
        poke_interval=10,
        timeout=50,
        soft_fail=True,
        do_xcom_push=True,
    )
    retrain = PythonOperator(task_id="retrain_and_register_candidate", python_callable=start_retraining)
    drift_sensor >> retrain
