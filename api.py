"""Flask API for training, monitoring, A/B traffic, and request audit."""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, classification_report, recall_score
from sklearn.model_selection import train_test_split

from mlops_core import (
    AB_CHALLENGER_PERCENT, BASELINE, CURRENT, DATA_DIR, DRIFT_MEAN_SHIFT_STD,
    DRIFT_P_VALUE, FEATURES, LABEL, MODEL_DIR, MODEL_NAME, REPORT_DIR,
    CANDIDATE_TRAIN, STATUS_FILE, TEST_SET, calculate_drift, data_hash, ensure_dataset,
    read_status, write_status,
)

app = Flask(__name__)
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
REQUEST_LOG = REPORT_DIR / "requests.jsonl"
ACCESS_LOG = REPORT_DIR / "api_access.jsonl"
training_lock = threading.Lock()
ROUTING_LOCK = threading.Lock()
ROUTING_COUNTER = 0
MODEL_CACHE: dict[tuple[str, str], object] = {}
mlflow.set_tracking_uri(TRACKING_URI)


@app.after_request
def log_api_access(response):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "method": request.method, "path": request.path, "status_code": response.status_code}
    with ACCESS_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return response


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def client() -> MlflowClient:
    return MlflowClient(tracking_uri=TRACKING_URI)


def registry_version(alias: str) -> str | None:
    try:
        return str(client().get_model_version_by_alias(MODEL_NAME, alias).version)
    except Exception:
        return None


def detector() -> dict:
    current = ensure_dataset()
    current_hash = data_hash(current)
    status = read_status()
    if not BASELINE.exists():
        return {"drift_detected": True, "reason": "initial_model_required", "report": [], "data_hash": current_hash}
    if current_hash == status.get("last_processed_hash"):
        return {"drift_detected": False, "reason": "this_data_version_already_processed", "report": [], "data_hash": current_hash}
    baseline = pd.read_csv(BASELINE)
    report = calculate_drift(baseline, current)
    drift = any(row["drift"] for row in report)
    return {"drift_detected": drift, "reason": "threshold_exceeded" if drift else "within_threshold",
            "report": report, "data_hash": current_hash, "baseline_model_version": status.get("champion_version")}


def save_report(report: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "latest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def promote_alias(alias_from: str, alias_to: str) -> None:
    c = client()
    model_version = c.get_model_version_by_alias(MODEL_NAME, alias_from)
    c.set_registered_model_alias(MODEL_NAME, alias_to, str(model_version.version))


@app.get("/health")
def health():
    return jsonify({"ok": True, "service": "iris-trainer-api"})


@app.get("/data")
def get_data():
    frame = ensure_dataset()
    status = read_status()
    return jsonify({"columns": FEATURES + [LABEL], "rows": frame[FEATURES + [LABEL]].to_dict(orient="records"),
                    "baseline_exists": BASELINE.exists(), "status": status})


@app.post("/data/reset")
def reset_data():
    from sklearn.datasets import load_iris
    frame = load_iris(as_frame=True).frame
    frame.to_csv(CURRENT, index=False)
    return jsonify({"saved": len(frame), "data_hash": data_hash(frame)})


@app.post("/data")
def replace_data():
    body = request.get_json(force=True)
    frame = pd.DataFrame(body.get("rows", []), columns=FEATURES + [LABEL])
    if len(frame) < 12:
        return jsonify({"error": "Для обучения нужно минимум 12 строк."}), 400
    try:
        frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="raise")
        frame[LABEL] = pd.to_numeric(frame[LABEL], errors="raise").astype(int)
    except (ValueError, TypeError):
        return jsonify({"error": "Измерения и target должны быть числами."}), 400
    if not frame[LABEL].isin([0, 1, 2]).all() or frame[LABEL].nunique() < 2:
        return jsonify({"error": "target должен содержать минимум два класса из 0, 1, 2."}), 400
    frame.to_csv(CURRENT, index=False)
    return jsonify({"saved": len(frame), "data_hash": data_hash(frame)})


@app.post("/data/simulate")
def simulate_data():
    body = request.get_json(force=True)
    shifts = body.get("shifts_std")
    shift = float(body.get("shift_std", 2.5))
    seed = int(body.get("seed", 21))
    if shifts is None:
        shifts = {feature: shift for feature in FEATURES}
    if not isinstance(shifts, dict) or set(shifts) - set(FEATURES):
        return jsonify({"error": f"shifts_std должен быть объектом с именами признаков: {FEATURES}"}), 400
    try:
        shifts = {feature: float(shifts.get(feature, 0.0)) for feature in FEATURES}
    except (TypeError, ValueError):
        return jsonify({"error": "Сдвиги признаков должны быть числами от -8 до 8."}), 400
    if any(not -8 <= value <= 8 for value in shifts.values()):
        return jsonify({"error": "Каждый сдвиг должен быть между -8 и 8."}), 400
    from sklearn.datasets import load_iris
    frame = load_iris(as_frame=True).frame
    rng = np.random.default_rng(seed)
    for feature in FEATURES:
        frame[feature] = (frame[feature] + shifts[feature] * frame[feature].std()).clip(lower=0)
    frame[FEATURES] = frame[FEATURES] + rng.normal(0, 0.04, size=(len(frame), len(FEATURES)))
    frame.to_csv(CURRENT, index=False)
    return jsonify({"generated": len(frame), "shifts_std": shifts, "data_hash": data_hash(frame)})


@app.get("/monitor/drift")
def monitor_drift():
    drift_result = detector()
    status = read_status()
    monitoring = {**drift_result, "checked_at": now(), "thresholds": {
        "p_value": DRIFT_P_VALUE, "mean_shift_std": DRIFT_MEAN_SHIFT_STD}}
    status["latest_drift"] = monitoring
    write_status(status)
    save_report({**status, "latest_drift": monitoring})
    return jsonify(monitoring)


@app.post("/train")
def train_model():
    if not training_lock.acquire(blocking=False):
        return jsonify({"error": "Обучение уже выполняется."}), 409
    try:
        drift_result = detector()
        current = ensure_dataset()
        current_hash = data_hash(current)
        status = read_status()
        if not drift_result["drift_detected"]:
            return jsonify({"trained": False, "reason": drift_result["reason"], "drift": drift_result})

        from pycaret.classification import ClassificationExperiment

        x_train, x_test, y_train, y_test = train_test_split(
            current[FEATURES], current[LABEL], test_size=0.25, random_state=42, stratify=current[LABEL]
        )
        train_frame = x_train.copy()
        train_frame[LABEL] = y_train
        test_frame = x_test.copy()
        test_frame[LABEL] = y_test
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_frame.to_csv(CANDIDATE_TRAIN, index=False)
        test_frame.to_csv(TEST_SET, index=False)

        experiment_name = "iris-retraining"
        mlflow.set_experiment(experiment_name)
        experiment = ClassificationExperiment()
        with mlflow.start_run(run_name=f"iris-{now()}") as run:
            experiment.setup(data=train_frame, test_data=test_frame, target=LABEL, session_id=42,
                            fold=3, n_jobs=1, html=False, verbose=False, log_experiment=False,
                            preprocess=True)
            best = experiment.compare_models(sort="Accuracy", include=["lr", "dt", "rf", "knn", "nb"])
            comparison = experiment.pull()
            selected = comparison.iloc[0].to_dict()
            final_model = experiment.finalize_model(best)
            y_pred = final_model.predict(x_test)
            accuracy = float(accuracy_score(y_test, y_pred))
            recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
            metrics = {"accuracy": accuracy, "recall_macro": recall,
                       "precision_macro": float(__import__("sklearn.metrics", fromlist=["precision_score"]).precision_score(y_test, y_pred, average="macro", zero_division=0)),
                       "f1_macro": float(__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(y_test, y_pred, average="macro", zero_division=0))}
            for key, value in metrics.items():
                mlflow.log_metric(key, value)
            mlflow.log_text(comparison.to_csv(index=False), "compare_models_leaderboard.csv")
            for model_name, model_row in comparison.iterrows():
                slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(model_name)).strip("_")[:40]
                for metric_name in ("Accuracy", "Recall", "Precision", "F1"):
                    if metric_name in model_row and pd.notna(model_row[metric_name]):
                        mlflow.log_metric(f"cv_{slug}_{metric_name.lower()}", float(model_row[metric_name]))
            mlflow.log_params({"automl": "PyCaret ClassificationExperiment", "selection": "compare_models",
                               "algorithms": "lr,dt,rf,knn,nb", "session_id": 42,
                               "drift_p_threshold": DRIFT_P_VALUE,
                               "drift_effect_threshold_std": DRIFT_MEAN_SHIFT_STD,
                               "training_data_sha256": current_hash, "selected_cv_model": str(best)[:200]})
            mlflow.log_dict({"compare_models_best_row": selected,
                             "classification_report": classification_report(y_test, y_pred, output_dict=True),
                             "drift": drift_result}, "training_report.json")
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            existing = client().search_model_versions(f"name='{MODEL_NAME}'")
            local_version = len(existing) + 1
            experiment.save_model(final_model, str(MODEL_DIR / f"iris_v{local_version}"), verbose=False)
            mlflow.sklearn.log_model(final_model, artifact_path="model", registered_model_name=MODEL_NAME,
                                    input_example=x_test.head(3))
            c = client()
            versions = c.search_model_versions(f"name='{MODEL_NAME}'")
            created = max((v for v in versions if v.run_id == run.info.run_id), key=lambda v: int(v.version))
            model_version = str(created.version)
            first_model = registry_version("champion") is None
            if first_model:
                c.set_registered_model_alias(MODEL_NAME, "champion", model_version)
                c.set_model_version_tag(MODEL_NAME, model_version, "lifecycle_stage", "Production")
            else:
                previous_challenger = registry_version("challenger")
                if previous_challenger:
                    c.set_model_version_tag(MODEL_NAME, previous_challenger, "lifecycle_stage", "Archived")
                c.set_registered_model_alias(MODEL_NAME, "challenger", model_version)
                c.set_model_version_tag(MODEL_NAME, model_version, "lifecycle_stage", "Challenger")
            c.set_model_version_tag(MODEL_NAME, model_version, "accuracy", str(metrics["accuracy"]))
            c.set_model_version_tag(MODEL_NAME, model_version, "recall_macro", str(metrics["recall_macro"]))
            c.set_model_version_tag(MODEL_NAME, model_version, "training_data_sha256", current_hash)

        result = {"trained": True, "version": model_version,
                  "registry_alias": "champion" if first_model else "challenger",
                  "metrics": metrics, "drift": drift_result, "mlflow_run_id": run.info.run_id,
                  "model_uri": f"models:/{MODEL_NAME}/{model_version}", "trained_at": now()}
        status["last_processed_hash"] = current_hash
        status["last_candidate_version"] = model_version
        status["latest_ab"] = None
        status["last_training"] = result
        status.setdefault("training_runs", []).append(result)
        if first_model:
            train_frame.to_csv(BASELINE, index=False)
            status["champion_version"] = model_version
        write_status(status)
        save_report(status)
        return jsonify(result)
    except Exception as exc:
        app.logger.exception("Training failed")
        return jsonify({"error": str(exc)}), 500
    finally:
        training_lock.release()


def predict_and_log(features: dict, target=None, forced_alias: str | None = None,
                    request_id: str | None = None) -> dict:
    global ROUTING_COUNTER
    request_id = request_id or str(uuid.uuid4())
    alias = forced_alias
    if alias is None:
        with ROUTING_LOCK:
            slot = ROUTING_COUNTER % 100
            ROUTING_COUNTER += 1
        alias = "challenger" if slot < AB_CHALLENGER_PERCENT and registry_version("challenger") else "champion"
    version = registry_version(alias)
    if version is None:
        raise RuntimeError(f"В MLflow Registry ещё нет alias '{alias}'. Сначала обучите модель.")
    cache_key = (alias, version)
    if cache_key not in MODEL_CACHE:
        MODEL_CACHE[cache_key] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")
    model = MODEL_CACHE[cache_key]
    row = pd.DataFrame([{name: float(features[name]) for name in FEATURES}], columns=FEATURES)
    predicted = int(model.predict(row)[0])
    entry = {"timestamp": now(), "request_id": request_id, "model_alias": alias,
             "model_version": version, "features": row.iloc[0].to_dict(), "prediction": predicted,
             "target": int(target) if target is not None else None}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with REQUEST_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    status = read_status()
    status["prediction_count"] = int(status.get("prediction_count", 0)) + 1
    status.setdefault("routed_predictions", {"champion": 0, "challenger": 0})
    status["routed_predictions"][alias] = int(status["routed_predictions"].get(alias, 0)) + 1
    write_status(status)
    return entry


@app.post("/predict")
def predict():
    body = request.get_json(force=True)
    features = body.get("features", body)
    missing = [field for field in FEATURES if field not in features]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400
    try:
        result = predict_and_log(features, body.get("target"), request_id=body.get("request_id"))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    return jsonify(result)


@app.post("/ab/evaluate")
def evaluate_ab():
    champion_version, challenger_version = registry_version("champion"), registry_version("challenger")
    if not champion_version or not challenger_version:
        return jsonify({"error": "Для A/B нужны champion и challenger. Создайте новый дрейф и запустите переобучение."}), 409
    if not TEST_SET.exists():
        return jsonify({"error": "Нет holdout-выборки. Сначала запустите обучение."}), 409
    holdout = pd.read_csv(TEST_SET)
    x_test, y_test = holdout[FEATURES], holdout[LABEL]
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    challenger = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@challenger")
    champion_pred = champion.predict(x_test)
    challenger_pred = challenger.predict(x_test)
    def metrics(y, pred):
        return {"accuracy": float(accuracy_score(y, pred)),
                "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0))}
    champion_metrics, challenger_metrics = metrics(y_test, champion_pred), metrics(y_test, challenger_pred)
    route_preds, route_targets, route_names = [], [], []
    for index, (_, row) in enumerate(holdout.iterrows()):
        result = predict_and_log(row[FEATURES].to_dict(), target=int(row[LABEL]), request_id=f"ab-{uuid.uuid4()}-{index}")
        route_preds.append(result["prediction"])
        route_targets.append(int(row[LABEL]))
        route_names.append(result["model_alias"])
    route_counts = {"champion": route_names.count("champion"), "challenger": route_names.count("challenger")}
    report = {"created_at": now(), "champion_version": champion_version,
              "challenger_version": challenger_version, "sample_size": len(holdout),
              "champion": champion_metrics, "challenger": challenger_metrics,
              "delta": {key: challenger_metrics[key] - champion_metrics[key] for key in champion_metrics},
              "routed_traffic": {"split_percent": AB_CHALLENGER_PERCENT, "counts": route_counts,
                                 "accuracy": float(accuracy_score(route_targets, route_preds)),
                                 "recall_macro": float(recall_score(route_targets, route_preds, average="macro", zero_division=0))},
              "promotable": challenger_metrics["accuracy"] >= champion_metrics["accuracy"] and
                            challenger_metrics["recall_macro"] >= champion_metrics["recall_macro"]}
    c = client()
    mlflow.set_experiment("iris-retraining")
    with mlflow.start_run(run_name=f"ab-{now()}") as run:
        mlflow.log_params({"champion_version": champion_version, "challenger_version": challenger_version,
                           "ab_split_challenger_percent": AB_CHALLENGER_PERCENT, "evaluation_rows": len(holdout)})
        for key in ("accuracy", "recall_macro"):
            mlflow.log_metric(f"champion_{key}", champion_metrics[key])
            mlflow.log_metric(f"challenger_{key}", challenger_metrics[key])
            mlflow.log_metric(f"delta_{key}", report["delta"][key])
        mlflow.log_dict(report, "ab_report.json")
    report["mlflow_run_id"] = run.info.run_id
    report_file = REPORT_DIR / f"ab_{now().replace(':', '-')}.json"
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    status = read_status()
    status.setdefault("ab_reports", []).append(report)
    status["latest_ab"] = report
    save_report(status)
    write_status(status)
    return jsonify(report)


@app.post("/admin/promote")
def promote_challenger():
    status = read_status()
    report = status.get("latest_ab")
    if not report:
        return jsonify({"error": "Сначала запустите A/B оценку."}), 409
    if report.get("champion_version") != registry_version("champion") or report.get("challenger_version") != registry_version("challenger"):
        return jsonify({"error": "Registry versions changed after this A/B report. Run A/B evaluation again."}), 409
    if not report["promotable"]:
        return jsonify({"promoted": False, "reason": "Challenger не прошёл гейты accuracy и recall.", "report": report}), 409
    new_version = registry_version("challenger")
    old_version = registry_version("champion")
    c = client()
    c.set_model_version_tag(MODEL_NAME, new_version, "lifecycle_stage", "Production")
    if old_version:
        c.set_model_version_tag(MODEL_NAME, old_version, "lifecycle_stage", "Archived")
    c.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    c.delete_registered_model_alias(MODEL_NAME, "challenger")
    if not CANDIDATE_TRAIN.exists():
        return jsonify({"error": "Training data artifact for challenger is missing."}), 409
    pd.read_csv(CANDIDATE_TRAIN).to_csv(BASELINE, index=False)
    status["champion_version"] = new_version
    status["last_promotion"] = {"from": old_version, "to": new_version, "promoted_at": now(),
                                "accuracy": report["challenger"]["accuracy"], "recall_macro": report["challenger"]["recall_macro"]}
    save_report(status)
    write_status(status)
    return jsonify({"promoted": True, **status["last_promotion"]})


@app.get("/reports/latest")
def latest_report():
    status = read_status()
    champion_version = registry_version("champion")
    champion_metrics = None
    if champion_version:
        try:
            model_version = client().get_model_version(MODEL_NAME, champion_version)
            champion_metrics = {
                "accuracy": float(model_version.tags["accuracy"]) if "accuracy" in model_version.tags else None,
                "recall_macro": float(model_version.tags["recall_macro"]) if "recall_macro" in model_version.tags else None,
            }
        except Exception:
            pass
    status["champion_version"] = champion_version
    status["champion_metrics"] = champion_metrics
    return jsonify({**status, "request_log_path": str(REQUEST_LOG),
                    "mlflow_url": "http://localhost:5000", "airflow_url": "http://localhost:8080"})


@app.get("/reports/requests")
def request_log():
    if not REQUEST_LOG.exists():
        return jsonify({"rows": []})
    rows = []
    with REQUEST_LOG.open(encoding="utf-8") as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return jsonify({"rows": rows})


@app.get("/reports/access")
def access_log():
    if not ACCESS_LOG.exists():
        return jsonify({"rows": []})
    rows = []
    with ACCESS_LOG.open(encoding="utf-8") as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return jsonify({"rows": rows})
