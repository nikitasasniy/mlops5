"""Data generation, drift checks, and versioned Iris model training."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
LABEL = "target"
REFERENCE = DATA_DIR / "reference.csv"
CURRENT = DATA_DIR / "current.csv"
STATE = MODEL_DIR / "state.json"


def load_reference() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    if not REFERENCE.exists():
        data = load_iris(as_frame=True).frame
        data.to_csv(REFERENCE, index=False)
    return pd.read_csv(REFERENCE)


def get_status() -> dict:
    ref = load_reference()
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
    else:
        state = {}
    report = state.get("drift_report", [])
    return {
        "current_data": str(CURRENT), "model_path": state.get("model_path"),
        "model_version": state.get("model_version"), "accuracy": state.get("accuracy"),
        "drift_report": report, "drifted_features": sum(r["drift"] for r in report),
        "drift_detected": any(r["drift"] for r in report),
        "model_history": state.get("model_history", []),
    }


def simulate_drift(shift_std: float, seed: int = 17) -> int:
    """Create a reproducible incoming batch with an adjustable feature shift."""
    ref = load_reference()
    rng = np.random.default_rng(seed)
    batch = ref.copy()
    for col in ("petal length (cm)", "petal width (cm)"):
        batch[col] = (batch[col] + shift_std * ref[col].std()).clip(lower=0)
    # Small noise makes the synthetic incoming batch look like fresh observations.
    batch[FEATURES] += rng.normal(0, 0.04, size=(len(batch), len(FEATURES)))
    batch.to_csv(CURRENT, index=False)
    return len(batch)


def check_drift(reference: pd.DataFrame, current: pd.DataFrame) -> list[dict]:
    report = []
    for feature in FEATURES:
        p_value = float(ks_2samp(reference[feature], current[feature]).pvalue)
        ref_std = float(reference[feature].std()) or 1.0
        shift = abs(float(current[feature].mean() - reference[feature].mean())) / ref_std
        report.append({"feature": feature, "reference_mean": float(reference[feature].mean()),
                       "current_mean": float(current[feature].mean()), "shift_std": shift,
                       "p_value": p_value, "drift": p_value < 0.05 and shift > 0.5})
    return report


def run_pipeline() -> dict:
    ref = load_reference()
    if not CURRENT.exists():
        CURRENT.write_bytes(REFERENCE.read_bytes())
    current = pd.read_csv(CURRENT)
    report = check_drift(ref, current)
    MODEL_DIR.mkdir(exist_ok=True)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    history = state.get("model_history", [])
    # Always train the first version. Subsequent versions are created only after detected drift.
    retrained = not history or any(row["drift"] for row in report)
    if retrained:
        version = len(history) + 1
        x_train, x_test, y_train, y_test = train_test_split(
            current[FEATURES], current[LABEL], test_size=0.25, random_state=42, stratify=current[LABEL]
        )
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
        model.fit(x_train, y_train)
        accuracy = float(accuracy_score(y_test, model.predict(x_test)))
        model_path = MODEL_DIR / f"iris_v{version}.joblib"
        joblib.dump(model, model_path)
        history.append({"version": version, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "accuracy": accuracy, "reason": "initial" if version == 1 else "data drift"})
        state.update(model_path=str(model_path), model_version=version, accuracy=accuracy)
    state.update(drift_report=report, model_history=history, checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"retrained": retrained, "version": state.get("model_version"), "accuracy": state.get("accuracy"), "drift_report": report}


def reset_demo() -> None:
    ref = load_reference()
    ref.to_csv(CURRENT, index=False)
    if STATE.exists():
        STATE.unlink()
    for path in MODEL_DIR.glob("iris_v*.joblib"):
        path.unlink()


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), ensure_ascii=False, indent=2))
