"""Shared Iris dataset, drift detector, and configuration helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.datasets import load_iris

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
LABEL = "target"
DATA_DIR = Path(os.getenv("IRIS_DATA_DIR", "data"))
MODEL_DIR = Path(os.getenv("IRIS_MODEL_DIR", "models"))
REPORT_DIR = Path(os.getenv("IRIS_REPORT_DIR", "reports"))
CURRENT = DATA_DIR / "current.csv"
BASELINE = DATA_DIR / "last_good_training.csv"
TEST_SET = DATA_DIR / "last_test_set.csv"
CANDIDATE_TRAIN = DATA_DIR / "last_candidate_training.csv"
STATUS_FILE = REPORT_DIR / "status.json"
DRIFT_P_VALUE = float(os.getenv("DRIFT_P_VALUE", "0.05"))
DRIFT_MEAN_SHIFT_STD = float(os.getenv("DRIFT_MEAN_SHIFT_STD", "0.5"))
AB_CHALLENGER_PERCENT = int(os.getenv("AB_CHALLENGER_PERCENT", "50"))
MODEL_NAME = "iris-classifier"


def ensure_directories() -> None:
    for path in (DATA_DIR, MODEL_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def ensure_dataset() -> pd.DataFrame:
    ensure_directories()
    if not CURRENT.exists():
        CURRENT.parent.mkdir(parents=True, exist_ok=True)
        load_iris(as_frame=True).frame.to_csv(CURRENT, index=False)
    return pd.read_csv(CURRENT)


def read_status() -> dict:
    ensure_directories()
    if STATUS_FILE.exists():
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    return {"training_runs": [], "ab_reports": [], "prediction_count": 0}


def write_status(status: dict) -> None:
    ensure_directories()
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def data_hash(frame: pd.DataFrame | None = None) -> str:
    if frame is None:
        ensure_dataset()
        raw = CURRENT.read_bytes()
    else:
        raw = frame.to_csv(index=False, float_format="%.10g").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def calculate_drift(reference: pd.DataFrame, current: pd.DataFrame) -> list[dict]:
    """KS+effect-size checks for features, chi-square for labeled class mix."""
    report = []
    for feature in FEATURES:
        ref = pd.to_numeric(reference[feature], errors="coerce").dropna()
        cur = pd.to_numeric(current[feature], errors="coerce").dropna()
        p_value = float(ks_2samp(ref, cur).pvalue)
        std = float(ref.std()) or 1.0
        mean_shift = abs(float(cur.mean() - ref.mean())) / std
        report.append({"column": feature, "test": "Kolmogorov-Smirnov", "p_value": p_value,
                       "effect_size": mean_shift, "threshold": DRIFT_MEAN_SHIFT_STD,
                       "drift": bool(p_value < DRIFT_P_VALUE and mean_shift > DRIFT_MEAN_SHIFT_STD)})
    classes = [0, 1, 2]
    expected = reference[LABEL].value_counts().reindex(classes, fill_value=0).to_numpy()
    observed = current[LABEL].value_counts().reindex(classes, fill_value=0).to_numpy()
    if expected.sum() and observed.sum():
        _, p_value, _, _ = chi2_contingency(np.vstack([expected, observed]))
        distance = float(np.abs(expected / expected.sum() - observed / observed.sum()).sum() / 2)
    else:
        p_value, distance = 1.0, 0.0
    report.append({"column": LABEL, "test": "chi-square", "p_value": float(p_value),
                   "effect_size": distance, "threshold": 0.0,
                   "drift": bool(p_value < DRIFT_P_VALUE)})
    return report
