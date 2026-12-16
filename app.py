"""Streamlit control panel for the MLOps pipeline."""
from __future__ import annotations

import os
import json

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Iris MLOps pipeline", page_icon="🌼", layout="wide")
API = os.getenv("API_URL", "http://localhost:8000")
AIRFLOW = os.getenv("AIRFLOW_URL", "http://localhost:8080")
MLFLOW = os.getenv("MLFLOW_UI_URL", "http://localhost:5000")
DAG_ID = "iris_retraining_dag"


def get_json(path: str):
    response = requests.get(f"{API}{path}", timeout=20)
    response.raise_for_status()
    return response.json()


def post_json(path: str, payload=None):
    response = requests.post(f"{API}{path}", json=payload or {}, timeout=600)
    if not response.ok:
        raise RuntimeError(response.json().get("error", response.text))
    return response.json()


st.title("🌼 Iris MLOps: drift → Airflow → PyCaret → MLflow → Flask")
st.caption("Мониторинг качества данных, автоматическое переобучение, реестр моделей и A/B маршрутизация.")
if st.button("Обновить состояние пайплайна", key="refresh_pipeline"):
    st.rerun()

try:
    data_response = get_json("/data")
    report = get_json("/reports/latest")
except requests.RequestException as exc:
    st.error(f"API пока недоступен: {exc}. Проверьте `docker compose ps` и логи trainer-api.")
    st.stop()

current = pd.DataFrame(data_response["rows"], columns=data_response["columns"])
drift = report.get("latest_drift", {})
training = report.get("last_training", {})
latest_ab = report.get("latest_ab", {})
champion = report.get("champion_version", "—")
champion_metrics = report.get("champion_metrics") or {}
challenger = report.get("last_candidate_version", "—") if report.get("last_candidate_version") != champion else "—"

with st.sidebar:
    st.header("Сервисы")
    st.markdown(f"[Airflow UI :8080]({AIRFLOW})")
    st.markdown(f"[MLflow UI :5000]({MLFLOW})")
    st.markdown("[Flask API :8000](http://localhost:8000/health)")
    st.divider()
    st.subheader("Настройка дрейфа признаков")
    shifts = {
        feature: st.slider(feature, -5.0, 5.0, 0.0, 0.25, key=f"drift_{index}")
        for index, feature in enumerate([
            "sepal length (cm)", "sepal width (cm)",
            "petal length (cm)", "petal width (cm)",
        ])
    }
    if st.button("Сгенерировать drift", use_container_width=True):
        try:
            generated = post_json("/data/simulate", {"shifts_std": shifts})
            st.success(f"Создан новый набор: {generated['generated']} строк.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if st.button("Проверить drift сейчас", use_container_width=True):
        try:
            st.session_state.drift_now = get_json("/monitor/drift")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if st.button("Запустить Airflow DAG сейчас", type="primary", use_container_width=True):
        try:
            from requests.auth import HTTPBasicAuth
            auth = HTTPBasicAuth(os.getenv("AIRFLOW_USER", "airflow"), os.getenv("AIRFLOW_PASSWORD", "airflow"))
            trigger = requests.post(f"{AIRFLOW}/api/v1/dags/{DAG_ID}/dagRuns",
                                   auth=auth, json={"conf": {"source": "control-panel"}}, timeout=20)
            if trigger.status_code not in (200, 201):
                raise RuntimeError(f"Airflow API {trigger.status_code}: {trigger.text}")
            st.session_state.dag_run_id = trigger.json().get("dag_run_id")
            st.success(f"DAG запущен: {st.session_state.dag_run_id}")
        except Exception as exc:
            st.error(f"Не удалось запустить DAG: {exc}")

if st.session_state.get("dag_run_id"):
    st.info(f"Airflow run: `{st.session_state.dag_run_id}`. Состояние видно в Airflow UI.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Строк в потоке", len(current))
k2.metric("Drift", "Есть" if drift.get("drift_detected") else "Нет / не проверен",
          drift.get("reason", "ожидает проверки"))
k3.metric("Champion version", str(champion))
k4.metric("Текущая accuracy", f"{champion_metrics['accuracy']:.3f}" if champion_metrics.get("accuracy") is not None else "—")

tab_data, tab_monitor, tab_registry, tab_ab, tab_logs = st.tabs(
    ["Данные", "Drift и DAG", "Обучение / MLflow", "A/B тест", "Логи запросов"])

with tab_data:
    st.subheader("Редактор всех полей входящего Iris")
    st.caption("Редактируйте любое измерение и target (0=setosa, 1=versicolor, 2=virginica), добавляйте и удаляйте строки.")
    edited = st.data_editor(current, num_rows="dynamic", hide_index=True, use_container_width=True,
                            key="iris_editor", column_config={
                                "target": st.column_config.SelectboxColumn("target", options=[0, 1, 2], required=True)
                            })
    bsave, breset = st.columns(2)
    with bsave:
        if st.button("Сохранить отредактированный поток", type="primary"):
            try:
                rows = edited.to_dict(orient="records")
                result = post_json("/data", {"rows": rows})
                st.success(f"Сохранено {result['saved']} строк.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with breset:
        if st.button("Вернуть исходный Iris"):
            post_json("/data/reset")
            st.rerun()
    st.line_chart(edited[["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]])

with tab_monitor:
    st.subheader("Drift сравнивается с обучающими данными Champion")
    st.write(f"Порог: p-value < `{report.get('latest_drift', {}).get('thresholds', {}).get('p_value', 0.05)}` и сдвиг среднего > `{report.get('latest_drift', {}).get('thresholds', {}).get('mean_shift_std', 0.5)}` std; для target — chi-square.")
    if drift.get("report"):
        st.dataframe(pd.DataFrame(drift["report"]), hide_index=True, use_container_width=True)
    else:
        st.info("Нажмите «Проверить drift сейчас» или дождитесь периодического Airflow DAG.")
    st.markdown("Airflow sensor запускает `/train` **только** при отсутствии baseline (первичная модель) или превышении drift threshold.")
    if training:
        st.json({k: v for k, v in training.items() if k != "drift"})

with tab_registry:
    st.subheader("Состояние модели и бизнес-метрики")
    versions = report.get("training_runs", [])
    if versions:
        rows = [{"Версия": r.get("version"), "Alias": r.get("registry_alias"),
                 "Accuracy": r.get("metrics", {}).get("accuracy"),
                 "Macro recall": r.get("metrics", {}).get("recall_macro"),
                 "MLflow run": r.get("mlflow_run_id"), "Время": r.get("trained_at")} for r in versions]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Первая модель обучится при первом запуске DAG.")
    st.write("PyCaret автоматически выполняет setup → compare_models → save_model; метрики, параметры, отчёт и артефакты логируются в MLflow.")
    st.markdown(f"Откройте [MLflow experiments и Registry]({MLFLOW}). Registry alias `champion` — production, `challenger` — кандидат; теги версий содержат stage и метрики.")

with tab_ab:
    st.subheader("A/B-сравнение на одном holdout и потоковая маршрутизация Flask")
    st.write(f"Flask назначает challenger примерно `{os.getenv('AB_CHALLENGER_PERCENT', '50')}%` запросов. Каждый успешный запрос сохраняется с alias и версией модели.")
    ae, pm = st.columns(2)
    with ae:
        if st.button("Выполнить A/B тест", type="primary", use_container_width=True):
            try:
                st.session_state.ab_result = post_json("/ab/evaluate")
            except Exception as exc:
                st.error(str(exc))
    with pm:
        if st.button("Promote challenger в champion", use_container_width=True):
            try:
                promotion = post_json("/admin/promote")
                st.success(f"Promoted: {promotion['from']} → {promotion['to']}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    ab = st.session_state.get("ab_result", latest_ab)
    if ab:
        st.json(ab)
        if ab.get("promotable"):
            st.success("Challenger проходит бизнес-гейты: accuracy и macro recall не ниже champion.")
        elif "promotable" in ab:
            st.warning("Challenger не проходит оба бизнес-гейта; promotion API откажет.")
    st.caption("Тест оценивает обе версии на одинаковой holdout-выборке. Вызовы теста также проходят через Flask-роутер и попадают в request log.")
    with st.form("single_prediction"):
        st.markdown("**Проверить реальный запрос через Flask router**")
        f1, f2, f3, f4 = st.columns(4)
        values = {
            "sepal length (cm)": f1.number_input("sepal length", 0.0, 10.0, 5.1),
            "sepal width (cm)": f2.number_input("sepal width", 0.0, 10.0, 3.5),
            "petal length (cm)": f3.number_input("petal length", 0.0, 10.0, 1.4),
            "petal width (cm)": f4.number_input("petal width", 0.0, 10.0, 0.2),
        }
        actual = st.selectbox("Фактический класс (необязательно)", ["не указывать", 0, 1, 2])
        send_request = st.form_submit_button("Отправить Flask запрос")
    if send_request:
        try:
            payload = {"features": values}
            if actual != "не указывать":
                payload["target"] = actual
            st.json(post_json("/predict", payload))
        except Exception as exc:
            st.error(str(exc))

with tab_logs:
    st.subheader("Единый отчёт и журнал предсказаний")
    st.write(f"Запросов зарегистрировано: {report.get('prediction_count', 0)}")
    try:
        log_response = requests.get(f"{API}/reports/requests", timeout=20)
        if log_response.ok and log_response.json().get("rows"):
            st.dataframe(pd.DataFrame(log_response.json()["rows"][-100:]), use_container_width=True)
        else:
            st.info("Запросов пока нет. Выполните A/B оценку или отправьте запрос через Flask router.")
    except requests.RequestException as exc:
        st.warning(str(exc))
    st.download_button("Скачать единый JSON отчёт", data=json.dumps(report, ensure_ascii=False, indent=2),
                       file_name="iris_mlops_report.json", mime="application/json")
