"""Interactive Iris drift and retraining demo."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

from pipeline import FEATURES, LABEL, MODEL_DIR, get_status, load_reference, run_pipeline, simulate_drift


st.set_page_config(page_title="Iris | мониторинг и переобучение", page_icon="🌱", layout="wide")
st.title("🌱 Iris: мониторинг дрейфа и переобучение")
st.caption("Локальная демонстрация полного цикла: данные → дрейф → решение → новая версия модели")

status = get_status()
ref = load_reference()
iris = load_iris(as_frame=True)
names = dict(enumerate(iris.target_names))

with st.sidebar:
    st.header("Сценарий дрейфа")
    st.write("Сдвигаем измерения лепестков в потоке новых данных.")
    shift = st.slider("Сдвиг признаков (× std)", 0.0, 4.0, 2.5, 0.25)
    if st.button("Сгенерировать новые данные", type="primary", use_container_width=True):
        count = simulate_drift(shift)
        st.session_state.notice = f"Создано {count} записей с коэффициентом сдвига {shift:.2f}×."
    st.divider()
    if st.button("Запустить проверку и переобучение", use_container_width=True):
        with st.spinner("Проверяем дрейф и обучаем модель при необходимости…"):
            st.session_state.result = run_pipeline()
        st.rerun()
    if st.button("Сбросить демо к исходным данным", use_container_width=True):
        from pipeline import reset_demo
        reset_demo()
        st.session_state.pop("result", None)
        st.rerun()

if notice := st.session_state.get("notice"):
    st.success(notice)
    del st.session_state.notice

status = get_status()
new_data = pd.read_csv(status["current_data"]) if Path(status["current_data"]).exists() else ref.copy()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Записей в потоке", len(new_data))
c2.metric("Дрейф", "Обнаружен" if status["drift_detected"] else "Не обнаружен", f"{status['drifted_features']}/{len(FEATURES)} признаков")
c3.metric("Текущая версия", status["model_version"] or "не обучена")
c4.metric("Последняя accuracy", f"{status['accuracy']:.3f}" if status["accuracy"] is not None else "—")

left, right = st.columns(2)
with left:
    st.subheader("Распределения признаков")
    feature = st.selectbox("Выберите признак", FEATURES, index=2)
    chart = pd.DataFrame({"Исходные данные": ref[feature], "Новые данные": new_data[feature]})
    st.line_chart(chart, height=270)
with right:
    st.subheader("Сводка проверки")
    rows = status["drift_report"]
    if rows:
        report = pd.DataFrame(rows)
        report["дрейф"] = report["drift"].map({True: "Да", False: "Нет"})
        st.dataframe(report.rename(columns={"feature": "Признак", "reference_mean": "Среднее (эталон)", "current_mean": "Среднее (поток)", "shift_std": "Сдвиг (std)", "p_value": "p-value", "дрейф": "Дрейф"}).round(4), hide_index=True, use_container_width=True)
    else:
        st.info("Нажмите «Запустить проверку и переобучение», чтобы рассчитать дрейф.")

st.subheader("История моделей")
history = status["model_history"]
if history:
    hist = pd.DataFrame(history).sort_values("version", ascending=False)
    st.dataframe(hist.rename(columns={"version": "Версия", "trained_at": "Время обучения", "accuracy": "Accuracy", "reason": "Причина"}).round(4), hide_index=True, use_container_width=True)
else:
    st.info("Модель ещё не обучалась. Проверка данных запустит первое обучение.")

with st.expander("Проверить предсказание модели"):
    if status["model_path"] and Path(status["model_path"]).exists():
        model = joblib.load(status["model_path"])
        values = [st.number_input(name, min_value=0.0, max_value=10.0, value=float(ref[name].median()), key=name) for name in FEATURES]
        if st.button("Предсказать вид ириса"):
            pred = model.predict(pd.DataFrame([values], columns=FEATURES))[0]
            st.success(f"Предсказание: **{names[int(pred)]}**")
    else:
        st.info("Сначала запустите проверку, чтобы обучить начальную модель.")

if result := st.session_state.get("result"):
    if result["retrained"]:
        st.success(f"Переобучение выполнено: версия {result['version']}, accuracy={result['accuracy']:.3f}.")
    else:
        st.info("Значимого дрейфа нет — переобучение не потребовалось.")
