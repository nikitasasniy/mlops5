# Iris MLOps: drift → retraining → A/B → production

Полноценная локальная учебная MLOps-система. Она запускается на Windows через Docker Desktop, открывает несколько связанных web UI и использует Iris для воспроизводимой демонстрации дрейфа и переобучения.

## Сервисы

| Сервис | Назначение | Адрес |
|---|---|---|
| Streamlit | Редактирование всего датасета, генератор drift, управление DAG, A/B-отчёт | http://localhost:8501 |
| Airflow | Периодический sensor и DAG переобучения | http://localhost:8080 |
| MLflow | Experiments, параметры, метрики, artifacts и Model Registry | http://localhost:5000 |
| Flask | Drift/data API, PyCaret training, prediction router, request logs | http://localhost:8000/health |
| PostgreSQL | Airflow metadata и MLflow tracking/registry DB | внутренний Docker network |

Пользователь Airflow по умолчанию для локального показа: `airflow` / `airflow`.

## Запуск в Windows

Нужен Docker Desktop с Docker Compose v2. Airflow занимает память; выделите Docker Desktop хотя бы 4 GB, лучше 8 GB. В PowerShell из каталога проекта:

```powershell
Copy-Item .env.example .env
docker compose config
docker compose up --build -d
docker compose ps
```

Первый запуск скачает базовые образы и соберёт контейнер PyCaret, поэтому может занять несколько минут. Откройте Streamlit по адресу `http://localhost:8501`. Логи сервисов: `docker compose logs -f trainer-api airflow-scheduler`.

Остановить, сохранив данные и MLflow Registry:

```powershell
docker compose down
```

Полностью удалить локальные базы, версии моделей MLflow и результаты демо:

```powershell
docker compose down -v
```

Последняя команда удаляет Docker volumes с данными, это полный сброс демонстрации.

## Сценарий защиты

1. В Streamlit нажмите «Запустить Airflow DAG сейчас» (либо дождитесь планового запуска). Sensor увидит отсутствие baseline и создаст начальную модель.
2. Откройте MLflow UI: покажите run с PyCaret leaderboard, параметрами, accuracy, macro recall, отчётом и сохранённой моделью. В Registry будет alias `champion` и tag `lifecycle_stage=Production`.
3. В Streamlit измените ползунок drift, например на `2.5`, нажмите «Сгенерировать drift», затем «Запустить Airflow DAG сейчас». Либо отредактируйте значения **всех** столбцов и строк Iris в табе «Данные» и сохраните поток.
4. Откройте DAG `iris_retraining_dag` в Airflow: `drift_sensor` завершится успешно при превышении порога и только после этого запустит `retrain_and_register_candidate`. При дрейфе ниже порога sensor истекает по времени с состоянием skipped, retraining task не запускается.
5. Candidate будет обучен через PyCaret `setup → compare_models → save_model`, залогирован в MLflow и зарегистрирован с alias `challenger`. Baseline остаётся набором данных champion.
6. Нажмите «Выполнить A/B тест». Обе модели оцениваются на одной holdout-выборке; Flask также маршрутизирует им примеры и записывает для каждого запроса alias и version. Отчёт включает accuracy, macro recall, разности метрик, распределение маршрутов и решение business gates.
7. Если accuracy **и** macro recall challenger не ниже champion, нажмите promotion. Alias `champion` передвинется на новую версию, старая получит stage tag `Archived`, а данные challenger станут новой baseline для drift.
8. Отправьте одиночный запрос формы «Проверить реальный запрос через Flask router». Во вкладке логов будет версия модели, на которую запрос попал.
9. Скачайте единый JSON-отчёт в Streamlit или откройте `reports/latest_report.json` и `reports/requests.jsonl` на диске.

Чтобы заново показать полный путь, не удаляйте volumes, а в редакторе задайте новые данные/ползунок и запустите DAG. Первый запуск создаёт champion; следующий дрейф создаёт challenger.

## Точное соответствие чек-листу

- **Airflow sensor и порог:** `airflow/dags/iris_retraining_dag.py` опрашивает API. DAG training task зависит от PythonSensor; если sensor не обнаружил drift, task пропускается. Первичное обучение запускается при отсутствии baseline.
- **PyCaret без ручного выбора модели:** `ClassificationExperiment.setup`, `compare_models` для нескольких классификаторов и `save_model` вызываются внутри API; лучший кандидат выбирается автоматически.
- **MLflow experiments:** каждый training/A-B run содержит параметры, CV leaderboard, holdout accuracy/recall, classification report и model artifact.
- **MLflow Registry:** каждая модель версионируется; `champion`/`challenger` aliases и `lifecycle_stage` tags маркируют Production, Challenger и Archived. MLflow заменяет устаревающие стадии реестра aliases и version tags.
- **Flask traffic router:** `/predict` распределяет запросы между alias-версиями по настроенной доле и пишет features, prediction, target (если передан), alias/version, request id и timestamp в `reports/requests.jsonl`. Общий access log включает каждый API вызов.
- **Единый business report:** `reports/latest_report.json` содержит последние результаты drift, обучений, registry version, accuracy/recall и A/B; отдельный request log даёт аудит запросов. A/B promotion gate требует accuracy и macro recall не хуже champion.
- **Конфиги:** `.env.example` содержит пороги, долю A/B, пароль БД и доступ Airflow. `.env` не публикуется Git.
- **Code versioning и CI/CD:** Git-ready структура, GitHub Actions собирает Compose services; release workflow публикует образы в GHCR при tag `v*`.
- **Презентация/видео:** автономные слайды для показа лежат в `docs/presentation.html`; сценарий также находится в этом README.
- **Публичный репозиторий:** проект подготовлен к публикации, но для создания/загрузки публичного GitHub repo нужны доступ к GitHub и установленный Git CLI. Добавьте репозиторий в GitHub, затем выполните команды ниже; workflow сработает на push.

## GitHub и публикация

Создайте на GitHub пустой **public** repository, затем задайте remote и отправьте код:

```powershell
git init
git add .
git commit -m "Build end-to-end Iris MLOps pipeline"
git branch -M main
git remote add origin https://github.com/<ваш-логин>/<имя-репозитория>.git
git push -u origin main
```

CI проверит Compose-конфиг и соберёт все образы. Для CD создайте release tag: `git tag v1.0.0; git push origin v1.0.0`; GH Actions опубликует образы в GitHub Container Registry.

## API и конфигурация

- `GET /monitor/drift` — проверить данные относительно baseline текущего champion.
- `POST /train` — training endpoint, Airflow вызывает его только после sensor.
- `POST /predict` — `{ "features": {...}, "target": 0 }`; выборка версии делается Flask router.
- `POST /ab/evaluate` — сравнить aliases на одинаковом holdout.
- `POST /admin/promote` — применить business gate и продвинуть challenger.
- `GET /reports/latest`, `/reports/requests`, `/reports/access` — сводка и логи.

Пороги в `.env`: `DRIFT_P_VALUE=0.05`, `DRIFT_MEAN_SHIFT_STD=0.5`; числовой drift должен пройти одновременно KS p-value и effect-size. Для распределения Iris target применяется chi-square. A/B split задаётся `AB_CHALLENGER_PERCENT=50`.

Эта учебная конфигурация доступна только в локальной сети Docker и использует демонстрационные пароли. Перед сетевой публикацией сервиса смените секреты и настройте аутентификацию/HTTPS.
