# Duty ML — прогнозирование категории срока выполнения задач

Курсовая работа по прогнозированию срока выполнения дежурных задач в IT-компании.

## Структура

```
project/
├── train_improved.py          # Основной скрипт обучения модели
├── config.yaml                # Конфигурация ETL-пайплайна
├── requirements.txt
├── src/
│   └── etl/                   # ETL-пайплайн (загрузка, трансформация, метрики)
├── scripts/
│   └── capture_superset_screenshots.py   # Захват скриншотов дашборда
├── docker/
│   ├── docker-compose.yml     # Apache Superset + PostgreSQL + Redis
│   └── data/                  # SQL для инициализации таблицы задач
├── data/
│   └── processed/
│       └── full_tasks_v3.csv  # Обработанный датасет для обучения
└── docs/
    ├── coursework_main.tex    # Текст курсовой (LaTeX)
    ├── coursework_main.pdf    # Скомпилированная курсовая
    ├── refs.bib
    └── graphics/              # Скриншоты дашборда
```

## Запуск модели

```bash
pip install -r requirements.txt
python train_improved.py
```

Требуется `data/processed/full_tasks_v3.csv`. Скрипт выведет результаты в консоль с прогресс-барами.

**Результат:** Ensemble Accuracy 56.6%, Macro-F1 0.560 (baseline мажоритарного класса 37.3%).

## Запуск Superset (дашборд)

```bash
cd docker
docker compose up -d
```

Superset будет доступен на `http://localhost:8088` (admin / admin).

После запуска дашборда можно снять скриншоты:

```bash
python scripts/capture_superset_screenshots.py
```

## ETL-пайплайн

```bash
python -m src.etl.pipeline --tasks data/raw/tasks_with_fields.xlsx --ttm data/raw/Time_to_market_min.xlsx
```
