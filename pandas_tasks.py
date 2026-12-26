"""Задачи первой части лабораторной: Pandas и Titanic."""

#Латфуллин Вячеслав - задача 2
#Госсен Арсений - задача 1
#Горнак Виктория - проверяет обе задачи

from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    """Выполните загрузку и анализ датасета Titanic.

    Нужно: посчитать пропуски, число пассажиров старше 30 лет, средний возраст
    и долю выживших по классам, а также пять наибольших тарифов по убыванию.
    """
    frame = pd.read_csv(data.csv_path)
    mean_ages = frame.groupby("Pclass")["Age"].mean()
    survival_rates = frame.groupby("Pclass")["Survived"].mean()

    return TitanicSummary(
        row_count=len(frame),
        missing_by_column={str(column): int(count) for column, count in frame.isna().sum().items()},
        adults_over_30_count=int((frame["Age"] > 30).sum()),
        mean_age_by_pclass={int(key): float(value) for key, value in mean_ages.items()},
        survival_rate_by_pclass={int(key): float(value) for key, value in survival_rates.items()},
        highest_fares=frame["Fare"].nlargest(5).astype(float).tolist(),
    )
