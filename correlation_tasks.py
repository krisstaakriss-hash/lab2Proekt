"""Задачи второй части лабораторной: корреляционный анализ."""

#Латфуллин Вячеслав - задача 2
#Госсен Арсений - задача 1
#Горнак Виктория - проверяет обе задачи

from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Проанализируйте brainsize.txt.

    Разделите наблюдения по полу и для каждой группы вычислите корреляции
    признаков FSIQ, VIQ, PIQ, Weight, Height с MRI_Count методом Пирсона.
    В strongest_mri_feature верните название признака с наибольшим модулем
    корреляции с MRI_Count среди объединённых результатов двух групп.
    """
    frame = pd.read_csv(data.csv_path, sep="\t", na_values=["NA"])
    feature_names = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]

    men = frame[frame["Gender"].astype(str).str.strip().str.lower() == "male"]
    women = frame[frame["Gender"].astype(str).str.strip().str.lower() == "female"]

    def correlations(group: pd.DataFrame) -> dict[str, float]:
        return {
            feature: float(group[feature].corr(group["MRI_Count"], method="pearson"))
            for feature in feature_names
        }

    men_correlations = correlations(men)
    women_correlations = correlations(women)
    all_correlations = {
        **{("men", feature): value for feature, value in men_correlations.items()},
        **{("women", feature): value for feature, value in women_correlations.items()},
    }
    strongest_feature = max(
        all_correlations,
        key=lambda item: abs(all_correlations[item]) if pd.notna(all_correlations[item]) else float("-inf"),
    )[1]

    return BrainCorrelationSummary(
        men_count=int(len(men)),
        women_count=int(len(women)),
        women_mri_correlation=women_correlations,
        men_mri_correlation=men_correlations,
        strongest_mri_feature=strongest_feature,
    )


def plot_brain_correlations(data: BrainDataInput) -> None:
    """Показать scatter-графики признаков и тепловую карту корреляций."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    frame = pd.read_csv(data.csv_path, sep="\t", na_values=["NA"])
    features = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]

    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, feature in zip(axes.flat, features):
        sns.scatterplot(data=frame, x=feature, y="MRI_Count", hue="Gender", ax=axis)
        axis.set_title(f"{feature} и MRI_Count")
    axes.flat[-1].axis("off")
    figure.tight_layout()

    numeric_columns = features + ["MRI_Count"]
    correlations = frame[numeric_columns].corr(method="pearson")
    plt.figure(figsize=(9, 7))
    sns.heatmap(correlations, annot=True, cmap="coolwarm", center=0, vmin=-1, vmax=1)
    plt.title("Корреляции Пирсона признаков")
    plt.tight_layout()
    plt.show()
