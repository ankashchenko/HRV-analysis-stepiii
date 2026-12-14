"""Functions for writing txt and png outputs."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from constants import (
    DECIMAL_PLACES,
    MODE_AMPLITUDE_DP,
)
from models import (
    FilteringStats,
    FrequencyDomainMetrics,
    HistogramMetrics,
    NonlinearMetrics,
    PhysiologicalState,
    PipelineResult,
    TimeDomainMetrics,
)


def round_output_value(
    value: float,
    decimal_places: int = DECIMAL_PLACES,
) -> float:
    """Round a numeric value to the specified number of decimal places.

    Args:
        value: Value to round.
        decimal_places: Number of decimal places to retain.

    Returns:
        Rounded value.
    """
    return float(np.round(value, decimal_places))


def print_file_path(file_path: str | Path) -> None:
    """Prints filepath."""
    print("=====", file_path, "=====")


def print_filtration_results(filtering_stats: FilteringStats) -> None:
    """Print filtration statistics."""
    print("Прочитано интервалов: ", filtering_stats.original_length)
    print("Удалено выбросов: ", filtering_stats.removed_outliers)
    print("Удалено экстрасистол: ", filtering_stats.removed_extrasystoles)


def print_descriptive_metrics(descriptive_metrics: TimeDomainMetrics) -> None:
    """Prints descriptive metrics of the filtered data."""
    print("Среднее значение: ", round_output_value(descriptive_metrics.mean))
    print("Среднеквадратическое отклонение SDNN: ", round_output_value(descriptive_metrics.sdnn))
    print("Коэффициент вариации: ", round_output_value(descriptive_metrics.cv), "%")
    print(
        "Среднеквадратическая разностная характеристика RMSSD: ",
        round_output_value(descriptive_metrics.rmssd),
    )


def print_frequency_metrics(
    frequency_metrics: FrequencyDomainMetrics, nonlinear_metrics: NonlinearMetrics
) -> None:
    """Prints frequency metrics."""
    print(round_output_value(frequency_metrics.all_frequencies))
    print("Высокочастотный диапазон: ", round_output_value(frequency_metrics.hf_all))
    print("Низкочастотный диапазон: ", round_output_value(frequency_metrics.lf_all))
    print("Очень низкочастотный диапазон: ", round_output_value(frequency_metrics.vlf_all))
    print("Ультра низкочастотный компонент: ", round_output_value(frequency_metrics.ulf_all))
    print("Индекс централизации: ", round_output_value(frequency_metrics.centralization_idx))
    print(
        "Индекс вагосимпатического взаимодействия: ",
        round_output_value(frequency_metrics.vagosympathetic_interaction_idx),
    )
    print(
        "Индекс активации подкорковых нервных центров: ",
        round_output_value(frequency_metrics.nc_activation_idx),
    )
    print("Индекс Херста: ", round_output_value(nonlinear_metrics.hurst_index))
    print("Показатель флуктуации a", round_output_value(nonlinear_metrics.dfa_fluctuation))


def print_state(state: PhysiologicalState) -> None:
    """Print the combined physiological state classification."""
    state_description = state.variability

    if state.regulation is not None:
        state_description += f", {state.regulation}"

    print(f"Состояние:  {state_description}")


def print_histogram_metrics(histogram_metrics: HistogramMetrics) -> None:
    """Prints histogram_metrics."""
    print(
        "Амплитуда моды: ",
        round_output_value(histogram_metrics.mode_amplitude, MODE_AMPLITUDE_DP),
    )
    print("Мода: ", round_output_value(histogram_metrics.reference_mode))
    print("Вариационный размах: ", round_output_value(histogram_metrics.variation_range))
    print(
        "Индекс напряжения регуляторных систем: ",
        round_output_value(histogram_metrics.stress_index),
    )


def write_summary(
    results: list[PipelineResult],
    summary_path: str | Path,
) -> pd.DataFrame:
    """Writes final report."""
    report_columns = [
        "subject",
        "mean",
        "sdnn",
        "rmssd",
        "stress_index",
        "lf_hf",
        "hurst_index",
        "state",
    ]
    summary = pd.DataFrame([asdict(result) for result in results], columns=report_columns)
    summary.to_csv(summary_path, index=False)
    return summary


def print_summary(summary: pd.DataFrame) -> None:
    """Prints summary."""
    print("=====  Сводка  =====")
    print(summary.to_string())


def print_error(error: Exception) -> None:
    """Print a readable error message."""
    if isinstance(error, FileNotFoundError):
        print(f"Файл не найден: {error.filename}")
    else:
        print(f"Ошибка анализа: {error}")
