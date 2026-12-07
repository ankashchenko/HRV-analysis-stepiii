"""Functions for writing txt and png outputs."""

from pathlib import Path

import pandas as pd


def show_file_path(file_path: str | Path) -> None:
    """Prints filepath."""
    print("=====", file_path, "=====")


def print_filtration_results(filtering_stats: dict) -> None:
    """Print filtration statistics."""
    print("Прочитано интервалов: ", filtering_stats["original_length"])
    print("Удалено выбросов: ", filtering_stats["removed_outliers"])
    print("Удалено экстрасистол: ", filtering_stats["removed_extrasystoles"])


def print_descriptive_metrics(descriptive_metrics: dict) -> None:
    """Prints descriptive metrics of the filtered data."""
    print("Среднее значение: ", descriptive_metrics["mean"])
    print("Среднеквадратическое отклонение SDNN: ", descriptive_metrics["sdnn"])
    print("Коэффициент вариации: ", descriptive_metrics["cv"], "%")
    print("Среднеквадратическая разностная характеристика RMSSD: ", descriptive_metrics["rmssd"])


def print_frequency_metrics(frequency_metrics: dict) -> None:
    """Prints frequency metrics."""
    print(frequency_metrics["all_frequencies"])
    print("Высокочастотный диапазон: ", frequency_metrics["hf_all"])
    print("Низкочастотный диапазон: ", frequency_metrics["lf_all"])
    print("Очень низкочастотный диапазон: ", frequency_metrics["vlf_all"])
    print("Ультра низкочастотный компонент: ", frequency_metrics["ulf_all"])
    print("Индекс централизации: ", frequency_metrics["centralization_idx"])
    print(
        "Индекс вагосимпатического взаимодействия: ",
        frequency_metrics["vagosympathetic_intersaction_idx"],
    )
    print("Индекс активации подкорковых нервных центров: ", frequency_metrics["NC_activation_idx"])
    print("Индекс Херста: ", frequency_metrics["hurstindex"])
    print("Показатель флуктуации a", frequency_metrics["fluctuation"])


def print_state(state: str) -> None:
    """Prints defined state."""
    print("Состояние: ", state)


def print_spectrum_metrics(spectrum_metrics: dict) -> None:
    """Prints spectrum metrics."""
    print("Амплитуда моды: ", spectrum_metrics["mode_amplitude"])
    print("Мода: ", spectrum_metrics["mode"])
    print("Вариационный размах: ", spectrum_metrics["variation_range"])
    print("Индекс напряжения регуляторных систем: ", spectrum_metrics["stress_index"])


def write_summary(results: list[dict], summary_path: str | Path) -> pd.DataFrame:
    """Writes final report."""
    report_columns = ["subject", "mean", "sdnn", "rmssd", "stress_index", "lf_hf", "hurst", "state"]
    summary = pd.DataFrame(results, columns=report_columns)
    summary.to_csv(summary_path, index=False)
    return summary


def print_summary(summary: pd.DataFrame) -> None:
    """Prints summary."""
    print("=====  Сводка  =====")
    print(summary.to_string())


def type_error(error: Exception) -> None:
    """Print a readable error message."""
    if isinstance(error, FileNotFoundError):
        print(f"Файл не найден: {error.filename}")
    else:
        print(f"Ошибка анализа: {error}")
