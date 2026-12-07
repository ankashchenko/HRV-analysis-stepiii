""" """

from typing import Dict
import pandas as pd

def show_file_path(file_path):
    print("=====", file_path, "=====")
    return


def print_filtration_results(filtering_stats: Dict) -> None:
    """ """
    print("Прочитано интервалов: ", filtering_stats["original_length"])
    print("Удалено выбросов: ", filtering_stats["removed_outliers"])
    print("Удалено экстрасистол: ", filtering_stats["removed_extrasystoles"])
    return


def print_descriptive_metrics(descriptive_metrics: Dict) -> None:
    """ 
    {"mean": mean, 
    "sdnn": sdnn, 
    "cv": cv,
    "rmssd": rmssd}
    """
    print("Среднее значение: ", descriptive_metrics["mean"])
    print("Среднеквадратическое отклонение SDNN: ", descriptive_metrics["sdnn"])
    print("Коэффициент вариации: ", descriptive_metrics["cv"], "%")
    print("Среднеквадратическая разностная характеристика RMSSD: ", descriptive_metrics["rmssd"])

    return


def print_frequency_metrics(frequency_metrics: Dict) -> None:
    """
        {"all": np.round(all, DECIMAL_PLACES),
        "hf_all": np.round(hf / all, DECIMAL_PLACES),
        "lf_all": np.round(lf / all, DECIMAL_PLACES),
        "vlf_all": np.round(vlf / all, DECIMAL_PLACES),
        "ulf_all":  np.round(ulf / all, DECIMAL_PLACES),
        "centralization_idx": np.round((vlf + lf) / hf, DECIMAL_PLACES),
        "vagosympathetic_intersaction_idx": np.round(lf / hf, DECIMAL_PLACES),
        "NC_activation_idx":  np.round(lf / vlf, DECIMAL_PLACES),
        "fluctuation": np.round(fluctuation, DECIMAL_PLACES),
        "stress_index": stress_index, 
        "hurstIndex": hurstIndex} 
        
    """
    print(frequency_metrics["all"])
    print("Высокочастотный диапазон: ", frequency_metrics["hf_all"])
    print("Низкочастотный диапазон: ", frequency_metrics["lf_all"])
    print("Очень низкочастотный диапазон: ", frequency_metrics["vlf_all"])
    print("Ультра низкочастотный компонент: ", frequency_metrics["ulf_all"])
    print("Индекс централизации: ", frequency_metrics["centralization_idx"])
    print("Индекс вагосимпатического взаимодействия: ", frequency_metrics["vagosympathetic_intersaction_idx"])
    print("Индекс активации подкорковых нервных центров: ", frequency_metrics["NC_activation_idx"])
    print("Индекс Херста: ", frequency_metrics["hurstIndex"])
    print("Показатель флуктуации a", frequency_metrics["fluctuation"])
    
    return


def print_state(state):
    """ """
    print("Состояние: ", state)
    return


def print_spectrum_metrics(spectrum_metrics: Dict) -> None:
    """ """
    print("Амплитуда моды: ", spectrum_metrics["mode_amplitude"])
    print("Мода: ", spectrum_metrics["mode"])
    print("Вариационный размах: ", spectrum_metrics["variation_range"])
    print("Индекс напряжения регуляторных систем: ", spectrum_metrics["stress_index"])
    return


def write_summary(results: Dict, summary_path: str) -> pd.DataFrame:
    """ """
    report_columns=["subject", "mean", "sdnn",
                    "rmssd", "stress_index",
                    "lf_hf", "hurst", 'state']
    summary = pd.DataFrame(results, columns=report_columns)
    summary.to_csv(summary_path, index=False)
    return summary


def print_summary(summary):
    """ """
    print("=====  Сводка  =====")
    print(summary.to_string())
    return


def type_error(error):
    print("Ошибка анализа:", error)
    return