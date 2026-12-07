import pandas as pd
import os
from typing import Dict

INPUT_DIR="./hrv/data"
report_columns=["subject", "mean", "sdnn",
                "rmssd", "stress_index",
                "lf_hf", "hurst", 'state']
samples = ['subject_01', 'subject_02', 'subject_03', 'subject_04']

from data_processing import IntervalProcessing
from metrics import obtain_descriptive_metrics, obtain_spectrum_metrics, obtain_frequency_metrics
from print_output import print_descriptive_metrics, print_frequency_metrics, print_spectrum_metrics

def load_data(file_path: str) -> list[float]:
    """Load intervals from a file."""
    with open(file_path, "r") as input_file:
        return [float(value.strip()) for value in input_file]


def analysis(sample_id: str, file_path: str) -> Dict:
    """
    Perform HRV analysis for a single sample.

    Args:
        sample_id: Unique sample identifier.
        file_path: Path to the file containing RR intervals.

    Returns:
        Dict: Sample ID and calculated HRV metrics.
    """

    raw_data = load_data(file_path)
    interval_loader = IntervalProcessing(raw_data)
    filtered_data = interval_loader.filter_input()

    descriptive_metrics = obtain_descriptive_metrics(filtered_data)
    print_descriptive_metrics(descriptive_metrics)

    time_axis, filtered_data_series = IntervalProcessing.generate_time_axis(filtered_data)
    fourier_transform_results = IntervalProcessing.fourier_transform(time_axis, filtered_data_series)

    spectrum_mectrics = obtain_spectrum_metrics(filtered_data)
    print(spectrum_mectrics)

    frequency_metrics = obtain_frequency_metrics(fourier_transform_results["fData"], fourier_transform_results["frequency"], filtered_data)
    print_frequency_metrics(frequency_metrics)

    state = IntervalProcessing.state_classification(descriptive_metrics["sdnn"], spectrum_mectrics["index_of_regulatory_strain"])
    
    return {
    "subject": sample_id,
    "mean": descriptive_metrics["mean"],
    "sdnn": descriptive_metrics["sdnn"],
    "rmssd": descriptive_metrics["rmssd"],
    "index_of_regulatory_strain": spectrum_mectrics["index_of_regulatory_strain"],
    "stress_index": frequency_metrics["stress_index"],
    "hurst": frequency_metrics["hurstIndex"],
    "state": state["state"]
    }


def write_summary(results: Dict) -> pd.DataFrame:
    summary = pd.DataFrame(results, columns=report_columns)
    summary.to_csv("output/hrv_summary.csv", index=False)
    return summary


def main():
    results = []

    for sample_id in samples:

        file_path=os.path.join(INPUT_DIR, f"{sample_id}.csv")
        print("=====", file_path, "=====")

        try:
            result = analysis(sample_id, file_path)
            results.append(result)
            
        except Exception as error:
            #print("Ошибка анализа:", error)
            continue

    summary = write_summary(results)
    
    print("=====  Сводка  =====")
    print(summary.to_string())


if __name__ == "__main__":
    main()