import pandas as pd
import os
from typing import Dict

INPUT_DIR="./hrv/data"
OUTPUT_DIR="./hrv/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUMMARY_PATH = os.path.join(OUTPUT_DIR, "hrv_summary.csv")


samples = ['subject_01', 'subject_02', 'subject_03', 'subject_04']

from data_processing import IntervalProcessing
from metrics import (obtain_descriptive_metrics, 
                    obtain_spectrum_metrics, 
                    obtain_frequency_metrics)

from write_output import (show_file_path,
                          print_filtration_results,
                          print_descriptive_metrics, 
                          print_frequency_metrics, 
                          print_spectrum_metrics, 
                          print_summary,
                          print_state,
                          write_summary,
                          type_error)

from plots import make_plots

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
    show_file_path(file_path)

    raw_data = load_data(file_path)
    interval_loader = IntervalProcessing(raw_data)
    filtered_data, filtering_stats = interval_loader.filter_input()
    print_filtration_results(filtering_stats)

    descriptive_metrics = obtain_descriptive_metrics(filtered_data)
    print_descriptive_metrics(descriptive_metrics)

    fourier_axis = IntervalProcessing.generate_time_axis(filtered_data)
    fourier_transform_results = IntervalProcessing.fourier_transform(fourier_axis["filtered_data_series"])


    spectrum_mectrics = obtain_spectrum_metrics(filtered_data)
    print_spectrum_metrics(spectrum_mectrics)

    frequency_metrics = obtain_frequency_metrics(fourier_transform_results["fData"], fourier_transform_results["frequency"], filtered_data)
    print_frequency_metrics(frequency_metrics)

    state = IntervalProcessing.state_classification(descriptive_metrics["sdnn"], spectrum_mectrics["stress_index"])
    print_state(state)

    make_plots(descriptive_metrics,
               fourier_transform_results,
               fourier_axis,
               sample_id,
               filtered_data,
               OUTPUT_DIR
    )

    return {
    "subject": sample_id,
    "mean": descriptive_metrics["mean"],
    "sdnn": descriptive_metrics["sdnn"],
    "rmssd": descriptive_metrics["rmssd"],
    "lf_hf": frequency_metrics["lf_hf"],
    "stress_index": spectrum_mectrics["stress_index"],
    "hurst": frequency_metrics["hurstIndex"],
    "state": state
    }


def main():
    results = []

    for sample_id in samples:

        file_path=os.path.join(INPUT_DIR, f"{sample_id}.csv")
        
        try:
            result = analysis(sample_id, file_path)
            results.append(result)
            
        except Exception as error:
            type_error(error)
            continue

    summary = write_summary(results, SUMMARY_PATH)
    print_summary(summary)


if __name__ == "__main__":
    main()