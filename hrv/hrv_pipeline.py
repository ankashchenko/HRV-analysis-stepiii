"""Pipeline for heart rate variability (HRV) analysis.

Load RR intervals from input files and process each sample independently.
The pipeline filters the input data, calculates descriptive, spectral,
and frequency-domain HRV metrics, classifies the physiological state,
and generates plots for each sample.

Results from successfully processed samples are collected into a summary
CSV file. Errors encountered during individual sample analysis are reported
without interrupting the processing of subsequent samples.
"""

from pathlib import Path

from data_processing import IntervalProcessing
from metrics import obtain_descriptive_metrics, obtain_frequency_metrics, obtain_spectrum_metrics
from plots import make_plots
from write_output import (
    print_descriptive_metrics,
    print_filtration_results,
    print_frequency_metrics,
    print_spectrum_metrics,
    print_state,
    print_summary,
    show_file_path,
    type_error,
    write_summary,
)

INPUT_DIR = Path("./hrv/data")
OUTPUT_DIR = Path("./hrv/output")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = OUTPUT_DIR / "hrv_summary.csv"

samples = ["subject_01", "subject_02", "subject_03", "subject_04"]


def load_data(file_path: Path) -> list[float]:
    """Load intervals from a file."""
    with file_path.open("r") as input_file:
        return [float(value.strip()) for value in input_file]


def analysis(sample_id: str, file_path: Path) -> dict[str, str | float]:
    """Perform HRV analysis for a single sample.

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
    fourier_transform_results = IntervalProcessing.fourier_transform(
        fourier_axis["filtered_data_series"]
    )

    spectrum_mectrics = obtain_spectrum_metrics(filtered_data)
    print_spectrum_metrics(spectrum_mectrics)

    frequency_metrics = obtain_frequency_metrics(
        fourier_transform_results["fdata"], fourier_transform_results["frequency"], filtered_data
    )
    print_frequency_metrics(frequency_metrics)

    state = IntervalProcessing.state_classification(
        descriptive_metrics["sdnn"], spectrum_mectrics["stress_index"]
    )
    print_state(state)

    make_plots(
        descriptive_metrics, fourier_transform_results, fourier_axis, sample_id, filtered_data
    )

    return {
        "subject": sample_id,
        "mean": descriptive_metrics["mean"],
        "sdnn": descriptive_metrics["sdnn"],
        "rmssd": descriptive_metrics["rmssd"],
        "lf_hf": frequency_metrics["lf_hf"],
        "stress_index": spectrum_mectrics["stress_index"],
        "hurst": frequency_metrics["hurstindex"],
        "state": state,
    }


def main() -> None:
    """Iterate through samples, launch pipeline.

    Collect results and generate the summary report.
    """
    results = []

    for sample_id in samples:
        file_path = INPUT_DIR / f"{sample_id}.csv"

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
