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

import matplotlib

matplotlib.use("Agg")

from data_processing import IntervalProcessing
from metrics import (
    obtain_frequency_domain_metrics,
    obtain_histogram_metrics,
    obtain_nonlinear_metrics,
    obtain_time_domain_metrics,
)
from models import PipelineResult, PlotData
from plots import make_plots
from write_output import (
    print_descriptive_metrics,
    print_error,
    print_file_path,
    print_filtration_results,
    print_frequency_metrics,
    print_histogram_metrics,
    print_state,
    print_summary,
    round_output_value,
    write_summary,
)

INPUT_DIR = Path("./hrv/data")
OUTPUT_DIR = Path("./hrv/output")
SUMMARY_PATH = OUTPUT_DIR / "hrv_summary.csv"

SAMPLE_IDS = ["subject_01", "subject_02", "subject_03", "subject_04"]


def load_data(file_path: Path) -> list[float]:
    """Load RR intervals from a text file.

    Each line of the file must contain one RR interval in milliseconds.

    Args:
        file_path: Path to the input file.

    Returns:
        List of RR intervals in milliseconds.
    """
    with file_path.open("r") as input_file:
        return [float(value.strip()) for value in input_file]


def perform_analysis(sample_id: str, file_path: Path) -> PipelineResult:
    """Perform HRV analysis for a single sample.

    Args:
        sample_id: Unique sample identifier.
        file_path: Path to the file containing RR intervals.

    Returns:
        PipelineResult: Sample identifier and calculated HRV metrics.
    """
    print_file_path(file_path)

    raw_data = load_data(file_path)
    interval_loader = IntervalProcessing(raw_data)

    filtered_data, filtering_stats = interval_loader.filter_input()
    print_filtration_results(filtering_stats)

    time_domain_metrics = obtain_time_domain_metrics(filtered_data)
    print_descriptive_metrics(time_domain_metrics)

    fourier_axis = IntervalProcessing.generate_time_axis(filtered_data)
    fourier_transform_results = IntervalProcessing.fourier_transform(
        fourier_axis.filtered_data_series
    )

    histogram_metrics = obtain_histogram_metrics(filtered_data)
    print_histogram_metrics(histogram_metrics)

    frequency_metrics = obtain_frequency_domain_metrics(
        fourier_transform_results.fdata,
        fourier_transform_results.frequency,
    )
    nonlinear_metrics = obtain_nonlinear_metrics(filtered_data)
    print_frequency_metrics(frequency_metrics, nonlinear_metrics)

    state = IntervalProcessing.state_classification(
        time_domain_metrics.sdnn,
        histogram_metrics.stress_index,
    )
    print_state(state)

    plot_data = PlotData(
        time_domain_metrics=time_domain_metrics,
        nonlinear_metrics=nonlinear_metrics,
        fourier_transform_results=fourier_transform_results,
        time_axis=fourier_axis,
        filtered_data=filtered_data,
    )

    make_plots(
        plot_data,
        sample_id,
        OUTPUT_DIR,
    )
    return PipelineResult(
        subject=sample_id,
        mean=round_output_value(time_domain_metrics.mean),
        sdnn=round_output_value(time_domain_metrics.sdnn),
        rmssd=round_output_value(time_domain_metrics.rmssd),
        lf_hf=round_output_value(frequency_metrics.lf_hf),
        stress_index=round_output_value(histogram_metrics.stress_index),
        hurst_index=round_output_value(nonlinear_metrics.hurst_index),
        state=(
            f"{state.variability}, {state.regulation}"
            if state.regulation is not None
            else state.variability
        ),
    )


def main() -> None:
    """Iterate through sample ids, launch pipeline.

    Collect results and generate the summary report.
    """
    results: list[PipelineResult] = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for sample_id in SAMPLE_IDS:
        file_path = INPUT_DIR / f"{sample_id}.csv"

        try:
            result = perform_analysis(sample_id, file_path)
            results.append(result)

        except Exception as error:
            print_error(error)

    summary = write_summary(results, SUMMARY_PATH)
    print_summary(summary)


if __name__ == "__main__":
    main()
