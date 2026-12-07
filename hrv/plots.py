"""Functions to make plots."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

REFERENCE_MODE = 975
HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, HISTOGRAM_STEP)


def draw_histogram(path: Path, filtered_data: list[float]) -> None:
    """Plots histogram."""
    plt.figure(figsize=(20, 8))
    plt.hist(filtered_data, bins=HISTOGRAM_PARAMETERS)
    plt.savefig(path)
    plt.close()


def draw_autocorrelation(
    path: Path, filtered_data: list[float], mean: float
) -> None:
    """Plots autocorrelation graph."""
    plt.figure(figsize=(60, 30))
    x = np.asarray(filtered_data, dtype=float)
    x = x - mean
    acf = np.correlate(x, x, mode="full")[len(x) - 1 :] / np.sum(x**2)
    plt.stem(range(129), acf[:129])  # 129?? const??
    plt.savefig(path)
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))


def draw_scatter(path: Path, filtered_data: list[float]) -> None:
    """Makes scatterplot."""
    x_data = filtered_data[:299]
    y_data = filtered_data[1:300]
    plt.figure(figsize=(20, 8))
    plt.xlim(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT)
    plt.ylim(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT)
    plt.scatter(x_data, y_data)
    x1 = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, 1)
    y1 = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, 1)
    plt.plot(x1, y1)
    ax = plt.gca()
    center = (float(REFERENCE_MODE), float(REFERENCE_MODE))

    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(path)
    plt.close()


def draw_rhythmogram(
    path: Path, time_axis: list[float], filtered_data_series: pd.Series
) -> None:
    """Plots rhythmogram."""
    plt.figure(figsize=(20, 8))
    plt.scatter(time_axis, filtered_data_series)
    plt.plot(time_axis, filtered_data_series)
    plt.title("Кардиоритмограмма")
    plt.savefig(path)
    plt.close()


def draw_pulsogram(
    path: Path, time_axis: list[float], filtered_data_series: pd.Series
) -> None:
    """Plots pulsogram."""
    xnew = np.arange(0, time_axis[len(time_axis) - 1], 3)
    f2 = CubicSpline(time_axis, filtered_data_series)
    ynew = f2(xnew)

    plt.figure(figsize=(20, 8))
    plt.plot(xnew, ynew)
    plt.scatter(xnew, ynew)
    plt.title("Пульсограмма")
    plt.savefig(path)
    plt.close()


def draw_spectrum(
    path: Path, cutteddata: np.ndarray, fdatanormalised: np.ndarray
) -> None:
    """Plots spectrum."""
    plt.figure(figsize=(20, 8))
    plt.plot(cutteddata, fdatanormalised)
    plt.savefig(path)
    plt.close()


def make_output_path(sample_id: str, output_dir: str | Path) -> dict[str, Path]:
    """Creates output paths for each plot."""
    output_dir = Path(output_dir)
    histogram_path = output_dir / f"hrv_hist_{sample_id}.png"
    autocorrelation_path = output_dir / f"hrv_acf_{sample_id}.png"
    scatter_path = output_dir / f"hrv_scatter_{sample_id}.png"
    rhythmogram_path = output_dir / f"hrv_rhythmogram_{sample_id}.png"
    pulsogram_path = output_dir / f"hrv_pulsogram_{sample_id}.png"
    spectrum_path = output_dir / f"hrv_spectrum_{sample_id}.png"

    return {
        "histogram_path": histogram_path,
        "autocorrelation_path": autocorrelation_path,
        "scatter_path": scatter_path,
        "rhythmogram_path": rhythmogram_path,
        "pulsogram_path": pulsogram_path,
        "spectrum_path": spectrum_path,
    }


OUTPUT_DIR = "./hrv/output"


def make_plots(
    descriprive_metrics: dict,
    fourier_transform_results: dict,
    fourier_axis: dict,
    sample_id: str,
    filtered_data: list[float]
) -> None:
    """Launches all plotting functions."""
    paths = make_output_path(sample_id, OUTPUT_DIR)
    draw_histogram(paths["histogram_path"], filtered_data)
    draw_autocorrelation(paths["autocorrelation_path"], filtered_data, descriprive_metrics["mean"])
    draw_scatter(paths["scatter_path"], filtered_data)
    draw_pulsogram(
        paths["pulsogram_path"], fourier_axis["time_axis"], fourier_axis["filtered_data_series"]
    )
    draw_rhythmogram(
        paths["rhythmogram_path"], fourier_axis["time_axis"], fourier_axis["filtered_data_series"]
    )
    draw_spectrum(
        paths["spectrum_path"],
        fourier_transform_results["cutteddata"],
        fourier_transform_results["fdatanormalised"],
    )
