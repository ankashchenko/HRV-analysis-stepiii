"""Functions to make plots."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from models import (
    DescriptiveMetrics,
    FourierTransformationData,
    TimeAxis,
)
from scipy.interpolate import CubicSpline

REFERENCE_MODE = 975
HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
ACF_N_LAGS = 129
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, HISTOGRAM_STEP)


def draw_histogram(
    path: Path,
    filtered_data: list[float],
) -> None:
    """Plots histogram."""
    plt.figure(figsize=(20, 8))
    plt.hist(filtered_data, bins=HISTOGRAM_PARAMETERS)
    plt.savefig(path)
    plt.close()


def draw_autocorrelation(
    path: Path,
    autocorrelation: float,
) -> None:
    """Plots autocorrelation graph."""
    plt.figure(figsize=(60, 30))
    plt.stem(range(ACF_N_LAGS), autocorrelation[:ACF_N_LAGS])
    plt.savefig(path)
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(autocorrelation[1], 2))


def draw_scatter(
    path: Path,
    filtered_data: list[float],
) -> None:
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
        xy=center,
        width=300,
        height=110,
        edgecolor="r",
        fc="None",
        ls="solid",
        lw=3,
        angle=45,
    )

    ax.add_patch(ellipse)
    plt.savefig(path)
    plt.close()


def draw_rhythmogram(
    path: Path,
    time_axis: list[float],
    filtered_data_series: pd.Series,
) -> None:
    """Plots rhythmogram."""
    plt.figure(figsize=(20, 8))
    plt.scatter(time_axis, filtered_data_series)
    plt.plot(time_axis, filtered_data_series)
    plt.title("Кардиоритмограмма")
    plt.savefig(path)
    plt.close()


def draw_pulsogram(
    path: Path,
    time_axis: list[float],
    filtered_data_series: pd.Series,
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
    path: Path,
    cutteddata: np.ndarray,
    fdatanormalised: np.ndarray,
) -> None:
    """Plots spectrum."""
    plt.figure(figsize=(20, 8))
    plt.plot(cutteddata, fdatanormalised)
    plt.savefig(path)
    plt.close()


def make_plots(
    descriprive_metrics: DescriptiveMetrics,
    fourier_transform_results: FourierTransformationData,
    fourier_axis: TimeAxis,
    sample_id: str,
    filtered_data: list[float],
    output_dir,
) -> None:
    """Launches all plotting functions."""
    plot_functions = {
        "hist": (
            draw_histogram,
            (filtered_data),
        ),
        "acf": (
            draw_autocorrelation,
            (descriprive_metrics.autocorrelation),
        ),
        "scatter": (
            draw_scatter,
            (filtered_data),
        ),
        "pulsogram": (
            draw_pulsogram,
            (
                fourier_axis.time_axis,
                fourier_axis.filtered_data_series,
            ),
        ),
        "rhythmogram": (
            draw_rhythmogram,
            (
                fourier_axis.time_axis,
                fourier_axis.filtered_data_series,
            ),
        ),
        "spectrum": (
            draw_spectrum,
            (
                fourier_transform_results.cutted_data,
                fourier_transform_results.fdata_normalized,
            ),
        ),
    }

    for name, (plot_func, args) in plot_functions.items():
        output_path = output_dir / f"hrv_{name}_{sample_id}.png"
        plot_func(output_path, *args)
