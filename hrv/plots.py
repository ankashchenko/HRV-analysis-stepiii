"""Functions to make plots."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from constants import (
    ACF_N_LAGS,
    HISTOGRAM_LOWER_LIMIT,
    HISTOGRAM_PARAMETERS,
    HISTOGRAM_UPPER_LIMIT,
    INTERPOLATION_STEP,
    REFERENCE_MODE,
)
from matplotlib.patches import Ellipse
from models import PlotData
from scipy.interpolate import CubicSpline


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
    autocorrelation: np.ndarray,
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
    """Plot interpolated RR intervals over time."""
    interpolated_time = np.arange(0, time_axis[-1], INTERPOLATION_STEP)

    spline = CubicSpline(time_axis, filtered_data_series)
    interpolated_intervals = spline(interpolated_time)

    plt.figure(figsize=(20, 8))
    plt.plot(interpolated_time, interpolated_intervals)
    plt.scatter(interpolated_time, interpolated_intervals)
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
    plot_data: PlotData,
    sample_id: str,
    output_dir: Path,
) -> None:
    """Generate and save all plots for a sample.

    Plotting functions and their arguments are stored as pairs in a
    dictionary. Each key defines the plot name (str), and each value (tuple) contains
    the plotting function (Callable) and a tuple of arguments passed to it.

    Callable[..., None] represents a function that accepts an arbitrary
    number of arguments and returns None. This common type is used
    because plotting functions have different signatures.

    tuple[Any, ...] represents an argument tuple of arbitrary length
    whose elements can have different types, depending on the plotting
    function.

    The output path is constructed from the plot name and sample ID.
    Each plotting function receives the output path followed by its
    corresponding arguments.

    Args:
        plot_data: Data required to generate the plots, including
            filtered intervals, time-domain metrics, time axis and
            Fourier transform results.
        sample_id: Unique sample identifier used in output filenames.
        output_dir: Directory where the generated plots are saved.
    """
    plot_functions: dict[
        str,
        tuple[Callable[..., None], tuple[Any, ...]],
    ] = {
        "hist": (
            draw_histogram,
            (plot_data.filtered_data,),
        ),
        "acf": (
            draw_autocorrelation,
            (plot_data.time_domain_metrics.autocorrelation,),
        ),
        "scatter": (
            draw_scatter,
            (plot_data.filtered_data,),
        ),
        "pulsogram": (
            draw_pulsogram,
            (
                plot_data.time_axis.time_axis,
                plot_data.time_axis.filtered_data_series,
            ),
        ),
        "rhythmogram": (
            draw_rhythmogram,
            (
                plot_data.time_axis.time_axis,
                plot_data.time_axis.filtered_data_series,
            ),
        ),
        "spectrum": (
            draw_spectrum,
            (
                plot_data.fourier_transform_results.cutted_data,
                plot_data.fourier_transform_results.fdata_normalized,
            ),
        ),
    }

    for name, (plot_func, args) in plot_functions.items():
        output_path = output_dir / f"hrv_{name}_{sample_id}.png"
        plot_func(output_path, *args)
